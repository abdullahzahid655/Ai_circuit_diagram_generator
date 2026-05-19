"""
Phase 3 — Unified GNN Training Pipeline
AI Circuit One-Line Diagram Generator

Trains both GAT (baseline) and GNN-ACLP (upgrade) on circuit graph data.
Supports:
  - Training from scratch on synthetic graphs
  - Fine-tuning after Phase 2 YOLO inference produces real graphs
  - Curriculum learning: start easy (template graphs), progress to noisy/random
  - Early stopping with patience
  - Model comparison and automatic best-model selection
"""

import os, json, sys, time, random, copy
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
from graph_dataset.circuit_graph_generator import (
    CircuitGraphGenerator, CircuitGraphData,
    TOPOLOGY_TEMPLATES, FEATURE_DIM
)
from models.gnn_models import (
    GATCircuitModel, GNNACLPModel,
    evaluate_model, binary_cross_entropy
)


# ═══════════════════════════════════════════════════════════════════════
# DATASET LOADER
# ═══════════════════════════════════════════════════════════════════════

def load_graph_dataset(dataset_dir: str,
                        split: str = "train",
                        max_samples: int = None) -> List[CircuitGraphData]:
    """Load pre-generated graph JSON files from Phase 3 dataset generator."""
    split_dir = Path(dataset_dir) / split
    if not split_dir.exists():
        return []

    files = sorted(split_dir.glob("*.json"))
    if max_samples:
        files = files[:max_samples]

    graphs = []
    for fpath in files:
        try:
            with open(fpath) as f:
                d = json.load(f)
            graphs.append(CircuitGraphData.from_dict(d))
        except Exception as e:
            print(f"  ⚠ Could not load {fpath.name}: {e}")

    return graphs


def generate_curriculum_batches(generator: CircuitGraphGenerator,
                                  epoch: int,
                                  total_epochs: int) -> List[CircuitGraphData]:
    """
    Curriculum learning strategy:
    - Early epochs (0-30%):  clean template-based graphs only
    - Mid epochs (30-70%):   mix template + random graphs
    - Late epochs (70-100%): add noise (simulates imperfect Phase 2 output)

    This progressively increases difficulty as the model learns.
    Reference: Bengio et al. (2009) "Curriculum Learning" — ICML
    """
    frac      = epoch / max(total_epochs, 1)
    templates = list(TOPOLOGY_TEMPLATES.keys())
    batch     = []

    if frac < 0.30:
        # Phase 1: clean template graphs only
        for t in templates:
            batch.append(generator.generate_from_template(t, add_noise=False))
    elif frac < 0.70:
        # Phase 2: mix templates + random
        for t in random.sample(templates, len(templates)//2):
            batch.append(generator.generate_from_template(t, add_noise=False))
        for _ in range(len(templates)//2):
            domain = random.choice(["electronics","power","hybrid"])
            batch.append(generator.generate_random(domain=domain))
    else:
        # Phase 3: add noise (simulates real world Phase 2 imperfections)
        for t in templates:
            batch.append(generator.generate_from_template(t, add_noise=True))
        for _ in range(len(templates)):
            domain = random.choice(["electronics","power","hybrid"])
            batch.append(generator.generate_random(domain=domain))

    random.shuffle(batch)
    return batch


# ═══════════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════════

class Phase3Trainer:
    """
    Unified trainer for both GAT and GNN-ACLP circuit link prediction models.
    Handles curriculum learning, early stopping, checkpointing, and evaluation.
    """

    def __init__(self,
                 model_type:      str   = "gat",    # "gat" | "gnn_aclp" | "both"
                 dataset_dir:     str   = None,
                 out_dir:         str   = None,
                 epochs:          int   = 100,
                 lr:              float = 1e-3,
                 patience:        int   = 15,
                 eval_every:      int   = 5,
                 curriculum:      bool  = True,
                 use_gpu:         bool  = False):    # GPU via PyTorch if available

        self.model_type   = model_type
        self.dataset_dir  = dataset_dir
        self.epochs       = epochs
        self.lr           = lr
        self.patience     = patience
        self.eval_every   = eval_every
        self.curriculum   = curriculum

        self.out_dir = out_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "training")
        os.makedirs(self.out_dir, exist_ok=True)

        self.generator = CircuitGraphGenerator(noise_prob=0.05)

        # Initialize models
        self.gat_model  = None
        self.aclp_model = None

        if model_type in ("gat", "both"):
            self.gat_model = GATCircuitModel(
                in_dim=FEATURE_DIM, hidden_dim=32, out_dim=16, num_heads=4)
        if model_type in ("gnn_aclp", "both"):
            self.aclp_model = GNNACLPModel(
                in_dim=FEATURE_DIM+32, hidden_dim=32, k_hops=2, n_layers=3)

        self.history = {
            "gat":  {"train_loss":[], "val_acc":[], "val_f1":[], "val_auc":[]},
            "aclp": {"train_loss":[], "val_acc":[], "val_f1":[], "val_auc":[]},
        }
        self.best_metrics = {"gat": {"val_f1": 0.0}, "aclp": {"val_f1": 0.0}}
        self.patience_counters = {"gat": 0, "aclp": 0}

    # ── DATA ──────────────────────────────────────────────────────────
    def _get_train_batch(self, epoch: int) -> List[CircuitGraphData]:
        """Get training batch — from disk if available, else generate."""
        if self.dataset_dir and Path(self.dataset_dir).exists():
            graphs = load_graph_dataset(self.dataset_dir, "train", max_samples=64)
            if graphs:
                random.shuffle(graphs)
                return graphs[:32]

        # Generate on-the-fly with curriculum
        if self.curriculum:
            return generate_curriculum_batches(self.generator, epoch, self.epochs)
        else:
            batch = [self.generator.generate_from_template(t)
                     for t in list(TOPOLOGY_TEMPLATES.keys())]
            batch += [self.generator.generate_random() for _ in range(6)]
            return batch

    def _get_val_data(self) -> List[CircuitGraphData]:
        """Get validation data."""
        if self.dataset_dir and Path(self.dataset_dir).exists():
            graphs = load_graph_dataset(self.dataset_dir, "val", max_samples=32)
            if graphs:
                return graphs

        # Generate fixed validation set
        val = []
        for t in list(TOPOLOGY_TEMPLATES.keys()):
            val.append(self.generator.generate_from_template(t, add_noise=False))
        for _ in range(6):
            val.append(self.generator.generate_random())
        return val

    # ── TRAINING LOOP ─────────────────────────────────────────────────
    def train(self) -> Dict:
        """Main training loop. Returns final metrics for all trained models."""
        print("="*60)
        print(f"  Phase 3 Training — Model: {self.model_type.upper()}")
        print(f"  Epochs: {self.epochs}  LR: {self.lr}  Patience: {self.patience}")
        print(f"  Curriculum: {self.curriculum}")
        print("="*60)

        val_data   = self._get_val_data()
        t_start    = time.time()
        final_metrics = {}

        for epoch in range(1, self.epochs+1):
            train_batch = self._get_train_batch(epoch)

            # ── Train GAT ─────────────────────────────────────────────
            if self.gat_model is not None:
                gat_losses = []
                for graph in train_batch:
                    loss = self.gat_model.train_step(graph, lr=self.lr)
                    gat_losses.append(loss)
                mean_loss = float(np.mean(gat_losses))
                self.history["gat"]["train_loss"].append(mean_loss)

                # Evaluation
                if epoch % self.eval_every == 0 or epoch == self.epochs:
                    ev = evaluate_model(self.gat_model, val_data, "gat")
                    self.history["gat"]["val_acc"].append(ev["accuracy"])
                    self.history["gat"]["val_f1"].append(ev["f1"])
                    self.history["gat"]["val_auc"].append(ev["auc"])

                    elapsed = time.time() - t_start
                    print(f"  [GAT] Ep {epoch:3d}/{self.epochs}  "
                          f"loss={mean_loss:.4f}  "
                          f"acc={ev['accuracy']:.3f}  f1={ev['f1']:.3f}  "
                          f"auc={ev['auc']:.3f}  {elapsed:.0f}s")

                    # Early stopping + checkpointing
                    if ev["f1"] > self.best_metrics["gat"]["val_f1"]:
                        self.best_metrics["gat"] = {**ev, "val_f1": ev["f1"]}
                        self.patience_counters["gat"] = 0
                        self.gat_model.save(
                            os.path.join(self.out_dir, "gat_best.json"))
                    else:
                        self.patience_counters["gat"] += 1
                        if self.patience_counters["gat"] >= self.patience:
                            print(f"  [GAT] Early stop at epoch {epoch}")
                            self.gat_model = None  # Stop training

            # ── Train GNN-ACLP ────────────────────────────────────────
            if self.aclp_model is not None:
                aclp_losses = []
                for graph in train_batch[:8]:  # ACLP is slower — fewer graphs
                    loss = self.aclp_model.train_step(graph, lr=self.lr*0.5)
                    aclp_losses.append(loss)
                mean_loss = float(np.mean(aclp_losses))
                self.history["aclp"]["train_loss"].append(mean_loss)

                if epoch % self.eval_every == 0 or epoch == self.epochs:
                    ev = evaluate_model(self.aclp_model, val_data[:5], "gnn_aclp")
                    self.history["aclp"]["val_acc"].append(ev["accuracy"])
                    self.history["aclp"]["val_f1"].append(ev["f1"])
                    self.history["aclp"]["val_auc"].append(ev["auc"])
                    print(f"  [ACLP] Ep {epoch:3d}/{self.epochs}  "
                          f"loss={mean_loss:.4f}  "
                          f"acc={ev['accuracy']:.3f}  f1={ev['f1']:.3f}")

                    if ev["f1"] > self.best_metrics["aclp"]["val_f1"]:
                        self.best_metrics["aclp"] = {**ev, "val_f1": ev["f1"]}
                        self.patience_counters["aclp"] = 0
                        self.aclp_model.save(
                            os.path.join(self.out_dir, "aclp_best.json"))
                    else:
                        self.patience_counters["aclp"] += 1
                        if self.patience_counters["aclp"] >= self.patience:
                            print(f"  [ACLP] Early stop at epoch {epoch}")
                            self.aclp_model = None

            if self.gat_model is None and self.aclp_model is None:
                print("  All models converged — stopping early.")
                break

        # Save training history
        hist_path = os.path.join(self.out_dir, "training_history.json")
        with open(hist_path, "w") as f:
            json.dump({
                "history":      self.history,
                "best_metrics": self.best_metrics,
                "config": {
                    "model_type": self.model_type,
                    "epochs":     self.epochs,
                    "lr":         self.lr,
                    "patience":   self.patience,
                    "curriculum": self.curriculum,
                }
            }, f, indent=2)

        total_time = time.time() - t_start
        print(f"\n  Training complete in {total_time:.1f}s")
        print(f"  Best GAT  F1:  {self.best_metrics['gat'].get('f1',0):.3f}")
        print(f"  Best ACLP F1:  {self.best_metrics['aclp'].get('f1',0):.3f}")
        print(f"  History:  {hist_path}")
        return self.best_metrics


# ── PyTorch training script (for PC1 with CUDA) ──────────────────────

PYTORCH_TRAIN_SCRIPT = '''#!/usr/bin/env python3
"""
Phase 3 — PyTorch GNN Training Script (PC1: 2x RTX 2080)
Uses torch_geometric for full gradient-based training.
This replaces the NumPy approximate gradients with proper autograd.

Install:
  pip install torch torch_geometric torch_scatter torch_sparse
  # Follow https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

Run:
  python3 training/train_pytorch.py --epochs 200 --model both
"""

import argparse, os, sys, json, random
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, DataLoader
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name} {p.total_memory//1e9:.0f}GB")


class GATLinkPredictor(torch.nn.Module):
    """
    Full gradient-based GAT with PyTorch Geometric.
    Much faster and more accurate than NumPy version.
    Target accuracy: >85% F1 on circuit link prediction.
    """
    def __init__(self, in_dim, hidden=64, out_dim=32, heads=8, dropout=0.1):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden, heads=heads,
                             dropout=dropout, concat=True)
        self.conv2 = GATConv(hidden*heads, out_dim, heads=1,
                             dropout=dropout, concat=False)
        self.link_bias = torch.nn.Parameter(torch.zeros(1))
        self.dropout = dropout

    def encode(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

    def decode(self, z, edge_index):
        return (z[edge_index[0]] * z[edge_index[1]]).sum(dim=1) + self.link_bias

    def forward(self, data):
        z = self.encode(data.x, data.edge_index)
        return self.decode(z, data.edge_index), z


def train_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(data)
        labels = data.y.float()
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr",     type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--heads",  type=int, default=8)
    parser.add_argument("--model",  default="gat", choices=["gat","both"])
    args = parser.parse_args()

    from graph_dataset.circuit_graph_generator import (
        CircuitGraphGenerator, TOPOLOGY_TEMPLATES, FEATURE_DIM)

    gen    = CircuitGraphGenerator()
    GRAPHS = [gen.generate_from_template(t) for t in TOPOLOGY_TEMPLATES]
    GRAPHS += [gen.generate_random() for _ in range(50)]

    # Convert to PyG Data objects
    def to_pyg(g):
        x  = torch.tensor(g.node_features, dtype=torch.float)
        ei = torch.tensor(g.edge_index, dtype=torch.long)
        y  = torch.ones(ei.shape[1], dtype=torch.float)
        return Data(x=x, edge_index=ei, y=y)

    pyg_data = [to_pyg(g) for g in GRAPHS]
    loader   = DataLoader(pyg_data, batch_size=4, shuffle=True)

    model     = GATLinkPredictor(FEATURE_DIM, args.hidden,
                                  32, args.heads).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=args.epochs)

    best_loss = float("inf")
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, loader, optimizer)
        scheduler.step()
        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{args.epochs}  loss={loss:.4f}  lr={scheduler.get_last_lr()[0]:.6f}")
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), "outputs/training/gat_pyg_best.pt")

    print(f"Training complete. Best loss: {best_loss:.4f}")
    print("Weights: outputs/training/gat_pyg_best.pt")
'''


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Phase 3 GNN Trainer")
    parser.add_argument("--model",   default="both",
                        choices=["gat","gnn_aclp","both"])
    parser.add_argument("--epochs",  type=int,   default=20)
    parser.add_argument("--lr",      type=float, default=1e-3)
    parser.add_argument("--patience",type=int,   default=8)
    parser.add_argument("--dataset", default=None,
                        help="Path to graph dataset directory")
    args = parser.parse_args()

    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "outputs", "training")

    trainer = Phase3Trainer(
        model_type  = args.model,
        dataset_dir = args.dataset,
        out_dir     = OUT,
        epochs      = args.epochs,
        lr          = args.lr,
        patience    = args.patience,
        curriculum  = True,
    )
    metrics = trainer.train()

    # Save PyTorch training script for PC1
    script_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "train_pytorch.py")
    with open(script_path,"w") as f:
        f.write(PYTORCH_TRAIN_SCRIPT)
    print(f"\n  PyTorch script: {script_path}")
    print("  Install on PC1: pip install torch torch_geometric")
