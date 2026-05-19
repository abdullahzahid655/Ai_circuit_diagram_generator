#!/usr/bin/env python3
"""
YOLO11 Training Script — Dual RTX 2080 (PC1 Linux)
AI Circuit One-Line Diagram Generator — Phase 2

Hardware: 2× NVIDIA GeForce RTX 2080 (8GB each)
          CUDA 13.0, Driver 580.126.09
          Ubuntu Linux

Run: python3 train_dual_2080.py
  Or: torchrun --nproc_per_node=2 train_dual_2080.py  (explicit DDP)
"""

import os, sys, torch
from ultralytics import YOLO

# ── Pre-flight checks ─────────────────────────────────────────────────
print("\n" + "="*60)
print("  YOLO11 Training — Dual RTX 2080 Setup")
print("="*60)

gpus = torch.cuda.device_count()
print(f"  GPUs detected: {gpus}")
for i in range(gpus):
    props = torch.cuda.get_device_properties(i)
    vram  = props.total_memory / 1e9
    print(f"  GPU {i}: {props.name}  VRAM: {vram:.1f} GB")

if gpus < 2:
    print("  ⚠ Only 1 GPU found — switching to single-GPU config")
    DEVICE = "0"
    BATCH  = 8
else:
    DEVICE = "0,1"   # DDP across both 2080s
    BATCH  = 16      # 8 per GPU — safe for 8GB with FP16

assert torch.cuda.is_available(), "CUDA not available"

# ── Verify dataset ────────────────────────────────────────────────────
import os
YAML = os.environ.get("CIRCUIT_YAML", "classes.yaml")
if not os.path.exists(YAML):
    print(f"  ✗ Dataset YAML not found: {YAML}")
    print(f"  Set env var: export CIRCUIT_YAML=/path/to/classes.yaml")
    sys.exit(1)
print(f"  Dataset YAML: {YAML}")

# ── Train ─────────────────────────────────────────────────────────────
model = YOLO("yolo11x.pt")   # Download pretrained if not present

results = model.train(
    data           = YAML,
    epochs         = 300,
    imgsz          = 640,       # Safe for 8GB VRAM with FP16
    batch          = BATCH,
    device         = DEVICE,    # "0,1" for dual GPU DDP
    amp            = True,      # FP16 mixed precision — CRITICAL for 8GB
    workers        = 8,
    optimizer      = "AdamW",
    lr0            = 0.001,
    lrf            = 0.01,
    momentum       = 0.937,
    weight_decay   = 0.0005,
    warmup_epochs  = 5,
    cos_lr         = True,
    close_mosaic   = 10,
    label_smoothing= 0.1,       # Helps with hand-drawn sketch variability
    degrees        = 10.0,      # ±10° rotation augmentation
    flipud         = 0.0,       # No vertical flip (circuits have orientation)
    fliplr         = 0.5,
    mosaic         = 1.0,
    mixup          = 0.1,
    copy_paste     = 0.3,
    patience       = 50,
    save_period    = 10,
    plots          = True,
    project        = "circuit_detection",
    name           = f"yolo11x_dual2080_{'1gpu' if gpus<2 else '2gpu'}",
)

print(f"\n  ✓ Training complete!")
print(f"  Best weights: {results.save_dir}/weights/best.pt")
print(f"  mAP@0.5:      {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
