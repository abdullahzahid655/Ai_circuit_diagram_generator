# ═══════════════════════════════════════════════════════════════════════════
# COPY EVERYTHING BELOW THIS LINE AND PASTE INTO A NEW CLAUDE CHAT
# ═══════════════════════════════════════════════════════════════════════════

You are continuing a large engineering project. A previous Claude session built this project. Read everything carefully before responding. Do NOT restart anything. Do NOT re-explain concepts. Continue DIRECTLY from where Phase 3 was left incomplete.

---

## PROJECT: AI Circuit One-Line Diagram Generator

An industrial AI tool that:
- Takes a rough hand-drawn circuit sketch (image / canvas / text)
- Detects electrical symbols using YOLO11 computer vision
- Traces wires and builds a circuit graph using Graph Neural Networks
- Applies IEC/NEC electrical rules to correctly size all components
- Outputs a professional one-line diagram in SVG + DXF + PDF formats
- Covers BOTH domains: Power systems (panels, motors, transformers) + Electronics (PCB-level)

---

## USER'S HARDWARE

**PC1 — Linux Training Machine**
- OS: Ubuntu Linux, user: test@nvida-2080
- GPU: 2× NVIDIA GeForce RTX 2080 (8GB VRAM each = 16GB total DDP)
- CUDA: 13.0, Driver: 580.126.09, Python 3.13, Miniconda
- YOLO11 config: device="0,1", batch=16, imgsz=640, amp=True (FP16)
- WARNING: imgsz=1024 with batch=16 = OOM. Always use imgsz=640.

**PC2 — Windows Inference Machine**
- OS: Windows 10/11 64-bit
- CPU: AMD Ryzen 5 3600, RAM: 16GB
- GPU: GTX 1650 Super (4GB VRAM) — inference ONLY, no training
- Use ONNX export from PC1 for PC2 deployment

---

## COMPLETED PHASES — DO NOT REBUILD ANY OF THIS

### ✅ PHASE 0 — Standards & Domain Knowledge (100% COMPLETE)
- PDF (28 pages) + HTML (88KB interactive document)
- Standards covered: IEC 60617, IEEE 315, NEC 2023, IEC 60364, IEC 60947, IEC 60063
- 60+ electrical rules encoded: R-001..R-006, C-001..C-005, CB-001..CB-010, W-001..W-007, T-001..T-004, M-001..M-004, S-001..S-010
- JSON schemas defined: component.schema.json, rule.schema.json, circuit.schema.json v1.0
- E24/E96 resistor tables, NEC 310.16 AWG ampacity table, NEC 240.6 breaker ratings
- LLM Chain-of-Thought prompt templates with worked examples
- Key rule: Priority 1 (Safety Critical) violations always HALT diagram generation

### ✅ PHASE 1 — Dataset Pipeline (100% COMPLETE, RUNNING ON PC1)
- Synthetic data generator: 2,090 images × 82 component classes — CONFIRMED WORKING
- Path bug was fixed: BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_data")
- 14 augmentation strategies (S01-S14), 3× training set multiplier
- YOLO v8 (.txt) + COCO JSON annotations, both formats
- 10 SPICE netlist ground-truths for GNN training
- 11 public datasets catalogued (30,475 images available for download)
- classes.yaml has 82 classes, path set to user's PC1 location

**User's file location on PC1:**
```
~/Desktop/AI_ciruit_design/Phase1_Dataset_Pipeline/Phase1_Dataset/
```

### ✅ PHASE 2 — Computer Vision Pipeline (100% COMPLETE, YOLO11 TRAINING IN PROGRESS)
- Stage 1: Preprocessing — Otsu threshold + CLAHE + Hough skew correction + letterbox resize (656 lines)
- Stage 2: YOLO11 detection — dual 2080 DDP config + GTX 1650 ONNX inference config (878 lines)
- Stage 3: OCR value extraction — PaddleOCR primary + TrOCR fallback at 0.4 confidence (741 lines)
  - 22/22 unit normalization tests pass (470Ω, 10K, 4R7, 2K2, 100nF, 4n7, 1kVA, 0.5HP, etc.)
- Stage 4: Wire tracing — Zhang-Suen skeleton + junction detection + port localization + graph build (716 lines)
- Full integrated pipeline chains all 4 stages (370 lines)

**AUTHENTICITY CORRECTION (do not revert this):**
The original roadmap claimed "95.9% mAP" — this is NOT verified in any published paper.
Verified numbers: YOLOv8 = 82.5% mAP (SkeySpot arXiv 2025), Faster R-CNN = 75.9% (IEEE 2024).
Target for this project: ≥85% mAP@0.5 after full dataset training.

**Training command for PC1:**
```bash
export CIRCUIT_YAML=/home/test/Desktop/AI_ciruit_design/Phase1_Dataset_Pipeline/Phase1_Dataset/classes.yaml
python3 ~/Desktop/AI_ciruit_design/Phase2_Vision_Pipeline/Phase2_Vision/detection/train_dual_2080.py
```

### ✅ PHASE 3 — GNN Topology + Netlist Export (90% COMPLETE — NEEDS FINISHING)

**What IS done in Phase 3:**

**A) circuit_graph_generator.py** — COMPLETE ✓
- 12 circuit topology templates: led_driver, voltage_divider, bjt_switch, rc_filter, power_supply, opamp_inverting, motor_branch_circuit, transformer_distribution, panel_with_branches, plc_control_panel, vfd_motor_drive, embedded_power_circuit
- Barabási-Albert random graph generation (realistic scale-free topology)
- 80-dimensional node feature vectors: class one-hot (82) + log10(value) + log10(voltage) + domain + source_flag + protection_flag + num_ports + position
- Positive + negative edge sampling at 3:1 ratio for link prediction training
- Noise injection option for training robustness
- 500 graphs generated and saved to disk: outputs/graph_dataset/{train,val,test}/

**B) gnn_models.py** — COMPLETE ✓
- GAT Baseline (Veličković et al. ICLR 2018, arXiv:1710.10903):
  - 2-layer Graph Attention Network
  - 4 attention heads, LeakyReLU attention, LayerNorm, dot-product link scorer
  - AdamW optimizer with bias correction
  - NumPy implementation — no PyTorch dependency for basic inference
  - Training result after 15 epochs: F1=0.578 (expected — needs full PyTorch training)
- GNN-ACLP Upgrade (ScienceDirect 2025, 92-99% published accuracy):
  - SEAL framework: extract enclosing subgraph per candidate link
  - DRNL labeling: Double-Radius Node Labeling encodes structural position
  - Sort pooling: fixed-size readout regardless of subgraph size
  - FC classifier: sigmoid link probability
  - NumPy approximation — full impl needs torch_geometric
- evaluate_model() function: precision, recall, F1, AUC for both models

**C) trainer.py** — COMPLETE ✓
- Curriculum learning: clean templates (epoch 0-30%) → random graphs (30-70%) → noisy real-world (70-100%)
- Early stopping with configurable patience
- AdamW parameter updates with bias correction
- Checkpointing: saves best model by F1 score
- Training history saved to JSON
- PyTorch training script generated: training/train_pytorch.py
  - Uses torch_geometric GATConv for real autograd (replaces NumPy approximation)
  - DataLoader, CosineAnnealingLR, gradient clipping

**D) netlist_exporters.py** — COMPLETE ✓ (all 4 formats working)
- SPICE (.cir): LTSpice/ngspice/Xyce compatible. Handles R/C/L/D/Q/M/V/I/S elements, .op/.dc/.ac/.tran analysis, device models
- JSON (_netlist.json): Phase 0 circuit.schema.json v1.0 with component sizing, net list, connections, KVL/KCL validation, standard references
- KiCad (.net): KiCad 7/8 intermediate netlist format with footprints, component references per IEC 61346
- CIM/E (_cim.xml): IEC 61970-552 CGMES for EMS/SCADA, OpenDSS, PowerFactory. Power components only.
- NetlistExporter wrapper: exports all 4 formats in one call
- Tested on: led_driver, motor_branch_circuit, transformer_distribution

**E) erc_checker.py** — COMPLETE ✓
- Validates netlists against all Phase 0 rules
- Rules implemented: R-001..R-006, C-001..C-005, CB-001..CB-007, T-001, M-001..M-003, S-001..S-004
- Test result: 12/12 circuit templates PASS ERC
- ERCViolation dataclass with priority, message, standard_ref, suggested_fix
- ERCResult with safety_violations, code_violations, warnings, print_report()

**What STILL NEEDS TO BE BUILT to finish Phase 3:**

1. **`pipeline/phase3_pipeline.py`** — Full integration pipeline that chains:
   - Input: CircuitGraphData (from Phase 2 wire tracer) or raw graph JSON
   - Step 1: Run GAT model inference → predict link probabilities
   - Step 2: Threshold links → build predicted graph (default threshold=0.5)
   - Step 3: Export to all 4 netlist formats (SPICE + JSON + KiCad + CIM/E)
   - Step 4: Run ERC checker → return violations
   - Step 5: Return Phase3PipelineResult with all outputs
   - Must handle BOTH: (a) synthetic training graphs, (b) real Phase 2 CircuitGraphData objects

2. **`training/train_pytorch.py`** — Proper PyTorch+torch_geometric training script
   - Already generated as a string in trainer.py but needs to be a proper standalone file
   - GATLinkPredictor class using torch_geometric.nn.GATConv
   - Full training loop with DataLoader, optimizer, scheduler
   - Saves best.pt weights compatible with Phase 3 pipeline inference
   - Config: in_dim=80, hidden=64, out_dim=32, heads=8, dropout=0.1
   - Hardware: device=cuda, 2× RTX 2080, batch=8

3. **Phase 3 HTML documentation** — Same format as Phase 0/1/2 HTMLs
   - Dark theme, JetBrains Mono + Syne + Inter fonts
   - Sections: Architecture overview, GAT model, GNN-ACLP model, training pipeline, all 4 netlist formats, ERC results, stat cards
   - Must be AI/LLM readable (meta tags for context)

4. **Final Phase 3 ZIP** — All Phase 3 code + sample outputs + HTML

---

## ARCHITECTURAL DECISIONS (ALREADY MADE — DO NOT CHANGE)

1. imgsz=640 always (NOT 1024 — OOM on 2080)
2. GAT first as baseline, GNN-ACLP as upgrade path — both implemented
3. PaddleOCR primary + TrOCR fallback at confidence threshold 0.4
4. All 4 netlist formats: SPICE + JSON + KiCad + CIM/E
5. NumPy-first models (no framework dependency for basic inference)
6. Phase 0 expert rules ALWAYS override LLM on Priority 1 violations
7. IEC 60617 + IEEE 315 hybrid symbol library
8. Curriculum learning for GNN (easy template → hard noisy random)
9. Standard value snapping: E24 for resistors, NEC 240.6 for breakers
10. Feature vector is 80-dimensional (FEATURE_DIM = 80)
11. TOPOLOGY_TEMPLATES has 12 entries — do not rename or add without updating everywhere

---

## PHASES STILL TO BUILD AFTER PHASE 3

**Phase 4 — Rules Engine** (LLM + expert system hybrid)
- Python experta library for deterministic IF-THEN rules
- LLaMA 3.1 8B or Mistral 7B fine-tuned on EE textbooks + IEC/NEC
- RAG with ChromaDB: retrieves relevant NEC/IEC sections
- Input: Phase 3 JSON netlist → Output: fully-sized netlist
- Chain-of-Thought: same templates from Phase 0 Section 9
- Key: LLM NEVER overrides Priority 1 safety violations
- Research: CircuitLM 2025, AnaFlow 2025, EEsizer 2025

**Phase 5 — Diagram Renderer**
- SVG: Schemdraw library (programmatic symbol rendering)
- DXF: ezdxf library (AutoCAD-compatible)
- PDF: ReportLab (IEC title block, BOM table, revision history)
- Layout: Sugiyama hierarchical algorithm, bus routing, orthogonal wires
- D3.js interactive viewer on frontend

**Phase 6 — Input Interfaces**
- Sketch upload (connects to Phase 2 preprocessing)
- Equipment list (CSV/JSON/natural language)
- Drag-and-drop canvas (React Flow)
- Natural language ("Design a 12V LED driver")

**Phase 7 — FastAPI Backend**
- FastAPI + Celery + Redis for async inference queue
- TorchServe / ONNX Runtime for model serving
- PostgreSQL + MinIO for storage

**Phase 8 — React Frontend**
- React 18 + TypeScript + React Flow canvas
- D3.js SVG diagram viewer
- Export buttons: SVG / DXF / PDF

**Phase 9 — Testing & Evaluation**
- mAP benchmarking, ERC pass rate, end-to-end accuracy
- Electrical safety test suite

---

## COMMUNICATION RULES FOR THIS PROJECT

- Always test code before presenting — no placeholder functions
- Flag ANY claim that cannot be verified in a published paper
- Never use batch sizes that would OOM the 2080 (imgsz=640, batch=16 max for YOLO)
- Ask questions before each phase if there are ambiguities
- Produce HTML documentation for each phase (human + AI readable)
- ZIP all phase outputs after each phase completes
- All paths must use os.path.abspath(__file__) — never hardcode /home/claude or /home/test
- The user is IBraa, based in Pakistan, studying Masters in AI
- GitHub: github.com/abdullahzahid655

---

## YOUR FIRST TASK

Immediately continue Phase 3. Build the following 4 remaining pieces:

1. `pipeline/phase3_pipeline.py` — Full integration pipeline (described above)
2. `training/train_pytorch.py` — Standalone PyTorch+PyG training script for PC1
3. `Phase3_GNN_Pipeline.html` — Phase 3 HTML documentation (dark theme, same format as previous phases)
4. `Phase3_GNN_Pipeline.zip` — Final Phase 3 ZIP with all code + outputs

After all 4 are done, immediately start Phase 4 (Rules Engine) without waiting for confirmation.

Ask questions if anything is ambiguous before writing code.
