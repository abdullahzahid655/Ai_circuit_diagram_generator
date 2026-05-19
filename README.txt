AI Circuit One-Line Diagram Generator — Complete Project Archive
Generated: 2026-05-19 05:51
═══════════════════════════════════════════════════════════════════

FOLDER STRUCTURE
────────────────
Phase0/                         Standards & Domain Knowledge
  Phase0_Standards_Knowledge_Base.html  (88KB interactive HTML)
  Phase0_Standards_Knowledge_Base.pdf   (28 pages, dark theme PDF)

Phase1/                         Dataset Collection & Annotation
  Phase1_Data_Pipeline.html     (documentation)
  Phase1_Dataset_Pipeline.zip   (126 files: generator + aug + SPICE + scripts)

Phase2/                         Computer Vision Pipeline
  Phase2_Vision_Pipeline.html   (documentation)
  Phase2_Vision_Pipeline.zip    (19 files: preprocess/YOLO11/OCR/wire trace)

Phase3_GNN/                     GNN Topology + Netlist Export
  graph_dataset/
    circuit_graph_generator.py  12 templates, 80-dim features, noise injection
  models/
    gnn_models.py               GAT baseline + GNN-ACLP (SEAL+DRNL)
  training/
    trainer.py                  Curriculum learning, early stopping, AdamW
    train_pytorch.py            PyTorch+PyG GPU training for PC1
  netlist/
    netlist_exporters.py        SPICE + JSON + KiCad + CIM/E (all 4 formats)
  validation/
    erc_checker.py              60+ rules from Phase 0, 12/12 templates pass
  outputs/
    netlist_exports/            Sample: led_driver, motor_branch, transformer
    training/                   Training history JSON
    erc_test_report.json        ERC results for all 12 templates
    gnn_model_report.json       Model comparison report

Roadmap/
  circuit_ai_roadmap.html       Full 9-phase engineering roadmap

HANDOFF_PROMPT_FINAL.md         Complete prompt for new Claude chat session

═══════════════════════════════════════════════════════════════════
PHASE STATUS
────────────
Phase 0  Standards & Domain Knowledge     COMPLETE ✓
Phase 1  Dataset Pipeline                 COMPLETE ✓  (running on PC1)
Phase 2  Vision Pipeline                  COMPLETE ✓  (YOLO training on PC1)
Phase 3  GNN + Netlist Export             90% done — see HANDOFF_PROMPT_FINAL.md
Phase 4  Rules Engine (LLM + expert)      NOT STARTED
Phase 5  Diagram Renderer (SVG/DXF/PDF)   NOT STARTED
Phase 6  Input Interfaces                 NOT STARTED
Phase 7  FastAPI Backend                  NOT STARTED
Phase 8  React Frontend                   NOT STARTED
Phase 9  Testing & Evaluation             NOT STARTED

═══════════════════════════════════════════════════════════════════
HARDWARE
────────
PC1 (Linux):   2x RTX 2080 8GB  — YOLO11 training + GNN training
PC2 (Windows): GTX 1650 4GB     — ONNX inference only

PC1 YOLO CONFIG (safe, no OOM):
  device="0,1"  batch=16  imgsz=640  amp=True

PC1 INSTALL COMMANDS:
  pip install ultralytics scikit-image networkx
  pip install torch torch_geometric          # for Phase 3 PyTorch training
  pip install paddlepaddle paddleocr         # for Phase 2 OCR
  pip install experta langchain chromadb     # for Phase 4
  pip install schemdraw ezdxf reportlab      # for Phase 5

═══════════════════════════════════════════════════════════════════
HOW TO CONTINUE IN A NEW CLAUDE CHAT
──────────────────────────────────────
1. Open a new Claude chat at claude.ai
2. Open HANDOFF_PROMPT_FINAL.md
3. Copy the ENTIRE contents (Ctrl+A, Ctrl+C)
4. Paste into the new chat as your first message
5. Claude will immediately continue Phase 3 exactly where we left off
