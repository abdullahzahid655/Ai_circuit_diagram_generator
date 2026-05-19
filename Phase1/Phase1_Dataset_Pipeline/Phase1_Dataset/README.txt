# Phase 1 — Dataset Collection & Annotation Pipeline
# AI Circuit One-Line Diagram Generator
# ============================================================
#
# GENERATED SYNTHETIC DATASET STATS:
#   Total images:          6,664  (train=6,032 / val=433 / test=199)
#   Component classes:     82
#   Image resolution:      640 × 640 px
#   Annotation formats:    YOLO v8 (.txt) + COCO JSON
#   SPICE netlists:        10 circuit templates
#   OCR overlay samples:   200
#   Augmentation strats:   14 (S01–S14)
#
# PUBLIC DATASETS CATALOGUED (download separately):
#   Total datasets:        11
#   Total images avail:    30,475
#   Priority 1 datasets:   JUHCCR-v1 / CGHD / Digitize-HCD / CircuitVQA / Image2Net / KiCad
#
# QUICK START — GENERATE + TRAIN:
#   pip install ultralytics pillow numpy opencv-python-headless tqdm
#   python3 generate_synthetic_data.py
#   python3 augmentation_scripts/augmentation_pipeline.py
#   python3 spice_netlist_ocr_generator.py
#   yolo train model=yolo11x.pt data=classes.yaml epochs=300 imgsz=640 batch=8 device=0 amp=True
#
# QUICK START — DOWNLOAD PUBLIC DATASETS:
#   bash download_scripts/download_cghd.sh           (free, no login)
#   bash download_scripts/download_juhccr_v1.sh      (Kaggle API needed)
#   bash download_scripts/download_circuit_vqa.sh    (GitHub clone)
#   python3 download_scripts/convert_to_yolo.py --source all --merge
#
# FILE STRUCTURE:
#   generate_synthetic_data.py        Full synthetic generator (82 classes)
#   spice_netlist_ocr_generator.py    SPICE netlists + OCR label overlays
#   augmentation_scripts/             14-strategy augmentation pipeline
#   download_scripts/                 11 dataset download scripts + converter
#   coco_format/                      COCO JSON annotations (3 splits)
#   spice_netlists/                   10 .cir SPICE files + JSON metadata
#   metadata/                         Statistics, catalogs, phase summary
#   public_datasets/                  dataset_registry.json (AI/LLM ready)
#   samples/                          Sample images + labels (10 classes)
#   classes.yaml                      YOLO v8 dataset config (82 classes)
#
# PHASE 2 ENTRY CRITERIA:
#   □ ≥10,000 training images (download Priority 1 datasets to fill gap)
#   □ ≥200 instances per class (use copy-paste aug for rare classes)
#   □ All public datasets converted to YOLO format (convert_to_yolo.py)
#   □ classes_merged.yaml generated from merged dataset
#   □ YOLO11 baseline achieves mAP@0.5 ≥ 0.75 on val set
