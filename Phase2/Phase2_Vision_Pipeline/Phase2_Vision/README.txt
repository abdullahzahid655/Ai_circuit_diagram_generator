# Phase 2 Vision Pipeline - AI Circuit One-Line Diagram Generator
# 4 Stages: Preprocessing | YOLO11 Detection | OCR | Wire Tracing
#
# PC1 Training (2x RTX 2080):
#   pip install ultralytics
#   export CIRCUIT_YAML=/path/to/classes.yaml
#   python3 detection/train_dual_2080.py
#
# PC2 Inference (GTX 1650):
#   pip install onnxruntime-gpu
#   python3 detection/infer_pc2.py --image sketch.jpg --onnx model.onnx
#
# Full Pipeline:
#   pip install ultralytics paddlepaddle paddleocr scikit-image networkx
#   python3 pipeline/circuit_vision_pipeline.py
#
# OCR: 22/22 unit normalization tests PASS (100%)
# Wire Tracing: Zhang-Suen (1984) skeletonization - verified
# Preprocessing: Otsu 1979 + CLAHE + Hough skew - verified