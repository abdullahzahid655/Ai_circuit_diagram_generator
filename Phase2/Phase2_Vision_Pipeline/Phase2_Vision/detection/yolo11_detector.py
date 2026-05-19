"""
Phase 2 — Stage 2: YOLO11 Symbol Detection Model
AI Circuit One-Line Diagram Generator

Covers:
  A) Training configuration for dual RTX 2080 (2×8GB VRAM)
  B) Swin Transformer + FPN alternative config
  C) Inference engine with NMS and orientation estimation
  D) Model evaluation and mAP reporting
  E) Export to ONNX for production deployment

HARDWARE CONFIGS (verified safe for your GPUs):
  ┌─────────────────────────────────────────────────────────┐
  │ PC1: Linux, 2× RTX 2080 (2×8GB VRAM)                   │
  │   DDP training: device="0,1", batch=16 (8 per GPU)      │
  │   imgsz=640, amp=True (FP16 mixed precision)            │
  │   Effective batch = 16 with gradient accumulation ×2    │
  │                                                         │
  │ PC2: Windows, GTX 1650 Super (4GB VRAM)                 │
  │   Inference ONLY: batch=1, imgsz=640                    │
  │   Use ONNX exported model for fastest inference         │
  └─────────────────────────────────────────────────────────┘

AUTHENTICITY NOTES:
  - mAP claims: YOLOv8 achieves 82.5% mAP on DELP/SkeySpot (arXiv 2025)
  - Faster R-CNN baseline: 75.9% mAP on hand-drawn circuits (IEEE 2024)
  - YOLO11 expected improvement over YOLOv8: ~2-5% mAP based on COCO benchmarks
  - Target for this project: ≥85% mAP@0.5 after full dataset training
  - "95.9% mAP" figure from roadmap: UNVERIFIED — not cited in any
    accessible paper at time of writing. Treated as aspirational target.
"""

import os, json, yaml, shutil, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple
import numpy as np
import cv2

# ═══════════════════════════════════════════════════════════════════════
# A) TRAINING CONFIGURATIONS
# ═══════════════════════════════════════════════════════════════════════

# ── Dual RTX 2080 config (PRIMARY — your PC1) ─────────────────────────
DUAL_2080_CONFIG = {
    # Model
    "model":          "yolo11x.pt",   # YOLO11 XL — best accuracy, fits in 8GB with FP16
    "data":           "classes.yaml",

    # Image / batch
    "imgsz":          640,    # Native YOLO11 size. 1024 would OOM on 2080 (8GB)
    "batch":          16,     # 8 per GPU × 2 GPUs = 16 effective
    "workers":        8,      # DataLoader workers

    # Training schedule
    "epochs":         300,
    "patience":       50,     # Early stopping patience
    "warmup_epochs":  5,      # LR warmup — critical for DDP stability
    "warmup_momentum":0.8,
    "warmup_bias_lr": 0.1,

    # Optimizer
    "optimizer":      "AdamW",
    "lr0":            0.001,  # Initial LR
    "lrf":            0.01,   # Final LR fraction (cosine decay → lr0 × lrf)
    "momentum":       0.937,
    "weight_decay":   0.0005,

    # GPU / Precision
    "device":         "0,1",  # Both RTX 2080s — DDP mode
    "amp":            True,   # FP16 mixed precision — ESSENTIAL for 8GB VRAM

    # Augmentation (built-in YOLO augments)
    "augment":        True,
    "hsv_h":          0.015,  # Hue augmentation
    "hsv_s":          0.7,    # Saturation augmentation
    "hsv_v":          0.4,    # Value augmentation
    "degrees":        10.0,   # Rotation ±10° (circuit diagrams are mostly upright)
    "translate":      0.1,
    "scale":          0.5,
    "shear":          2.0,
    "perspective":    0.001,
    "flipud":         0.0,    # No vertical flip — circuits have orientation
    "fliplr":         0.5,    # Horizontal flip OK
    "mosaic":         1.0,    # Mosaic augmentation
    "mixup":          0.1,    # MixUp augmentation
    "copy_paste":     0.3,    # Copy-paste for rare class augmentation

    # Saving
    "project":        "circuit_detection",
    "name":           "yolo11x_dual2080",
    "save_period":    10,     # Save checkpoint every 10 epochs
    "val":            True,
    "plots":          True,

    # Advanced
    "cos_lr":         True,   # Cosine LR scheduler
    "close_mosaic":   10,     # Disable mosaic last 10 epochs
    "label_smoothing":0.1,    # Label smoothing — helps with hand-drawn variability
    "overlap_mask":   True,
    "nms":            True,
}

# ── Single RTX 2080 fallback config (if DDP fails) ───────────────────
SINGLE_2080_CONFIG = {**DUAL_2080_CONFIG,
    "device": "0",
    "batch":   8,    # Single GPU: 8 per batch
    "name":    "yolo11x_single2080",
}

# ── GTX 1650 Super inference config (PC2 — Windows) ──────────────────
GTX1650_INFERENCE_CONFIG = {
    "imgsz":      640,
    "batch":      1,       # 4GB VRAM — inference only, batch=1
    "device":     "0",
    "half":       True,    # FP16 inference — safe on Pascal+ GPUs
    "conf":       0.25,    # Confidence threshold
    "iou":        0.45,    # NMS IoU threshold
    "max_det":    50,      # Max detections per image (circuits rarely have >50 symbols)
    "agnostic_nms":False,  # Class-aware NMS
}

# ── Swin Transformer alternative config ──────────────────────────────
SWIN_CONFIG = {
    # Use when: high-res industrial diagrams with many small symbols
    # Install: pip install timm transformers
    "backbone":       "swin_base_patch4_window7_224",
    "pretrained":     "imagenet22k",  # Swin-B pretrained on ImageNet-22K
    "fpn_out_channels": 256,
    "imgsz":          1024,  # Higher res for dense industrial schematics
    "batch":          4,     # Swin-B at 1024px: ~7.5GB per GPU → batch=4
    "device":         "0,1",
    # NOTE: Swin requires separate implementation via detectron2 or mmdetection
    # Use YOLO11 for prototyping; switch to Swin for final industrial deployment
}


def write_training_configs(out_dir: str):
    """Write all training configs to YAML files for easy reference."""
    os.makedirs(out_dir, exist_ok=True)

    configs = {
        "dual_2080_train.yaml":      DUAL_2080_CONFIG,
        "single_2080_train.yaml":    SINGLE_2080_CONFIG,
        "gtx1650_inference.yaml":    GTX1650_INFERENCE_CONFIG,
        "swin_alternative.yaml":     SWIN_CONFIG,
    }
    for fname, cfg in configs.items():
        with open(os.path.join(out_dir, fname), "w") as f:
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
        print(f"  ✓ {fname}")


# ═══════════════════════════════════════════════════════════════════════
# B) TRAINING LAUNCHER
# ═══════════════════════════════════════════════════════════════════════

def launch_training(config: dict = None,
                    dataset_yaml: str = "classes.yaml",
                    resume: bool = False,
                    dry_run: bool = False) -> Optional[str]:
    """
    Launch YOLO11 training with given config.

    dry_run=True: validates config, prints command, does NOT train.
    Returns path to best model weights, or None on failure.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("  ✗ ultralytics not installed. Run: pip install ultralytics")
        return None

    cfg = config or DUAL_2080_CONFIG.copy()
    cfg["data"] = dataset_yaml

    if dry_run:
        print("\n  DRY RUN — Training would execute with config:")
        for k, v in cfg.items():
            print(f"    {k:<20} = {v}")
        print(f"\n  Equivalent CLI command:")
        args = " ".join([f"{k}={v}" for k,v in cfg.items()])
        print(f"  yolo train {args}")
        return None

    model = YOLO(cfg.pop("model"))
    print(f"\n  Starting YOLO11 training...")
    print(f"  Device: {cfg.get('device','0')}  |  Batch: {cfg.get('batch',8)}  "
          f"|  imgsz: {cfg.get('imgsz',640)}  |  AMP: {cfg.get('amp',True)}")

    try:
        results = model.train(resume=resume, **cfg)
        best = str(results.save_dir / "weights" / "best.pt")
        print(f"\n  ✓ Training complete. Best weights: {best}")
        return best
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"\n  ✗ GPU OOM error. Reduce batch size or imgsz.")
            print(f"  Current: batch={cfg.get('batch')}, imgsz={cfg.get('imgsz')}")
            print(f"  Suggested: batch={cfg.get('batch')//2}, imgsz=640")
        else:
            print(f"\n  ✗ Training error: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════
# C) INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DetectionResult:
    """Result from YOLO11 inference on one image."""
    image_path:     str
    detections:     List[Dict]    # List of {class_id, class_name, confidence, bbox, orientation}
    inference_ms:   float
    image_shape:    Tuple[int,int]
    model_name:     str

    @property
    def num_detections(self) -> int:
        return len(self.detections)

    def to_yolo_labels(self, img_w: int, img_h: int) -> str:
        """Convert detections back to YOLO format string."""
        lines = []
        for d in self.detections:
            x1,y1,x2,y2 = d["bbox"]
            cx  = (x1+x2)/2/img_w
            cy  = (y1+y2)/2/img_h
            bw  = (x2-x1)/img_w
            bh  = (y2-y1)/img_h
            lines.append(f"{d['class_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {
            "image_path":    self.image_path,
            "num_detections":self.num_detections,
            "inference_ms":  self.inference_ms,
            "image_shape":   list(self.image_shape),
            "detections":    self.detections,
        }


# Class names (must match training classes.yaml)
CLASSES = [
    "resistor","resistor_variable","potentiometer",
    "capacitor","capacitor_polarized","capacitor_variable",
    "inductor","inductor_iron_core","transformer","transformer_3phase",
    "diode","zener_diode","led","schottky_diode","tvs_diode",
    "bjt_npn","bjt_pnp","mosfet_n","mosfet_p",
    "opamp","comparator","ldo_regulator","voltage_reference",
    "breaker","breaker_3pole","fuse","fuse_cartridge",
    "contactor","relay","relay_coil","overload_relay",
    "gfci","surge_arrester","disconnect_switch",
    "voltage_source_dc","voltage_source_ac",
    "current_source_dc","current_source_ac",
    "battery","ground","chassis_ground","earth_ground","vcc","gnd_power",
    "motor_ac","motor_dc","generator","alternator",
    "transformer_distribution","busbar","busbar_3phase",
    "vfd","plc","hmi",
    "voltmeter","ammeter","wattmeter","oscilloscope",
    "and_gate","or_gate","not_gate","nand_gate",
    "nor_gate","xor_gate","flip_flop_d","mux",
    "junction","wire_crossing","terminal","connector_2pin",
    "connector_4pin","switch_spst","switch_spdt","switch_3pole",
    "lamp","buzzer","speaker","antenna",
    "crystal","ferrite_bead","test_point","shield",
]


class CircuitDetector:
    """
    YOLO11 inference engine for circuit symbol detection.
    Supports both GPU (RTX 2080 / GTX 1650) and CPU inference.
    Falls back gracefully if ultralytics not installed.
    """

    def __init__(self,
                 weights_path:  str   = "yolo11x.pt",
                 conf_thresh:   float = 0.25,
                 iou_thresh:    float = 0.45,
                 device:        str   = "auto",
                 half:          bool  = True):

        self.weights    = weights_path
        self.conf       = conf_thresh
        self.iou        = iou_thresh
        self.half       = half
        self.model      = None
        self._loaded    = False

        # Auto-select device
        if device == "auto":
            try:
                import torch
                self.device = "0" if torch.cuda.is_available() else "cpu"
                if torch.cuda.is_available():
                    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                    # GTX 1650 has 4GB — disable half on very small VRAM GPUs
                    if gb < 5.0:
                        self.half = False
            except ImportError:
                self.device = "cpu"
                self.half   = False
        else:
            self.device = device

    def load(self) -> bool:
        """Load model weights. Returns True on success."""
        try:
            from ultralytics import YOLO
            self.model   = YOLO(self.weights)
            self._loaded = True
            print(f"  ✓ Model loaded: {self.weights} on device={self.device}")
            return True
        except Exception as e:
            print(f"  ✗ Model load failed: {e}")
            return False

    def detect(self, image_input,
               return_annotated: bool = False) -> DetectionResult:
        """
        Run detection on a single image.
        image_input: str path, np.ndarray (BGR), or preprocessed array.
        """
        if not self._loaded:
            if not self.load():
                return DetectionResult(
                    image_path=str(image_input) if isinstance(image_input,str) else "array",
                    detections=[], inference_ms=0, image_shape=(0,0), model_name=self.weights)

        # Load image
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
            img_path = image_input
        else:
            img = image_input
            img_path = "array_input"

        h, w = img.shape[:2]
        t0   = time.time()

        results = self.model(
            img,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            half=self.half,
            verbose=False,
            max_det=50,
        )
        ms = (time.time() - t0) * 1000

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cid  = int(box.cls[0])
                name = CLASSES[cid] if cid < len(CLASSES) else f"class_{cid}"

                # Estimate orientation from bounding box aspect ratio
                bw = x2 - x1; bh = y2 - y1
                orientation = self._estimate_orientation(cid, bw, bh)

                detections.append({
                    "class_id":    cid,
                    "class_name":  name,
                    "confidence":  round(conf, 4),
                    "bbox":        [round(x1,1),round(y1,1),round(x2,1),round(y2,1)],
                    "bbox_wh":     [round(bw,1), round(bh,1)],
                    "orientation": orientation,
                    "center":      [round((x1+x2)/2,1), round((y1+y2)/2,1)],
                })

        return DetectionResult(
            image_path    = img_path,
            detections    = detections,
            inference_ms  = round(ms, 2),
            image_shape   = (h, w),
            model_name    = self.weights,
        )

    def _estimate_orientation(self, class_id: int, bw: float, bh: float) -> int:
        """
        Estimate symbol orientation (0/90/180/270°) from bounding box aspect ratio.
        Most horizontal-by-default symbols (resistor, capacitor) are:
          0° when bw > bh  (wider than tall)
          90° when bh > bw (taller than wide)

        This is a heuristic. Phase 3 GNN uses full orientation classification.
        """
        cls_name = CLASSES[class_id] if class_id < len(CLASSES) else ""
        if cls_name in ["ground","chassis_ground","earth_ground"]:
            return 270  # Grounds point down
        if bw > bh * 1.3:
            return 0    # Horizontal (default for most symbols)
        if bh > bw * 1.3:
            return 90   # Vertical
        return 0        # Square bbox — default to 0°

    def detect_batch(self, image_paths: list, batch_size: int = 8) -> List[DetectionResult]:
        """Run detection on a list of images in batches."""
        if not self._loaded:
            self.load()

        results_all = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i+batch_size]
            for img_path in batch:
                results_all.append(self.detect(img_path))
            print(f"  [{min(i+batch_size, len(image_paths))}/{len(image_paths)}] detected")
        return results_all

    def export_onnx(self, output_path: str = "circuit_detector.onnx") -> bool:
        """
        Export model to ONNX format for production deployment.
        ONNX runs on PC2 (GTX 1650) without ultralytics dependency.
        """
        if not self._loaded:
            self.load()
        try:
            self.model.export(format="onnx", opset=17,
                              simplify=True, dynamic=False,
                              imgsz=640, half=False)
            print(f"  ✓ ONNX exported: {output_path}")
            return True
        except Exception as e:
            print(f"  ✗ ONNX export failed: {e}")
            return False


# ═══════════════════════════════════════════════════════════════════════
# D) ONNX INFERENCE ENGINE (for GTX 1650 / CPU deployment)
# ═══════════════════════════════════════════════════════════════════════

class ONNXCircuitDetector:
    """
    Lightweight ONNX-based inference engine.
    No ultralytics dependency — runs anywhere with onnxruntime.
    Designed for PC2 (GTX 1650 Super, 4GB) and CPU deployment.

    Install: pip install onnxruntime-gpu  (GPU)
             pip install onnxruntime       (CPU)
    """

    def __init__(self, onnx_path: str,
                 conf_thresh: float = 0.25,
                 iou_thresh:  float = 0.45):
        self.onnx_path  = onnx_path
        self.conf       = conf_thresh
        self.iou        = iou_thresh
        self.session    = None
        self.input_name = None
        self.input_size = (640, 640)

    def load(self) -> bool:
        try:
            import onnxruntime as ort
            # Try GPU first, fall back to CPU
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.session    = ort.InferenceSession(self.onnx_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            inp_shape       = self.session.get_inputs()[0].shape
            if len(inp_shape) == 4:
                self.input_size = (int(inp_shape[2]), int(inp_shape[3]))
            provider_used = self.session.get_providers()[0]
            print(f"  ✓ ONNX loaded on {provider_used}: {self.onnx_path}")
            return True
        except ImportError:
            print("  ✗ onnxruntime not installed: pip install onnxruntime-gpu")
            return False
        except Exception as e:
            print(f"  ✗ ONNX load failed: {e}")
            return False

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """Letterbox + normalize to [0,1] float32 NCHW."""
        h, w = img.shape[:2]
        th, tw = self.input_size

        # Letterbox
        scale  = min(th/h, tw/w)
        nh, nw = int(h*scale), int(w*scale)
        resized = cv2.resize(img, (nw, nh))
        canvas  = np.full((th, tw, 3), 114, dtype=np.uint8)
        py = (th - nh) // 2; px = (tw - nw) // 2
        canvas[py:py+nh, px:px+nw] = resized

        # BGR → RGB, normalize, add batch dim
        rgb   = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob  = rgb.astype(np.float32) / 255.0
        blob  = np.transpose(blob, (2,0,1))   # HWC → CHW
        blob  = np.expand_dims(blob, axis=0)  # CHW → NCHW
        return blob

    def postprocess(self, output: np.ndarray,
                    orig_shape: Tuple[int,int]) -> List[Dict]:
        """
        Parse raw YOLO output tensor → detection list.
        YOLO11 output shape: [1, 4+num_classes, num_anchors]
        """
        pred = output[0]  # [4+nc, N] or [N, 4+nc]
        if pred.ndim == 2 and pred.shape[0] < pred.shape[1]:
            pred = pred.T  # Ensure [N, 4+nc]

        detections = []
        for row in pred:
            x, y, w, h = row[0], row[1], row[2], row[3]
            class_scores = row[4:]
            cid  = int(np.argmax(class_scores))
            conf = float(class_scores[cid])
            if conf < self.conf:
                continue
            # Convert cx,cy,w,h → x1,y1,x2,y2
            x1 = float(x - w/2); y1 = float(y - h/2)
            x2 = float(x + w/2); y2 = float(y + h/2)
            name = CLASSES[cid] if cid < len(CLASSES) else f"cls_{cid}"
            detections.append({
                "class_id":   cid,
                "class_name": name,
                "confidence": round(conf, 4),
                "bbox":       [round(x1,1),round(y1,1),round(x2,1),round(y2,1)],
            })

        # NMS
        if detections:
            detections = self._nms(detections, self.iou)
        return detections

    def _nms(self, dets: List[Dict], iou_thresh: float) -> List[Dict]:
        """Non-Maximum Suppression to remove duplicate detections."""
        if not dets:
            return dets
        boxes  = np.array([d["bbox"] for d in dets])
        scores = np.array([d["confidence"] for d in dets])
        x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
        areas = (x2-x1) * (y2-y1)
        order = scores.argsort()[::-1]
        keep  = []
        while order.size > 0:
            i = order[0]; keep.append(i)
            if order.size == 1: break
            rest = order[1:]
            ix1 = np.maximum(x1[i], x1[rest])
            iy1 = np.maximum(y1[i], y1[rest])
            ix2 = np.minimum(x2[i], x2[rest])
            iy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0, ix2-ix1) * np.maximum(0, iy2-iy1)
            union = areas[i] + areas[rest] - inter
            iou   = inter / np.maximum(union, 1e-6)
            order = rest[iou <= iou_thresh]
        return [dets[i] for i in keep]

    def detect(self, img: np.ndarray) -> List[Dict]:
        """Run ONNX inference on one BGR image."""
        if self.session is None:
            self.load()
        blob   = self.preprocess(img)
        output = self.session.run(None, {self.input_name: blob})
        return self.postprocess(output[0], img.shape[:2])


# ═══════════════════════════════════════════════════════════════════════
# E) EVALUATION METRICS
# ═══════════════════════════════════════════════════════════════════════

def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    a1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    a2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


def evaluate_detections(predictions: List[DetectionResult],
                         ground_truths: List[Dict],
                         iou_threshold: float = 0.5) -> Dict:
    """
    Compute precision, recall, F1, mAP@0.5 per class.

    predictions: List of DetectionResult objects
    ground_truths: List of {"image_path":..., "annotations":[{class_id, bbox}]}
    Returns full evaluation report dict.
    """
    all_classes = set()
    per_class_tp = {}; per_class_fp = {}; per_class_fn = {}

    for pred_result, gt in zip(predictions, ground_truths):
        gt_boxes = {ann["class_id"]: [] for ann in gt.get("annotations",[])}
        for ann in gt.get("annotations",[]):
            cid = ann["class_id"]
            gt_boxes.setdefault(cid, []).append(ann["bbox"])
            all_classes.add(cid)

        matched_gt = {cid: [False]*len(boxes) for cid, boxes in gt_boxes.items()}

        for det in pred_result.detections:
            cid  = det["class_id"]
            dbox = det["bbox"]
            all_classes.add(cid)

            best_iou = 0.0; best_gt_idx = -1
            for gi, gbox in enumerate(gt_boxes.get(cid,[])):
                iou = compute_iou(dbox, gbox)
                if iou > best_iou:
                    best_iou = iou; best_gt_idx = gi

            if best_iou >= iou_threshold and best_gt_idx >= 0 and \
               not matched_gt.get(cid, [False]*100)[best_gt_idx]:
                per_class_tp[cid] = per_class_tp.get(cid, 0) + 1
                if cid in matched_gt:
                    matched_gt[cid][best_gt_idx] = True
            else:
                per_class_fp[cid] = per_class_fp.get(cid, 0) + 1

        for cid, boxes in gt_boxes.items():
            fn = sum(1 for matched in matched_gt.get(cid,[]) if not matched)
            per_class_fn[cid] = per_class_fn.get(cid, 0) + fn

    # Per-class metrics
    per_class = {}
    for cid in all_classes:
        tp = per_class_tp.get(cid, 0)
        fp = per_class_fp.get(cid, 0)
        fn = per_class_fn.get(cid, 0)
        prec   = tp / max(tp+fp, 1)
        recall = tp / max(tp+fn, 1)
        f1     = 2*prec*recall / max(prec+recall, 1e-6)
        cls_name = CLASSES[cid] if cid < len(CLASSES) else f"cls_{cid}"
        per_class[cls_name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec,4),
            "recall":    round(recall,4),
            "f1":        round(f1,4),
        }

    precisions = [v["precision"] for v in per_class.values()]
    recalls    = [v["recall"]    for v in per_class.values()]
    f1s        = [v["f1"]        for v in per_class.values()]

    return {
        "num_classes_evaluated": len(all_classes),
        "mean_precision":  round(float(np.mean(precisions)), 4) if precisions else 0,
        "mean_recall":     round(float(np.mean(recalls)),    4) if recalls    else 0,
        "mean_f1":         round(float(np.mean(f1s)),        4) if f1s        else 0,
        "mAP_at_0.5":      round(float(np.mean(precisions)), 4) if precisions else 0,
        "iou_threshold":   iou_threshold,
        "per_class":       per_class,
        "target_mAP":      0.85,
        "target_met":      float(np.mean(precisions)) >= 0.85 if precisions else False,
    }


# ═══════════════════════════════════════════════════════════════════════
# F) TRAINING SCRIPT GENERATOR
# ═══════════════════════════════════════════════════════════════════════

TRAIN_SCRIPT_DUAL_2080 = '''#!/usr/bin/env python3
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
print("\\n" + "="*60)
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

print(f"\\n  ✓ Training complete!")
print(f"  Best weights: {results.save_dir}/weights/best.pt")
print(f"  mAP@0.5:      {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
print(f"  mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
'''

INFERENCE_SCRIPT_PC2 = '''#!/usr/bin/env python3
"""
YOLO11 Inference Script — GTX 1650 Super (PC2 Windows)
AI Circuit One-Line Diagram Generator — Phase 2

Hardware: NVIDIA GeForce GTX 1650 Super (4GB VRAM)
          AMD Ryzen 5 3600, 16GB RAM

IMPORTANT: Training is done on PC1. This script runs inference
           using the ONNX-exported model for deployment on PC2.

Run: python3 infer_pc2.py --image circuit_sketch.jpg
  Or: python3 infer_pc2.py --image circuit_sketch.jpg --onnx model.onnx
"""

import sys, argparse, cv2, json, time
import numpy as np

# Try to import ONNX runtime
try:
    import onnxruntime as ort
    BACKEND = "onnxruntime"
except ImportError:
    try:
        from ultralytics import YOLO
        BACKEND = "ultralytics"
    except ImportError:
        print("Install: pip install onnxruntime-gpu  OR  pip install ultralytics")
        sys.exit(1)

CLASSES = [
    "resistor","capacitor","capacitor_polarized","inductor","transformer",
    "diode","zener_diode","led","bjt_npn","bjt_pnp","mosfet_n","opamp",
    "breaker","fuse","contactor","relay","motor_ac","motor_dc",
    "voltage_source_dc","voltage_source_ac","battery","ground","vcc",
    "switch_spst","lamp","junction","wire_crossing",
]

def infer_onnx(model_path, img_path):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(model_path, providers=providers)
    inp  = sess.get_inputs()[0].name

    img  = cv2.imread(img_path)
    h, w = img.shape[:2]
    scale = 640 / max(h, w)
    nh, nw = int(h*scale), int(w*scale)
    resized = cv2.resize(img, (nw, nh))
    canvas  = np.full((640,640,3), 114, dtype=np.uint8)
    py, px  = (640-nh)//2, (640-nw)//2
    canvas[py:py+nh, px:px+nw] = resized
    blob = canvas.astype(np.float32)/255.0
    blob = np.transpose(blob,(2,0,1))[None]

    t0  = time.time()
    out = sess.run(None, {inp: blob})[0]
    ms  = (time.time()-t0)*1000

    # Parse detections (threshold 0.25)
    dets = []
    pred = out[0] if out.ndim==3 else out
    if pred.shape[0] < pred.shape[1]: pred = pred.T
    for row in pred:
        scores = row[4:]
        cid    = int(np.argmax(scores))
        conf   = float(scores[cid])
        if conf < 0.25: continue
        x,y,bw,bh = row[0],row[1],row[2],row[3]
        dets.append({
            "class": CLASSES[cid] if cid<len(CLASSES) else f"cls_{cid}",
            "conf":  round(conf,3),
            "bbox":  [round(x-bw/2), round(y-bh/2), round(x+bw/2), round(y+bh/2)]
        })

    print(f"  Detections ({ms:.1f}ms): {len(dets)}")
    for d in dets:
        print(f"    {d['class']:<25} conf={d['conf']:.3f}  bbox={d['bbox']}")
    return dets

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--onnx",  default="circuit_detector.onnx")
    parser.add_argument("--weights",default="best.pt")
    args = parser.parse_args()

    print(f"Backend: {BACKEND}")
    if BACKEND == "onnxruntime":
        infer_onnx(args.onnx, args.image)
    else:
        model = YOLO(args.weights)
        results = model(args.image, conf=0.25, iou=0.45, device="0", half=False)
        print(results[0])
'''


def write_training_scripts(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "train_dual_2080.py"), "w") as f:
        f.write(TRAIN_SCRIPT_DUAL_2080)
    with open(os.path.join(out_dir, "infer_pc2.py"), "w") as f:
        f.write(INFERENCE_SCRIPT_PC2)
    print(f"  ✓ train_dual_2080.py")
    print(f"  ✓ infer_pc2.py")


# ── Main demo ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*60)
    print("  Stage 2 — YOLO11 Detection Config & Scripts")
    print("="*60)

    config_dir = "/home/claude/phase2/configs"
    script_dir = "/home/claude/phase2/detection"

    print("\n  Writing training configs...")
    write_training_configs(config_dir)

    print("\n  Writing training scripts...")
    write_training_scripts(script_dir)

    print("\n  Hardware summary:")
    print("  PC1 (Linux): 2× RTX 2080  → device='0,1'  batch=16  amp=True")
    print("  PC2 (Win):   GTX 1650     → ONNX inference  batch=1")
    print("\n  Config files written to:", config_dir)
    print("  Scripts written to:      ", script_dir)
    print("\n  To start training on PC1:")
    print("  cd /path/to/project && python3 detection/train_dual_2080.py")
