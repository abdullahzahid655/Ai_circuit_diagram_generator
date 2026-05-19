"""
Phase 2 — Full Integrated Pipeline
AI Circuit One-Line Diagram Generator

Chains all 4 stages into one complete vision pipeline:
  Stage 1 → Preprocessing
  Stage 2 → YOLO11 Symbol Detection
  Stage 3 → OCR Value Extraction
  Stage 4 → Wire Tracing & Graph Construction

Input:  Raw image (hand-drawn sketch / scan / photo)
Output: CircuitGraph (nodes + edges + values) ready for Phase 3 GNN

Usage:
  from pipeline.circuit_vision_pipeline import CircuitVisionPipeline
  pipeline = CircuitVisionPipeline(weights="best.pt")
  result   = pipeline.process("circuit_sketch.jpg")
  print(result.graph.to_netlist_dict())
"""

import os, json, time
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from pathlib import Path

# Stage imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.image_preprocessor  import CircuitPreprocessor, PreprocessResult
from wire_tracing.wire_tracer           import WireTracer, CircuitGraph


@dataclass
class PipelineResult:
    """Full result from the Phase 2 vision pipeline."""
    input_path:      str
    success:         bool
    # Stage outputs
    preprocess:      Optional[PreprocessResult]  = None
    detections:      List[Dict]                  = field(default_factory=list)
    value_pairs:     List[Dict]                  = field(default_factory=list)
    graph:           Optional[CircuitGraph]       = None
    # Timing
    time_preprocess_ms:  float = 0.0
    time_detection_ms:   float = 0.0
    time_ocr_ms:         float = 0.0
    time_wire_ms:        float = 0.0
    time_total_ms:       float = 0.0
    # Quality
    quality_score:   float = 0.0
    warnings:        List[str] = field(default_factory=list)
    error:           Optional[str] = None

    def to_summary_dict(self) -> dict:
        return {
            "input":           self.input_path,
            "success":         self.success,
            "quality_score":   self.quality_score,
            "num_symbols":     len(self.detections),
            "num_edges":       len(self.graph.edges) if self.graph else 0,
            "num_values":      sum(1 for v in self.value_pairs if v.get("value")),
            "timing": {
                "preprocess_ms": self.time_preprocess_ms,
                "detection_ms":  self.time_detection_ms,
                "ocr_ms":        self.time_ocr_ms,
                "wire_ms":       self.time_wire_ms,
                "total_ms":      self.time_total_ms,
            },
            "warnings": self.warnings,
        }


class CircuitVisionPipeline:
    """
    Orchestrates the complete Phase 2 vision pipeline.
    Gracefully degrades when optional components (YOLO, PaddleOCR) are absent.
    """

    def __init__(self,
                 weights_path:  str   = "best.pt",
                 conf_thresh:   float = 0.25,
                 iou_thresh:    float = 0.45,
                 device:        str   = "auto",
                 use_ocr:       bool  = True,
                 use_gpu_ocr:   bool  = False,
                 target_size:   int   = 640,
                 debug_dir:     str   = None):

        self.weights      = weights_path
        self.conf         = conf_thresh
        self.iou          = iou_thresh
        self.device       = device
        self.use_ocr      = use_ocr
        self.target_size  = target_size
        self.debug_dir    = debug_dir

        # Stage 1
        self.preprocessor = CircuitPreprocessor(
            target_size = target_size,
            debug_dir   = os.path.join(debug_dir, "s1_preprocess") if debug_dir else None,
            verbose     = False,
        )

        # Stage 2 — YOLO11 detector (optional dependency)
        self.detector = None
        self._detector_ok = False
        try:
            from detection.yolo11_detector import CircuitDetector
            self.detector     = CircuitDetector(
                weights_path = weights_path,
                conf_thresh  = conf_thresh,
                iou_thresh   = iou_thresh,
                device       = device,
            )
        except ImportError:
            pass

        # Stage 3 — OCR (optional dependency)
        self.ocr_extractor = None
        self._ocr_ok = False
        if use_ocr:
            try:
                from ocr.value_extractor import ComponentValueExtractor
                self.ocr_extractor = ComponentValueExtractor(use_gpu=use_gpu_ocr)
            except ImportError:
                pass

        # Stage 4 — Wire tracer
        self.wire_tracer = WireTracer(
            debug_dir = os.path.join(debug_dir, "s4_wire") if debug_dir else None
        )

    def warm_up(self):
        """Pre-load all models to avoid cold-start latency on first image."""
        print("  Warming up pipeline stages...")
        if self.detector:
            self.detector.load()
        if self.ocr_extractor:
            self.ocr_extractor.warm_up()
        print("  ✓ Pipeline ready")

    def process(self, image_input,
                blueprint_mode: bool = False) -> PipelineResult:
        """
        Process one image through the full pipeline.

        image_input: file path (str) or numpy array (BGR)
        Returns: PipelineResult
        """
        t_global = time.time()
        result   = PipelineResult(
            input_path = str(image_input) if isinstance(image_input, str) else "array",
            success    = False,
        )

        # ── Stage 1: Preprocessing ────────────────────────────────────
        t0 = time.time()
        prep = self.preprocessor.process(image_input, blueprint_mode=blueprint_mode)
        result.time_preprocess_ms = round((time.time()-t0)*1000, 1)

        if not prep.success:
            result.error    = f"Stage 1 failed: {prep.error}"
            result.warnings = prep.warnings
            return result

        result.preprocess    = prep
        result.quality_score = prep.quality_score
        result.warnings.extend(prep.warnings)

        if prep.quality_score < 0.1:
            result.warnings.append(
                f"Low quality score ({prep.quality_score:.3f}) — "
                "results may be unreliable. Consider re-scanning at higher resolution."
            )

        processed_img = prep.image  # Preprocessed BGR 640×640
        binary_img    = prep.image_binary

        # ── Stage 2: Symbol Detection ─────────────────────────────────
        t0 = time.time()
        if self.detector and (self._detector_ok or self.detector.load()):
            self._detector_ok = True
            det_result = self.detector.detect(processed_img)
            result.detections          = det_result.detections
            result.time_detection_ms   = round(det_result.inference_ms, 1)
        else:
            result.warnings.append(
                "Stage 2 (YOLO11) not available — "
                "install: pip install ultralytics  and provide weights file."
            )
            result.time_detection_ms = round((time.time()-t0)*1000, 1)

        # ── Stage 3: OCR Value Extraction ─────────────────────────────
        t0 = time.time()
        if self.ocr_extractor and result.detections:
            try:
                pairs = self.ocr_extractor.extract_all(
                    processed_img, result.detections)
                result.value_pairs = [
                    {
                        "symbol_class": p.symbol_class,
                        "symbol_bbox":  p.symbol_bbox,
                        "value": {
                            "raw":        p.value.raw_text,
                            "normalized": p.value.normalized,
                            "unit":       p.value.unit,
                            "type":       p.value.value_type,
                            "confidence": p.value.confidence,
                        } if p.value else None,
                        "ocr_distance_px": p.association_distance_px,
                    }
                    for p in pairs
                ]
                # Attach values back to detections
                for i, vp in enumerate(result.value_pairs):
                    if i < len(result.detections) and vp["value"]:
                        result.detections[i]["value"] = vp["value"]
            except Exception as e:
                result.warnings.append(f"Stage 3 OCR error: {e}")
        else:
            result.warnings.append(
                "Stage 3 (OCR) not available — "
                "install: pip install paddlepaddle paddleocr"
            )
        result.time_ocr_ms = round((time.time()-t0)*1000, 1)

        # ── Stage 4: Wire Tracing ─────────────────────────────────────
        t0 = time.time()
        try:
            graph = self.wire_tracer.process(
                binary_img if binary_img is not None else processed_img,
                result.detections
            )
            result.graph = graph
        except Exception as e:
            result.warnings.append(f"Stage 4 wire tracing error: {e}")
        result.time_wire_ms = round((time.time()-t0)*1000, 1)

        result.time_total_ms = round((time.time()-t_global)*1000, 1)
        result.success       = True
        return result

    def process_batch(self, input_dir:  str,
                            output_dir: str,
                            extensions: tuple = (".jpg",".jpeg",".png")) -> List[Dict]:
        """Process all images in a directory."""
        os.makedirs(output_dir, exist_ok=True)
        paths   = [p for p in Path(input_dir).rglob("*")
                   if p.suffix.lower() in extensions]
        summaries = []
        print(f"\n  Batch processing: {len(paths)} images")
        for i, path in enumerate(paths):
            r = self.process(str(path))
            summary = r.to_summary_dict()
            # Save graph
            if r.graph:
                gpath = os.path.join(output_dir, path.stem+"_graph.json")
                with open(gpath,"w") as f:
                    json.dump(r.graph.to_netlist_dict(), f, indent=2)
                summary["graph_saved"] = gpath
            summaries.append(summary)
            print(f"  [{i+1}/{len(paths)}] {path.name}  "
                  f"symbols={summary['num_symbols']}  "
                  f"edges={summary['num_edges']}  "
                  f"total={summary['timing']['total_ms']}ms")
        # Save batch report
        report_path = os.path.join(output_dir, "batch_report.json")
        with open(report_path,"w") as f:
            json.dump({"total":len(paths), "results":summaries}, f, indent=2)
        print(f"\n  ✓ Batch report: {report_path}")
        return summaries

    def draw_full_result(self, image: np.ndarray,
                          result: PipelineResult) -> np.ndarray:
        """Draw all pipeline outputs onto image for visual inspection."""
        vis = image.copy() if len(image.shape)==3 else \
              cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        # Draw detections
        for det in result.detections:
            x1,y1,x2,y2 = [int(c) for c in det.get("bbox",[0,0,0,0])]
            cls  = det.get("class_name","")
            conf = det.get("confidence",0)
            val  = det.get("value")
            # Box color by domain
            POWER_CLS = {"breaker","fuse","contactor","motor_ac","motor_dc",
                         "transformer","busbar","busbar_3phase","vfd","plc"}
            color = (255,100,0) if cls in POWER_CLS else (0,200,0)
            cv2.rectangle(vis,(x1,y1),(x2,y2),color,2)
            label = f"{cls} {conf:.2f}"
            if val:
                label += f" [{val.get('raw','?')}]"
            cv2.putText(vis,label,(x1,y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,color,1)
        # Draw wire graph
        if result.graph:
            vis = self.wire_tracer.visualize(vis, result.graph)
        return vis


# ── CLI entry point ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  Phase 2 — Full Vision Pipeline DEMO")
    print("=" * 60)

    SAMPLE_DIR = "/home/claude/phase1/synthetic_data/images/val"
    OUT_DIR    = "/home/claude/phase2/outputs/pipeline_demo"
    os.makedirs(OUT_DIR, exist_ok=True)

    pipeline = CircuitVisionPipeline(
        weights_path = "yolo11x.pt",     # Not present yet — Stage 2 will warn
        use_ocr      = True,             # OCR models may not be installed
        target_size  = 640,
        debug_dir    = OUT_DIR,
    )

    # Process a few sample images
    sample_imgs = list(Path(SAMPLE_DIR).glob("*.jpg"))[:3]

    all_summaries = []
    for img_path in sample_imgs:
        print(f"\n  Processing: {img_path.name}")
        r = pipeline.process(str(img_path))
        s = r.to_summary_dict()
        all_summaries.append(s)

        print(f"  Stage 1 (preprocess):  {r.time_preprocess_ms:6.1f}ms  "
              f"quality={r.quality_score:.3f}")
        print(f"  Stage 2 (detection):   {r.time_detection_ms:6.1f}ms  "
              f"symbols={len(r.detections)}")
        print(f"  Stage 3 (OCR):         {r.time_ocr_ms:6.1f}ms  "
              f"values={sum(1 for v in r.value_pairs if v.get('value'))}")
        print(f"  Stage 4 (wire trace):  {r.time_wire_ms:6.1f}ms  "
              f"edges={len(r.graph.edges) if r.graph else 0}")
        print(f"  TOTAL:                 {r.time_total_ms:6.1f}ms")

        if r.warnings:
            for w in r.warnings[:2]:
                print(f"  ⚠ {w[:80]}")

        # Save visualization
        if r.preprocess and r.preprocess.image is not None:
            vis = pipeline.draw_full_result(r.preprocess.image, r)
            cv2.imwrite(os.path.join(OUT_DIR, f"{img_path.stem}_result.jpg"), vis)

        # Save graph
        if r.graph:
            gp = os.path.join(OUT_DIR, f"{img_path.stem}_graph.json")
            with open(gp,"w") as f:
                json.dump(r.graph.to_netlist_dict(), f, indent=2)

    # Save summary report
    report = {
        "phase":         "Phase 2 — Computer Vision Pipeline",
        "stages":        ["S1 Preprocessing","S2 YOLO11 Detection",
                          "S3 OCR Value Extraction","S4 Wire Tracing"],
        "hardware":      "PC1: 2× RTX 2080 (training) | PC2: GTX 1650 (inference)",
        "pipeline_results": all_summaries,
    }
    with open(os.path.join(OUT_DIR,"pipeline_report.json"),"w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  ✓ Demo complete. Results saved to: {OUT_DIR}")
    print(f"  Note: Stage 2 (YOLO11) requires 'pip install ultralytics' + trained weights")
    print(f"  Note: Stage 3 (OCR) requires 'pip install paddlepaddle paddleocr'")
