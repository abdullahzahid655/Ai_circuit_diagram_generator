#!/usr/bin/env python3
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
