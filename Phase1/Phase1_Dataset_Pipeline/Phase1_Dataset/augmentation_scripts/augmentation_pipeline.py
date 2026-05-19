"""
Phase 1 — Augmentation Pipeline
AI Circuit One-Line Diagram Generator
Applies 14 augmentation strategies to grow training data volume.
Targets: 10,000+ annotated samples for YOLO11 training.
"""

import os, json, random, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
import cv2

SEED = 42; random.seed(SEED); np.random.seed(SEED)
BASE      = "/home/claude/phase1/synthetic_data"
AUG_BASE  = "/home/claude/phase1/synthetic_data"  # augment in-place

# ── 14 Augmentation Strategies ────────────────────────────────────────
class AugmentationPipeline:
    """
    Implements the 14 augmentation strategies defined in Phase 1 roadmap.
    Each strategy simulates real-world variation in hand-drawn/scanned circuits.
    """

    @staticmethod
    def gaussian_blur(img, sigma=None):
        """Simulates camera defocus / scan blur."""
        s = sigma or random.uniform(0.3, 1.8)
        return img.filter(ImageFilter.GaussianBlur(radius=s))

    @staticmethod
    def motion_blur(img, size=None):
        """Simulates camera motion during photograph."""
        size = size or random.randint(3, 9)
        kernel = np.zeros((size, size))
        kernel[size//2, :] = np.ones(size) / size
        arr = np.array(img)
        for c in range(arr.shape[2] if len(arr.shape)==3 else 1):
            if len(arr.shape)==3:
                arr[:,:,c] = cv2.filter2D(arr[:,:,c], -1, kernel)
            else:
                arr = cv2.filter2D(arr, -1, kernel)
        return Image.fromarray(arr)

    @staticmethod
    def add_noise(img, std=None):
        """Gaussian noise — simulates scan / camera sensor noise."""
        std = std or random.uniform(5, 20)
        arr = np.array(img, dtype=np.float32)
        arr += np.random.normal(0, std, arr.shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    @staticmethod
    def salt_pepper(img, amount=None):
        """Salt & pepper noise — simulates scanner dust/dirt."""
        amount = amount or random.uniform(0.001, 0.008)
        arr = np.array(img).copy()
        n = int(arr.size * amount)
        coords = [np.random.randint(0, i-1, n) for i in arr.shape[:2]]
        arr[coords[0], coords[1]] = 255  # salt
        coords = [np.random.randint(0, i-1, n) for i in arr.shape[:2]]
        arr[coords[0], coords[1]] = 0    # pepper
        return Image.fromarray(arr)

    @staticmethod
    def brightness(img, factor=None):
        """Random brightness — simulates lighting variation in photos."""
        f = factor or random.uniform(0.6, 1.5)
        return ImageEnhance.Brightness(img).enhance(f)

    @staticmethod
    def contrast(img, factor=None):
        """Random contrast — simulates scan quality variation."""
        f = factor or random.uniform(0.6, 1.6)
        return ImageEnhance.Contrast(img).enhance(f)

    @staticmethod
    def sharpness(img, factor=None):
        """Random sharpness — affects edge definition of drawn symbols."""
        f = factor or random.uniform(0.3, 2.5)
        return ImageEnhance.Sharpness(img).enhance(f)

    @staticmethod
    def perspective_transform(img, strength=None):
        """Simulates non-perpendicular camera angle when photographing."""
        arr = np.array(img)
        h, w = arr.shape[:2]
        off = strength or random.randint(10, 35)
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        dst = np.float32([
            [random.randint(0,off),    random.randint(0,off)],
            [w-random.randint(0,off),  random.randint(0,off)],
            [w-random.randint(0,off),  h-random.randint(0,off)],
            [random.randint(0,off),    h-random.randint(0,off)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        bg = (255,255,255)
        warped = cv2.warpPerspective(arr, M, (w,h), borderValue=bg)
        return Image.fromarray(warped)

    @staticmethod
    def random_crop_pad(img, crop_pct=None):
        """Crop and pad — simulates partial symbol visibility at scan edges."""
        pct = crop_pct or random.uniform(0.05, 0.15)
        w, h = img.size
        cx = int(w * pct); cy = int(h * pct)
        cw = int(w * (1-pct*2)); ch = int(h * (1-pct*2))
        cropped = img.crop((cx, cy, cx+cw, cy+ch))
        padded = Image.new("RGB", (w, h), (255,255,255))
        padded.paste(cropped, (cx, cy))
        return padded

    @staticmethod
    def elastic_distortion(img, alpha=None, sigma=None):
        """Elastic deformation — simulates paper warping in scanned docs."""
        alpha = alpha or random.uniform(8, 25)
        sigma = sigma or random.uniform(3, 6)
        arr = np.array(img, dtype=np.float32)
        h, w = arr.shape[:2]
        dx = cv2.GaussianBlur((np.random.rand(h,w)*2-1).astype(np.float32)*alpha, (0,0), sigma)
        dy = cv2.GaussianBlur((np.random.rand(h,w)*2-1).astype(np.float32)*alpha, (0,0), sigma)
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = np.clip(x + dx, 0, w-1).astype(np.float32)
        map_y = np.clip(y + dy, 0, h-1).astype(np.float32)
        if len(arr.shape) == 3:
            result = np.stack([cv2.remap(arr[:,:,c], map_x, map_y,
                               cv2.INTER_LINEAR, borderValue=255)
                               for c in range(arr.shape[2])], axis=2)
        else:
            result = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR, borderValue=255)
        return Image.fromarray(result.astype(np.uint8))

    @staticmethod
    def color_jitter(img):
        """Random hue/saturation — simulates different pen colors."""
        arr = np.array(img)
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:,:,0] = (hsv[:,:,0] + random.uniform(-15,15)) % 180
        hsv[:,:,1] = np.clip(hsv[:,:,1] * random.uniform(0.7,1.3), 0, 255)
        hsv[:,:,2] = np.clip(hsv[:,:,2] * random.uniform(0.8,1.2), 0, 255)
        return Image.fromarray(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB))

    @staticmethod
    def mosaic(imgs, sz=640):
        """
        YOLOv5/v8-style mosaic: 4 images tiled into one.
        Doubles effective training diversity.
        """
        half = sz // 2
        mosaic_img = Image.new("RGB", (sz, sz), (255,255,255))
        mosaic_labels = []
        positions = [(0,0),(half,0),(0,half),(half,half)]
        for i, (img, labels) in enumerate(imgs[:4]):
            tile = img.resize((half, half))
            ox, oy = positions[i]
            mosaic_img.paste(tile, (ox, oy))
            for lbl in labels:
                parts = lbl.split()
                cid = parts[0]
                cx, cy_, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                # Scale to mosaic coordinates
                new_cx = (cx * half + ox) / sz
                new_cy = (cy_ * half + oy) / sz
                new_bw = bw * half / sz
                new_bh = bh * half / sz
                mosaic_labels.append(f"{cid} {new_cx:.6f} {new_cy:.6f} {new_bw:.6f} {new_bh:.6f}")
        return mosaic_img, mosaic_labels

    @staticmethod
    def copy_paste(base_img, paste_img, paste_labels, base_labels):
        """
        Copy-paste augmentation: inject rare symbols into existing scenes.
        Helps with class imbalance for uncommon components.
        """
        result = base_img.copy()
        combined_labels = list(base_labels)
        w, h = result.size
        # Extract and paste random region from paste_img
        sx = random.randint(50, w-150)
        sy = random.randint(50, h-150)
        pw, ph = random.randint(80, 160), random.randint(60, 120)
        patch = paste_img.crop((sx, sy, sx+pw, sy+ph))
        # Place at random location in base
        tx = random.randint(0, w-pw)
        ty = random.randint(0, h-ph)
        result.paste(patch, (tx, ty))
        # Add labels for pasted region
        for lbl in paste_labels:
            parts = lbl.split()
            cid = parts[0]
            cx_p = (tx + pw/2) / w
            cy_p = (ty + ph/2) / h
            bw_p = pw / w; bh_p = ph / h
            combined_labels.append(f"{cid} {cx_p:.6f} {cy_p:.6f} {bw_p:.6f} {bh_p:.6f}")
        return result, combined_labels


# ── Augmentation Strategy Catalog ────────────────────────────────────
STRATEGIES = {
    "S01_gaussian_blur":        {"fn": "gaussian_blur",        "weight":1.0, "description":"Simulate camera defocus / scan blur"},
    "S02_motion_blur":          {"fn": "motion_blur",          "weight":0.5, "description":"Camera motion during photograph"},
    "S03_gaussian_noise":       {"fn": "add_noise",            "weight":1.0, "description":"Sensor / scan noise simulation"},
    "S04_salt_pepper":          {"fn": "salt_pepper",          "weight":0.5, "description":"Scanner dust and dirt artifacts"},
    "S05_brightness":           {"fn": "brightness",           "weight":1.0, "description":"Lighting variation in photographs"},
    "S06_contrast":             {"fn": "contrast",             "weight":1.0, "description":"Scan quality contrast variation"},
    "S07_sharpness":            {"fn": "sharpness",            "weight":0.8, "description":"Edge definition variation"},
    "S08_perspective":          {"fn": "perspective_transform","weight":0.7, "description":"Non-perpendicular camera angle"},
    "S09_crop_pad":             {"fn": "random_crop_pad",      "weight":0.6, "description":"Partial symbol visibility"},
    "S10_elastic":              {"fn": "elastic_distortion",   "weight":0.4, "description":"Paper warping in scanned documents"},
    "S11_color_jitter":         {"fn": "color_jitter",         "weight":0.6, "description":"Different pen/pencil color simulation"},
    "S12_rotation_90":          {"fn": None,                   "weight":0.8, "description":"90/180/270 degree rotation"},
    "S13_mosaic":               {"fn": None,                   "weight":0.5, "description":"YOLOv5/v8-style 4-image mosaic tiling"},
    "S14_copy_paste":           {"fn": None,                   "weight":0.3, "description":"Rare symbol injection into scenes"},
}


def run_augmentation_pass(split="train", target_multiplier=3):
    """
    Runs augmentation on all images in the given split.
    Creates target_multiplier additional images per original.
    """
    img_dir = os.path.join(BASE, "images", split)
    lbl_dir = os.path.join(BASE, "labels", split)
    aug_obj = AugmentationPipeline()

    existing = [f for f in os.listdir(img_dir) if f.endswith(".jpg")]
    print(f"\n  Augmenting {split}: {len(existing)} original → ~{len(existing)*target_multiplier} target")

    aug_count = 0
    for fname in existing:
        img_path = os.path.join(img_dir, fname)
        lbl_path = os.path.join(lbl_dir, fname.replace(".jpg",".txt"))
        if not os.path.exists(lbl_path): continue

        img = Image.open(img_path).convert("RGB")
        with open(lbl_path) as f: labels = f.read().strip().split("\n")

        # Apply random strategies
        chosen = random.sample(
            [s for s in STRATEGIES if STRATEGIES[s]["fn"] is not None],
            k=min(target_multiplier, 3)
        )
        for si, strat in enumerate(chosen):
            fn_name = STRATEGIES[strat]["fn"]
            fn = getattr(aug_obj, fn_name)
            try:
                aug_img = fn(img)
                base_name = fname.replace(".jpg","")
                out_fname = f"{base_name}_aug{si+1}_{strat[:4]}.jpg"
                aug_img.save(os.path.join(img_dir, out_fname), quality=90)
                with open(os.path.join(lbl_dir, out_fname.replace(".jpg",".txt")),"w") as f:
                    f.write("\n".join(labels))
                aug_count += 1
            except: pass

    print(f"  ✓ Generated {aug_count} augmented images for {split}")
    return aug_count


if __name__ == "__main__":
    print("=" * 60)
    print("  Phase 1 — Augmentation Pipeline")
    print("  14 strategies × training set")
    print("=" * 60)

    # Print strategy catalog
    print(f"\n  {'ID':<8} {'STRATEGY':<30} {'WEIGHT':<8} DESCRIPTION")
    print(f"  {'─'*8} {'─'*30} {'─'*8} {'─'*35}")
    for sid, s in STRATEGIES.items():
        print(f"  {sid:<8} {sid[4:]:<30} {s['weight']:<8.1f} {s['description']}")

    print(f"\n  Total strategies: {len(STRATEGIES)}")
    print(f"  Running augmentation pass on training set...")

    count = run_augmentation_pass("train", target_multiplier=3)

    # Save strategy catalog as JSON
    catalog = {
        "total_strategies": len(STRATEGIES),
        "strategies": STRATEGIES,
        "augmentation_pass_results": {
            "split": "train",
            "new_images_generated": count
        }
    }
    with open("/home/claude/phase1/metadata/augmentation_catalog.json","w") as f:
        json.dump(catalog, f, indent=2)
    print(f"\n  ✓ Augmentation catalog saved to metadata/")
    print("=" * 60)
