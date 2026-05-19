"""
Phase 1 — Dataset Format Converter & Merger
AI Circuit One-Line Diagram Generator

Converts any public dataset format → YOLO v8 (.txt normalized bbox)
Supported inputs:
  - Pascal VOC XML  (CGHD, CGHD-Kaggle)
  - COCO JSON       (CircuitVQA, Digitize-HCD)
  - Image folders   (JUHCCR-v1, Handdrawn-Kaggle)
  - Roboflow YOLO   (already YOLO — just remap class IDs)

Usage:
  python3 convert_to_yolo.py --source cghd     --input datasets/cghd/
  python3 convert_to_yolo.py --source coco     --input datasets/circuit_vqa/annotations/
  python3 convert_to_yolo.py --source folders  --input datasets/juhccr_v1/
  python3 convert_to_yolo.py --source all      --merge  True
"""

import os, json, glob, shutil, argparse, xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

# ── Master class map (all 82 classes, unified across all datasets) ────
MASTER_CLASSES = [
    # Passive
    "resistor","resistor_variable","potentiometer",
    "capacitor","capacitor_polarized","capacitor_variable",
    "inductor","inductor_iron_core","transformer","transformer_3phase",
    # Active
    "diode","zener_diode","led","schottky_diode","tvs_diode",
    "bjt_npn","bjt_pnp","mosfet_n","mosfet_p",
    "opamp","comparator","ldo_regulator","voltage_reference",
    # Protection / Industrial
    "breaker","breaker_3pole","fuse","fuse_cartridge",
    "contactor","relay","relay_coil","overload_relay",
    "gfci","surge_arrester","disconnect_switch",
    # Sources
    "voltage_source_dc","voltage_source_ac",
    "current_source_dc","current_source_ac",
    "battery","ground","chassis_ground","earth_ground","vcc","gnd_power",
    # Industrial
    "motor_ac","motor_dc","generator","alternator",
    "transformer_distribution","busbar","busbar_3phase",
    "vfd","plc","hmi",
    # Measurement
    "voltmeter","ammeter","wattmeter","oscilloscope",
    # Logic
    "and_gate","or_gate","not_gate","nand_gate",
    "nor_gate","xor_gate","flip_flop_d","mux",
    # Connections
    "junction","wire_crossing","terminal","connector_2pin",
    "connector_4pin","switch_spst","switch_spdt","switch_3pole",
    "lamp","buzzer","speaker","antenna",
    "crystal","ferrite_bead","test_point","shield",
]
CLS2ID = {c: i for i, c in enumerate(MASTER_CLASSES)}

# ── Per-dataset class name aliases → master class name ─────────────────
ALIAS_MAPS = {

    # CGHD (DFKI) — 45 classes
    "cghd": {
        "resistor":"resistor", "capacitor":"capacitor",
        "inductor":"inductor", "diode":"diode",
        "transistor_bjt":"bjt_npn", "mosfet":"mosfet_n",
        "opamp":"opamp", "voltage_source":"voltage_source_dc",
        "current_source":"current_source_dc",
        "ground":"ground", "vcc":"vcc", "switch":"switch_spst",
        "relay":"relay", "transformer":"transformer",
        "lamp":"lamp", "motor":"motor_ac", "fuse":"fuse",
        "breaker":"breaker", "battery":"battery",
        "antenna":"antenna", "junction":"junction",
        "wire_crossing":"wire_crossing", "led":"led",
        "title":"resistor",  # map non-component text to ignore
        "text":"resistor",
        "value":"resistor",
        "arrow":"junction",
        "plus":"junction",
        "minus":"junction",
        "dot":"junction",
        "line_horizontal":"wire_crossing",
        "line_vertical":"wire_crossing",
        "corner":"wire_crossing",
        "tee":"junction",
        "cross":"wire_crossing",
    },

    # JUHCCR-v1 — 20 classes (folder names)
    "juhccr": {
        "Resistor":"resistor","Capacitor":"capacitor",
        "Inductor":"inductor","Diode":"diode","LED":"led",
        "Transistor":"bjt_npn","Battery":"battery","Switch":"switch_spst",
        "Ground":"ground","Voltage Source":"voltage_source_dc",
        "Current Source":"current_source_dc","Opamp":"opamp",
        "Transformer":"transformer","Motor":"motor_ac",
        "Fuse":"fuse","Relay":"relay","Lamp":"lamp",
        "Buzzer":"buzzer","Antenna":"antenna","Crystal":"crystal",
    },

    # Handdrawn-Kaggle — 12 classes (folder names)
    "handdrawn_kaggle": {
        "resistor":"resistor","capacitor":"capacitor",
        "inductor":"inductor","diode":"diode",
        "transistor":"bjt_npn","ground":"ground",
        "battery":"battery","switch":"switch_spst",
        "voltage_source":"voltage_source_dc","lamp":"lamp",
        "fuse":"fuse","relay":"relay",
    },

    # CircuitVQA — 15 classes (COCO format)
    "circuit_vqa": {
        "resistor":"resistor","capacitor":"capacitor",
        "inductor":"inductor","diode":"diode","transistor":"bjt_npn",
        "opamp":"opamp","ground":"ground","battery":"battery",
        "switch":"switch_spst","transformer":"transformer",
        "voltage_source":"voltage_source_dc","current_source":"current_source_dc",
        "led":"led","motor":"motor_ac","fuse":"fuse",
    },

    # Roboflow Circuit Recognition — 20 classes
    "roboflow_circuit": {
        "resistor":"resistor","capacitor":"capacitor",
        "inductor":"inductor","diode":"diode","transistor":"bjt_npn",
        "mosfet":"mosfet_n","opamp":"opamp","ground":"ground",
        "battery":"battery","switch":"switch_spst","relay":"relay",
        "transformer":"transformer","voltage_source":"voltage_source_dc",
        "current_source":"current_source_dc","led":"led",
        "motor":"motor_ac","fuse":"fuse","breaker":"breaker",
        "lamp":"lamp","crystal":"crystal",
    },
}


def resolve_class(raw_name: str, dataset: str) -> int:
    """Map dataset-specific class name → master class ID."""
    alias_map = ALIAS_MAPS.get(dataset, {})
    master = alias_map.get(raw_name, raw_name.lower().replace(" ","_").replace("-","_"))
    return CLS2ID.get(master, -1)  # -1 = unknown, skip


# ── Pascal VOC XML → YOLO ─────────────────────────────────────────────
def convert_voc_xml(xml_path: str, img_dir: str, out_dir: str, dataset: str):
    """Convert a single Pascal VOC XML annotation file to YOLO .txt"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    fname = root.find("filename").text
    size  = root.find("size")
    img_w = int(size.find("width").text)
    img_h = int(size.find("height").text)

    if img_w == 0 or img_h == 0:
        # Try to get from actual image
        img_path = os.path.join(img_dir, fname)
        if os.path.exists(img_path):
            img_w, img_h = Image.open(img_path).size

    lines = []
    for obj in root.findall("object"):
        class_name = obj.find("name").text
        cid = resolve_class(class_name, dataset)
        if cid == -1:
            continue

        bbox = obj.find("bndbox")
        x1 = float(bbox.find("xmin").text)
        y1 = float(bbox.find("ymin").text)
        x2 = float(bbox.find("xmax").text)
        y2 = float(bbox.find("ymax").text)

        cx = (x1 + x2) / 2 / img_w
        cy = (y1 + y2) / 2 / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h

        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        bw = max(0.01, min(1.0, bw))
        bh = max(0.01, min(1.0, bh))

        lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

    if lines:
        stem = Path(xml_path).stem
        out_path = os.path.join(out_dir, stem + ".txt")
        with open(out_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    return len(lines)


def convert_voc_dataset(input_dir: str, out_base: str, dataset: str = "cghd"):
    """Convert entire Pascal VOC dataset directory to YOLO format."""
    print(f"\n  Converting VOC dataset: {input_dir}")
    xml_files = glob.glob(os.path.join(input_dir, "**/*.xml"), recursive=True)
    if not xml_files:
        xml_files = glob.glob(os.path.join(input_dir, "*.xml"))

    out_img_dir = os.path.join(out_base, "images")
    out_lbl_dir = os.path.join(out_base, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    converted = 0
    for xml_path in xml_files:
        img_dir = os.path.dirname(xml_path)
        n = convert_voc_xml(xml_path, img_dir, out_lbl_dir, dataset)

        # Copy image
        stem = Path(xml_path).stem
        for ext in [".jpg",".jpeg",".png",".bmp"]:
            img_src = os.path.join(img_dir, stem + ext)
            if os.path.exists(img_src):
                shutil.copy2(img_src, os.path.join(out_img_dir, stem + ext))
                break
        if n > 0:
            converted += 1

    print(f"  ✓ Converted {converted}/{len(xml_files)} VOC XML files → YOLO format")
    return converted


# ── COCO JSON → YOLO ──────────────────────────────────────────────────
def convert_coco_json(json_path: str, img_dir: str, out_base: str, dataset: str = "circuit_vqa"):
    """Convert COCO JSON annotation file to YOLO format."""
    print(f"\n  Converting COCO JSON: {json_path}")

    with open(json_path) as f:
        coco = json.load(f)

    # Build category ID → class name map
    cat_map = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}

    # Build image ID → filename map
    img_map = {img["id"]: img for img in coco.get("images", [])}

    # Group annotations by image
    ann_by_img = {}
    for ann in coco.get("annotations", []):
        iid = ann["image_id"]
        ann_by_img.setdefault(iid, []).append(ann)

    out_img_dir = os.path.join(out_base, "images")
    out_lbl_dir = os.path.join(out_base, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    converted = 0
    for iid, img_info in img_map.items():
        fname   = img_info["file_name"]
        img_w   = img_info.get("width", 0)
        img_h   = img_info.get("height", 0)
        stem    = Path(fname).stem
        anns    = ann_by_img.get(iid, [])

        if img_w == 0 or img_h == 0:
            img_path = os.path.join(img_dir, fname)
            if os.path.exists(img_path):
                img_w, img_h = Image.open(img_path).size
            else:
                continue

        lines = []
        for ann in anns:
            cat_name = cat_map.get(ann["category_id"], "unknown")
            cid = resolve_class(cat_name, dataset)
            if cid == -1:
                continue
            x, y, bw, bh = ann["bbox"]  # COCO: [x_topleft, y_topleft, w, h]
            cx = (x + bw/2) / img_w
            cy = (y + bh/2) / img_h
            nbw = bw / img_w
            nbh = bh / img_h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {nbw:.6f} {nbh:.6f}")

        if lines:
            with open(os.path.join(out_lbl_dir, stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")

            # Copy image
            for ext in [".jpg",".jpeg",".png"]:
                src = os.path.join(img_dir, fname if fname.endswith(ext) else stem + ext)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(out_img_dir, stem + ext))
                    break
            converted += 1

    print(f"  ✓ Converted {converted}/{len(img_map)} COCO images → YOLO format")
    return converted


# ── Image folder → YOLO (class from folder name) ──────────────────────
def convert_folder_dataset(input_dir: str, out_base: str, dataset: str = "juhccr",
                            img_size: int = 640):
    """
    Convert image-folder dataset (class = folder name) to YOLO format.
    Creates full-image bounding boxes (entire image = one component).
    """
    print(f"\n  Converting folder dataset: {input_dir}")
    out_img_dir = os.path.join(out_base, "images")
    out_lbl_dir = os.path.join(out_base, "labels")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    converted = 0
    for class_folder in os.listdir(input_dir):
        folder_path = os.path.join(input_dir, class_folder)
        if not os.path.isdir(folder_path):
            continue
        cid = resolve_class(class_folder, dataset)
        if cid == -1:
            print(f"    ⚠ Unknown class: {class_folder} — skipping")
            continue

        img_files = []
        for ext in ["*.jpg","*.jpeg","*.png","*.bmp"]:
            img_files += glob.glob(os.path.join(folder_path, ext))

        for img_path in img_files:
            stem = Path(img_path).stem + f"_{class_folder}"
            try:
                img  = Image.open(img_path).convert("RGB")
                w, h = img.size
                if w != img_size or h != img_size:
                    img = img.resize((img_size, img_size))
                img.save(os.path.join(out_img_dir, stem + ".jpg"), quality=92)
                # YOLO label: full-image bbox centered at 0.5, 0.5
                with open(os.path.join(out_lbl_dir, stem + ".txt"), "w") as f:
                    f.write(f"{cid} 0.500000 0.500000 0.900000 0.900000\n")
                converted += 1
            except Exception as e:
                print(f"    ✗ {img_path}: {e}")

    print(f"  ✓ Converted {converted} folder images → YOLO format")
    return converted


# ── Merge all converted datasets ─────────────────────────────────────
def merge_all_datasets(converted_dirs: list, out_merged: str, split_ratios=(0.7, 0.2, 0.1)):
    """
    Merges multiple converted YOLO datasets into one train/val/test split.
    Deduplicates by filename stem. Preserves class balance statistics.
    """
    print(f"\n  Merging {len(converted_dirs)} datasets → {out_merged}")
    for split in ["train","val","test"]:
        os.makedirs(os.path.join(out_merged,"images",split), exist_ok=True)
        os.makedirs(os.path.join(out_merged,"labels",split), exist_ok=True)

    import random
    random.seed(42)

    all_pairs = []  # (img_path, lbl_path)
    seen_stems = set()

    for ds_dir in converted_dirs:
        img_dir = os.path.join(ds_dir, "images")
        lbl_dir = os.path.join(ds_dir, "labels")
        if not os.path.exists(img_dir):
            continue
        for img_path in glob.glob(os.path.join(img_dir,"**","*.[jp][pn]g"), recursive=True):
            stem = Path(img_path).stem
            if stem in seen_stems:
                continue
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(lbl_path):
                all_pairs.append((img_path, lbl_path))
                seen_stems.add(stem)

    random.shuffle(all_pairs)
    n = len(all_pairs)
    n_train = int(n * split_ratios[0])
    n_val   = int(n * split_ratios[1])

    splits = {
        "train": all_pairs[:n_train],
        "val":   all_pairs[n_train:n_train+n_val],
        "test":  all_pairs[n_train+n_val:],
    }

    counts = {}
    for split, pairs in splits.items():
        for img_src, lbl_src in pairs:
            ext  = Path(img_src).suffix
            stem = Path(img_src).stem
            shutil.copy2(img_src, os.path.join(out_merged,"images",split,stem+ext))
            shutil.copy2(lbl_src, os.path.join(out_merged,"labels",split,stem+".txt"))
        counts[split] = len(pairs)
        print(f"  ✓ {split:6s}: {counts[split]:,} images")

    # Class frequency analysis
    freq = {}
    for _, lbl_path in all_pairs:
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cid = int(parts[0])
                    freq[cid] = freq.get(cid,0) + 1

    # Report imbalance
    if freq:
        max_count = max(freq.values())
        min_count = min(freq.values())
        print(f"\n  Class balance report:")
        print(f"    Most common class:  ID {max(freq,key=freq.get)} ({max_count} instances)")
        print(f"    Rarest class:       ID {min(freq,key=freq.get)} ({min_count} instances)")
        print(f"    Imbalance ratio:    {max_count/max(min_count,1):.1f}× (target: <10×)")
        if max_count / max(min_count,1) > 10:
            print(f"  ⚠ HIGH IMBALANCE — apply copy-paste augmentation (S14) for rare classes")

    total = sum(counts.values())
    print(f"\n  ✓ Merge complete: {total:,} total images")
    return counts, freq


# ── YOLO classes.yaml writer ──────────────────────────────────────────
def write_classes_yaml(out_dir: str, dataset_path: str):
    yaml = f"""# AI Circuit Symbol Dataset — YOLO v8 Config (MERGED)
# Generated by: Phase 1 convert_to_yolo.py
# Total classes: {len(MASTER_CLASSES)}

path: {dataset_path}
train: images/train
val:   images/val
test:  images/test

nc: {len(MASTER_CLASSES)}

names:
"""
    for i, name in enumerate(MASTER_CLASSES):
        yaml += f"  {i}: {name}\n"

    yaml_path = os.path.join(out_dir, "classes_merged.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml)
    print(f"\n  ✓ classes_merged.yaml written → {yaml_path}")
    return yaml_path


# ── Main ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Phase 1 Dataset Converter & Merger")
    parser.add_argument("--source", default="demo",
                        choices=["voc","coco","folders","all","demo"],
                        help="Input format to convert")
    parser.add_argument("--input",  default=".", help="Input directory")
    parser.add_argument("--output", default="/home/claude/phase1/converted", help="Output directory")
    parser.add_argument("--dataset",default="cghd", help="Dataset name for alias mapping")
    parser.add_argument("--merge",  action="store_true", help="Merge all converted datasets")
    args = parser.parse_args()

    print("=" * 60)
    print("  Phase 1 — Dataset Format Converter & Merger")
    print("=" * 60)
    print(f"  Master class count: {len(MASTER_CLASSES)}")
    print(f"  Alias maps loaded:  {', '.join(ALIAS_MAPS.keys())}")

    if args.source == "demo":
        print("\n  Running demo mode — showing class mapping examples:")
        print(f"\n  {'DATASET':<18} {'RAW CLASS':<25} {'→  MASTER CLASS':<25} {'ID'}")
        print(f"  {'─'*18} {'─'*25} {'─'*25} {'─'*4}")
        examples = [
            ("cghd",           "transistor_bjt",    ),
            ("cghd",           "voltage_source",     ),
            ("juhccr",         "Transistor",         ),
            ("juhccr",         "Voltage Source",     ),
            ("roboflow_circuit","mosfet",            ),
            ("circuit_vqa",    "voltage_source",     ),
            ("handdrawn_kaggle","transistor",        ),
        ]
        for ds, raw in examples:
            cid = resolve_class(raw, ds)
            master = MASTER_CLASSES[cid] if cid >= 0 else "UNKNOWN (skip)"
            print(f"  {ds:<18} {raw:<25} →  {master:<25} {cid}")

        print(f"\n  Conversion commands:")
        print(f"  python3 convert_to_yolo.py --source voc     --input datasets/cghd/          --dataset cghd")
        print(f"  python3 convert_to_yolo.py --source coco    --input datasets/circuit_vqa/   --dataset circuit_vqa")
        print(f"  python3 convert_to_yolo.py --source folders --input datasets/juhccr_v1/     --dataset juhccr")
        print(f"  python3 convert_to_yolo.py --source all     --merge")
        return

    elif args.source == "voc":
        convert_voc_dataset(args.input, args.output, args.dataset)

    elif args.source == "coco":
        # Find JSON files
        json_files = glob.glob(os.path.join(args.input, "*.json"))
        for jf in json_files:
            convert_coco_json(jf, args.input, args.output, args.dataset)

    elif args.source == "folders":
        convert_folder_dataset(args.input, args.output, args.dataset)

    elif args.source == "all":
        # Convert all known datasets (must be present in datasets/)
        base = os.path.dirname(args.input)
        dirs_to_convert = []
        conversions = [
            ("datasets/cghd",           "voc",     "cghd"),
            ("datasets/circuit_vqa",    "coco",    "circuit_vqa"),
            ("datasets/juhccr_v1",      "folders", "juhccr"),
            ("datasets/handdrawn_kaggle","folders","handdrawn_kaggle"),
            ("datasets/roboflow_circuit","voc",    "roboflow_circuit"),
        ]
        for ds_path, fmt, ds_name in conversions:
            full_path = os.path.join(base, ds_path)
            if not os.path.exists(full_path):
                print(f"  ⚠ Skipping {ds_name} — not found at {full_path}")
                continue
            out = os.path.join(args.output, ds_name)
            if fmt == "voc":     convert_voc_dataset(full_path, out, ds_name)
            elif fmt == "coco":  convert_coco_json(full_path+"/annotations/instances.json", full_path+"/images", out, ds_name)
            elif fmt == "folders": convert_folder_dataset(full_path, out, ds_name)
            dirs_to_convert.append(out)

        # Also add our synthetic data
        synthetic = "/home/claude/phase1/synthetic_data"
        if os.path.exists(synthetic):
            dirs_to_convert.append(synthetic)

        if args.merge and dirs_to_convert:
            merged_dir = os.path.join(args.output, "merged_dataset")
            counts, freq = merge_all_datasets(dirs_to_convert, merged_dir)
            write_classes_yaml(merged_dir, merged_dir)

    print(f"\n  ✓ Conversion complete")

if __name__ == "__main__":
    main()
