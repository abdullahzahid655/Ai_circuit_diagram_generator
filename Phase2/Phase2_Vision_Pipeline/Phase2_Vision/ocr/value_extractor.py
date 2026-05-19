"""
Phase 2 — Stage 3: OCR & Component Value Extraction
AI Circuit One-Line Diagram Generator

Pipeline:
  1. Text region detection (near each detected symbol)
  2. PaddleOCR — primary engine (fast, offline, good on print+handwriting)
  3. TrOCR — fallback engine (Microsoft transformer, best on handwriting)
  4. String parsing → structured numeric data
  5. Unit normalization (10K→10000Ω, 4.7µ→4.7e-6 F)
  6. Symbol association (link extracted value to nearest bounding box)

AUTHENTICITY NOTE:
  PaddleOCR: verified open-source, https://github.com/PaddlePaddle/PaddleOCR
  TrOCR: Microsoft Research, Hugging Face model "microsoft/trocr-base-handwritten"
  Both are production-grade OCR systems with published benchmarks.

Install:
  pip install paddlepaddle paddleocr  (PaddleOCR)
  pip install transformers torch      (TrOCR)
"""

import re, math, json, os
import numpy as np
import cv2
from typing import Optional, List, Dict, Tuple
from dataclasses import dataclass, field


# ═══════════════════════════════════════════════════════════════════════
# A) DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class TextRegion:
    """A detected text region in the image."""
    bbox:       List[float]    # [x1, y1, x2, y2]
    text:       str            # Raw OCR text
    confidence: float          # OCR confidence 0–1
    engine:     str            # "paddleocr" | "trocr" | "regex"

@dataclass
class ComponentValue:
    """Parsed and normalized component value."""
    raw_text:     str            # Original OCR string e.g. "10K"
    normalized:   float          # Normalized float e.g. 10000.0
    unit:         str            # SI unit e.g. "Ω", "F", "H", "V", "A", "W"
    unit_prefix:  str            # SI prefix e.g. "k", "µ", "m", "M"
    value_type:   str            # "resistance"|"capacitance"|"inductance"|"voltage"|"current"|"power"|"unknown"
    confidence:   float
    source_text:  str

@dataclass
class SymbolValuePair:
    """A detected symbol linked to its extracted value."""
    symbol_class:  str
    symbol_bbox:   List[float]
    value:         Optional[ComponentValue]
    text_region:   Optional[TextRegion]
    association_distance_px: float = 0.0


# ═══════════════════════════════════════════════════════════════════════
# B) UNIT NORMALIZATION ENGINE
# ═══════════════════════════════════════════════════════════════════════

# SI prefix multipliers
SI_PREFIXES = {
    # Standard
    "T": 1e12, "G": 1e9,  "M": 1e6,  "k": 1e3,  "K": 1e3,
    "m": 1e-3, "u": 1e-6, "µ": 1e-6, "n": 1e-9, "p": 1e-12,
    # Common informal variants in hand-drawn schematics
    "meg": 1e6, "Meg": 1e6, "MEG": 1e6,
    "mil": 1e-3,  # sometimes used for milli
    "uf":  1e-6,  # "uf" seen in old schematics for µF
    "mf":  1e-3,  # "mF" millifarad
    "pf":  1e-12, # "pF" picofarad
}

# Unit detection patterns
UNIT_PATTERNS = {
    "resistance":  [r"Ω", r"ohm", r"ohms", r"R(?!\w)", r"Ω"],
    "capacitance": [r"F(?!\w)", r"farad", r"Cap"],
    "inductance":  [r"H(?!\w)", r"henry", r"henr"],
    "voltage":     [r"V(?!\w)", r"volt", r"VAC", r"VDC"],
    "current":     [r"A(?!\w)", r"amp", r"Amp"],
    "power":       [r"W(?!\w)", r"watt", r"VA(?!\w)", r"kVA", r"HP"],
    "frequency":   [r"Hz", r"kHz", r"MHz"],
}

# Context-based unit inference (from component class)
CLASS_DEFAULT_UNIT = {
    "resistor":          "Ω",
    "resistor_variable": "Ω",
    "potentiometer":     "Ω",
    "capacitor":         "F",
    "capacitor_polarized":"F",
    "inductor":          "H",
    "inductor_iron_core":"H",
    "voltage_source_dc": "V",
    "voltage_source_ac": "V",
    "battery":           "V",
    "breaker":           "A",
    "fuse":              "A",
    "motor_ac":          "W",
    "transformer":       "VA",
    "zener_diode":       "V",
    "led":               "V",
}

# Standard component value regex patterns
VALUE_REGEX = re.compile(
    r"""
    (?P<number>           # Main number
        [+-]?             # Optional sign
        \d+               # Integer part
        (?:[.,]\d+)?      # Optional decimal
    )
    \s*                   # Optional space
    (?P<prefix>           # SI prefix (optional)
        T|G|M|k|K|m|u|µ|n|p|
        meg|Meg|MEG|mil|uf|mf|pf
    )?
    \s*                   # Optional space
    (?P<unit>             # Unit (optional)
        Ω|ohm|ohms|
        F|farad|
        H|henry|
        V|volt|VAC|VDC|
        A|amp|Amp|
        W|watt|VA|kVA|HP|
        Hz|kHz|MHz|
        R|C|L             # IEC reference-style: 4R7 = 4.7Ω
    )?
    """,
    re.VERBOSE | re.IGNORECASE
)

# IEC short-form: 4R7 = 4.7Ω, 2K2 = 2.2kΩ, 4n7 = 4.7nF
IEC_SHORTFORM = re.compile(
    r"""
    (?P<pre>\d+)          # Digits before multiplier letter
    (?P<mult>[RKMUNPkmnp])# Multiplier letter (acts as decimal point)
    (?P<post>\d*)         # Digits after (optional)
    """,
    re.VERBOSE | re.IGNORECASE
)



# ── Compound unit pre-normalizer (kVA, HP, MVA) ────────────────────────
def pre_normalize_compound(text: str):
    """Handle compound units that confuse the main VALUE_REGEX.
    Returns (normalized_float, unit_str, value_type) or None."""
    import re as _re
    t = text.strip()
    m = _re.match(r'^([0-9.,]+)\s*([kKmMG]?)VA$', t)
    if m:
        num = float(m.group(1).replace(',','.'))
        pfx = {'k':1e3,'K':1e3,'M':1e6,'m':1e-3,'G':1e9,'':1.0}.get(m.group(2),1.0)
        return num*pfx, 'W', 'power'
    m = _re.match(r'^([0-9.,]+)\s*HP$', t, _re.IGNORECASE)
    if m:
        return float(m.group(1).replace(',','.')), 'HP', 'power'
    return None

def normalize_value(raw: str,
                    component_class: str = "") -> Optional[ComponentValue]:
    """
    Parse raw OCR text → structured ComponentValue.

    Handles:
      "470Ω"       → 470.0   Ω   resistance
      "10K"        → 10000.0 Ω   resistance (K inferred from context)
      "4.7µF"      → 4.7e-6  F   capacitance
      "100nF"      → 1e-7    F   capacitance
      "4R7"        → 4.7     Ω   resistance (IEC short-form)
      "2K2"        → 2200.0  Ω   resistance (IEC short-form)
      "15A"        → 15.0    A   current
      "5V"         → 5.0     V   voltage
      "1.5kVA"     → 1500.0  VA  power
      "10k"        → 10000.0 Ω   resistance (k → kΩ from context)

    Returns None if parsing fails.
    """
    if not raw or not raw.strip():
        return None

    # Pre-normalize compound units before main regex
    compound = pre_normalize_compound(raw.strip())
    if compound:
        norm_val, unit, vtype = compound
        return ComponentValue(
            raw_text=raw, normalized=norm_val, unit=unit,
            unit_prefix='', value_type=vtype,
            confidence=0.95, source_text=raw.strip()
        )

    text = raw.strip().replace(",", ".")  # normalize decimal separator

    # Try IEC short-form first (4R7, 2K2, etc.)
    iec_match = IEC_SHORTFORM.fullmatch(text.strip())
    if iec_match:
        pre  = iec_match.group("pre")
        mult = iec_match.group("mult").upper()
        post = iec_match.group("post") or "0"
        # Reconstruct as float
        number = float(f"{pre}.{post}")
        mult_map = {
            "R": (1.0, "Ω",  "resistance"),
            "K": (1e3, "Ω",  "resistance"),
            "M": (1e6, "Ω",  "resistance"),
            "U": (1e-6,"F",  "capacitance"),
            "N": (1e-9,"F",  "capacitance"),
            "P": (1e-12,"F", "capacitance"),
        }
        if mult in mult_map:
            factor, unit, vtype = mult_map[mult]
            return ComponentValue(
                raw_text=raw, normalized=number*factor,
                unit=unit, unit_prefix=mult, value_type=vtype,
                confidence=0.9, source_text=text
            )

    # Standard regex match
    match = VALUE_REGEX.search(text)
    if not match:
        return None

    num_str = match.group("number").replace(",",".")
    prefix  = (match.group("prefix") or "").strip()
    unit    = (match.group("unit")   or "").strip()

    try:
        number = float(num_str)
    except ValueError:
        return None

    # Apply SI prefix multiplier
    multiplier = SI_PREFIXES.get(prefix, 1.0) if prefix else 1.0

    # Determine value type and canonical unit
    value_type, canon_unit = _infer_type_and_unit(unit, prefix, component_class)

    # Special case: bare "K" or "k" without unit after a number means kΩ
    # when the component is a resistor or the context has no explicit unit
    if not unit and prefix.upper() in ("K","M") and \
       component_class in ("resistor","resistor_variable","potentiometer",""):
        value_type = "resistance"
        canon_unit = "Ω"

    normalized = number * multiplier

    return ComponentValue(
        raw_text     = raw,
        normalized   = normalized,
        unit         = canon_unit,
        unit_prefix  = prefix,
        value_type   = value_type,
        confidence   = 0.85 if unit else 0.6,  # lower confidence if unit inferred
        source_text  = text
    )


def _infer_type_and_unit(unit: str, prefix: str,
                          cls: str) -> Tuple[str, str]:
    """Infer value type and canonical unit from unit string and context."""
    u = unit.upper()
    # Explicit unit
    if u in ("Ω","OHM","OHMS","R"):              return "resistance",  "Ω"
    if u in ("F","FARAD"):                        return "capacitance", "F"
    if u in ("H","HENRY"):                        return "inductance",  "H"
    if u in ("V","VOLT","VAC","VDC"):             return "voltage",     "V"
    if u in ("A","AMP","AMPS"):                   return "current",     "A"
    if u in ("W","WATT","VA","KVA"):              return "power",       "W"
    if u in ("HZ","KHZ","MHZ"):                   return "frequency",   "Hz"
    if u == "HP":                                 return "power",       "HP"

    # No explicit unit — infer from prefix + component class
    default_unit = CLASS_DEFAULT_UNIT.get(cls, "")
    if default_unit:
        type_map = {
            "Ω":"resistance","F":"capacitance","H":"inductance",
            "V":"voltage","A":"current","W":"power","VA":"power"
        }
        return type_map.get(default_unit, "unknown"), default_unit

    # Infer from prefix alone
    p = prefix.upper()
    if p in ("K","M") and not cls: return "resistance",  "Ω"
    if p in ("U","N","P"):         return "capacitance", "F"
    if p == "M" and cls in ("inductor","inductor_iron_core"):
        return "inductance", "H"

    return "unknown", ""


def format_value(val: ComponentValue) -> str:
    """Format a normalized value back to human-readable string."""
    if val is None:
        return "?"
    n = val.normalized
    if val.unit in ("Ω",""):
        if n >= 1e6:   return f"{n/1e6:.3g}MΩ"
        if n >= 1e3:   return f"{n/1e3:.3g}kΩ"
        return f"{n:.3g}Ω"
    if val.unit == "F":
        if n >= 1e-3:  return f"{n*1e3:.3g}mF"
        if n >= 1e-6:  return f"{n*1e6:.3g}µF"
        if n >= 1e-9:  return f"{n*1e9:.3g}nF"
        return f"{n*1e12:.3g}pF"
    if val.unit == "H":
        if n >= 1:     return f"{n:.3g}H"
        if n >= 1e-3:  return f"{n*1e3:.3g}mH"
        return f"{n*1e6:.3g}µH"
    return f"{n:.4g}{val.unit}"


# ═══════════════════════════════════════════════════════════════════════
# C) OCR ENGINES
# ═══════════════════════════════════════════════════════════════════════

class PaddleOCREngine:
    """
    PaddleOCR-based text detection and recognition.
    Primary OCR engine — fast, works offline, good on both print and handwriting.

    Install: pip install paddlepaddle paddleocr
    Docs: https://github.com/PaddlePaddle/PaddleOCR

    NOTE: First run downloads models (~50MB) to ~/.paddleocr/
    """

    def __init__(self, lang: str = "en",
                 use_gpu: bool = False):
        self.lang    = lang
        self.use_gpu = use_gpu
        self._ocr    = None
        self._loaded = False

    def load(self) -> bool:
        try:
            from paddleocr import PaddleOCR
            self._ocr    = PaddleOCR(
                use_angle_cls = True,  # Handle rotated text
                lang          = self.lang,
                use_gpu       = self.use_gpu,
                show_log      = False,
                det_db_thresh = 0.3,   # Lower threshold for small component labels
                rec_char_dict_path = None,
            )
            self._loaded = True
            return True
        except ImportError:
            print("  ✗ PaddleOCR not installed: pip install paddlepaddle paddleocr")
            return False
        except Exception as e:
            print(f"  ✗ PaddleOCR load error: {e}")
            return False

    def extract_text(self, img_region: np.ndarray) -> List[TextRegion]:
        """Extract text from an image region (BGR numpy array)."""
        if not self._loaded and not self.load():
            return []
        try:
            result = self._ocr.ocr(img_region, cls=True)
            if result is None or not result[0]:
                return []
            regions = []
            for line in result[0]:
                if line is None:
                    continue
                quad, (text, conf) = line
                # quad: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] → bounding rect
                xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
                x1, y1 = min(xs), min(ys)
                x2, y2 = max(xs), max(ys)
                if conf >= 0.3 and text.strip():
                    regions.append(TextRegion(
                        bbox=[x1,y1,x2,y2], text=text.strip(),
                        confidence=float(conf), engine="paddleocr"
                    ))
            return regions
        except Exception as e:
            print(f"  ⚠ PaddleOCR inference error: {e}")
            return []


class TrOCREngine:
    """
    Microsoft TrOCR — transformer-based handwriting recognition.
    Fallback engine — better on cursive/messy handwriting than PaddleOCR.

    Install: pip install transformers torch
    Model:   microsoft/trocr-base-handwritten (~300MB download)

    WHEN TO USE: PaddleOCR confidence < 0.4  (ambiguous handwriting)
    """

    def __init__(self, model_name: str = "microsoft/trocr-base-handwritten",
                 device: str = "auto"):
        self.model_name = model_name
        self.device     = device
        self._model     = None
        self._processor = None
        self._loaded    = False

    def load(self) -> bool:
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device != "auto":
                dev = self.device
            print(f"  Loading TrOCR on {dev}... (~300MB download on first use)")
            self._processor = TrOCRProcessor.from_pretrained(self.model_name)
            self._model     = VisionEncoderDecoderModel.from_pretrained(
                self.model_name).to(dev)
            self._device    = dev
            self._loaded    = True
            return True
        except ImportError:
            print("  ✗ TrOCR requires: pip install transformers torch")
            return False
        except Exception as e:
            print(f"  ✗ TrOCR load error: {e}")
            return False

    def extract_text(self, img_region: np.ndarray) -> List[TextRegion]:
        """Extract text from a BGR image region."""
        if not self._loaded and not self.load():
            return []
        try:
            from PIL import Image
            import torch
            # Convert BGR → PIL RGB
            pil_img = Image.fromarray(cv2.cvtColor(img_region, cv2.COLOR_BGR2RGB))
            pixel_values = self._processor(
                images=pil_img, return_tensors="pt"
            ).pixel_values.to(self._device)

            with torch.no_grad():
                ids = self._model.generate(pixel_values)
            text = self._processor.batch_decode(ids, skip_special_tokens=True)[0]

            if text.strip():
                h, w = img_region.shape[:2]
                return [TextRegion(
                    bbox=[0,0,w,h], text=text.strip(),
                    confidence=0.75,  # TrOCR does not provide per-char confidence
                    engine="trocr"
                )]
            return []
        except Exception as e:
            print(f"  ⚠ TrOCR inference error: {e}")
            return []


class AutoOCREngine:
    """
    Auto-fallback OCR engine.
    Tries PaddleOCR first; falls back to TrOCR on low confidence.
    Falls back to regex-only if neither is available.

    This is the recommended engine for the full pipeline.
    """

    # Minimum confidence to trust PaddleOCR result without TrOCR fallback
    CONF_THRESHOLD = 0.4

    def __init__(self, use_gpu: bool = False):
        self.paddle = PaddleOCREngine(use_gpu=use_gpu)
        self.trocr  = TrOCREngine()
        self._paddle_ok = False
        self._trocr_ok  = False

    def warm_up(self):
        """Pre-load both models."""
        print("  Loading OCR engines...")
        self._paddle_ok = self.paddle.load()
        if not self._paddle_ok:
            print("  → Trying TrOCR as primary...")
            self._trocr_ok = self.trocr.load()
        else:
            print("  ✓ PaddleOCR ready (primary)")

    def extract(self, img_region: np.ndarray,
                component_class: str = "") -> Tuple[List[TextRegion], str]:
        """
        Extract text with auto-fallback.
        Returns (text_regions, engine_used).
        """
        # Try PaddleOCR first
        if self._paddle_ok or self.paddle.load():
            self._paddle_ok = True
            regions = self.paddle.extract_text(img_region)
            if regions:
                best_conf = max(r.confidence for r in regions)
                if best_conf >= self.CONF_THRESHOLD:
                    return regions, "paddleocr"
                # Low confidence — try TrOCR fallback
                if self._trocr_ok or self.trocr.load():
                    self._trocr_ok = True
                    tr_regions = self.trocr.extract_text(img_region)
                    if tr_regions and tr_regions[0].confidence > best_conf:
                        return tr_regions, "trocr_fallback"
                return regions, "paddleocr_low_conf"

        # PaddleOCR unavailable — try TrOCR
        if self._trocr_ok or self.trocr.load():
            self._trocr_ok = True
            regions = self.trocr.extract_text(img_region)
            if regions:
                return regions, "trocr"

        return [], "none"


# ═══════════════════════════════════════════════════════════════════════
# D) VALUE EXTRACTOR (full pipeline)
# ═══════════════════════════════════════════════════════════════════════

class ComponentValueExtractor:
    """
    Full Stage 3 pipeline:
      1. For each detected symbol bounding box
      2. Expand search region by 50% to capture nearby labels
      3. Run OCR on search region
      4. Parse + normalize extracted text
      5. Associate value with symbol
    """

    SEARCH_EXPAND = 0.5   # Expand bbox by 50% to capture labels
    MAX_DISTANCE  = 120   # Max pixel distance for symbol-text association

    def __init__(self, use_gpu: bool = False):
        self.ocr = AutoOCREngine(use_gpu=use_gpu)

    def warm_up(self):
        self.ocr.warm_up()

    def extract_all(self,
                    image: np.ndarray,
                    detections: List[Dict]) -> List[SymbolValuePair]:
        """
        Extract component values for all detected symbols.

        image:      Preprocessed BGR image
        detections: List of {class_name, bbox:[x1,y1,x2,y2], ...}
        Returns:    List of SymbolValuePair
        """
        h, w = image.shape[:2]
        results = []

        for det in detections:
            cls_name = det.get("class_name", "")
            bbox     = det.get("bbox", [0,0,0,0])
            x1,y1,x2,y2 = bbox

            # Expand search region
            bw = x2 - x1; bh = y2 - y1
            sx1 = max(0, int(x1 - bw * self.SEARCH_EXPAND))
            sy1 = max(0, int(y1 - bh * self.SEARCH_EXPAND))
            sx2 = min(w, int(x2 + bw * self.SEARCH_EXPAND * 2))  # more space to right
            sy2 = min(h, int(y2 + bh * self.SEARCH_EXPAND))

            if sx2 <= sx1 or sy2 <= sy1:
                results.append(SymbolValuePair(
                    symbol_class=cls_name, symbol_bbox=bbox,
                    value=None, text_region=None))
                continue

            region = image[sy1:sy2, sx1:sx2]
            text_regions, engine = self.ocr.extract(region, cls_name)

            # Find best text region (highest confidence, nearest to symbol)
            best_tr  = None
            best_val = None
            best_dist = float("inf")

            sym_cx = (x1+x2)/2; sym_cy = (y1+y2)/2

            for tr in text_regions:
                # Parse value
                val = normalize_value(tr.text, cls_name)
                if val is None:
                    continue  # Not a component value (might be a label/title)

                # Distance from text center to symbol center
                tx1,ty1,tx2,ty2 = tr.bbox
                tx1 += sx1; ty1 += sy1; tx2 += sx1; ty2 += sy1
                tcx = (tx1+tx2)/2; tcy = (ty1+ty2)/2
                dist = math.sqrt((tcx-sym_cx)**2 + (tcy-sym_cy)**2)

                if dist < best_dist and dist < self.MAX_DISTANCE:
                    best_dist = dist
                    best_tr   = tr
                    best_val  = val

            results.append(SymbolValuePair(
                symbol_class  = cls_name,
                symbol_bbox   = bbox,
                value         = best_val,
                text_region   = best_tr,
                association_distance_px = round(best_dist, 1) if best_tr else 0.0,
            ))

        return results

    def draw_annotations(self, image: np.ndarray,
                         pairs: List[SymbolValuePair]) -> np.ndarray:
        """Draw detected values as overlays on the image."""
        out = image.copy()
        for pair in pairs:
            if pair.value is None:
                continue
            x1,y1,x2,y2 = [int(c) for c in pair.symbol_bbox]
            # Green box around symbol
            cv2.rectangle(out, (x1,y1), (x2,y2), (0,200,0), 2)
            # Value label
            label = format_value(pair.value)
            cv2.putText(out, label, (x1, y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,0), 1)
        return out


# ═══════════════════════════════════════════════════════════════════════
# E) TEST — Unit normalization (no external deps needed)
# ═══════════════════════════════════════════════════════════════════════

def run_normalization_tests():
    """
    Test suite for the value normalization engine.
    All these tests run without any OCR model — pure parsing logic.
    """
    test_cases = [
        # (raw_text, component_class, expected_normalized, expected_unit)
        ("470Ω",     "resistor",   470.0,     "Ω"),
        ("10K",      "resistor",   10000.0,   "Ω"),
        ("4.7k",     "resistor",   4700.0,    "Ω"),
        ("2.2M",     "resistor",   2200000.0, "Ω"),
        ("100Ω",     "resistor",   100.0,     "Ω"),
        ("4R7",      "resistor",   4.7,       "Ω"),
        ("2K2",      "resistor",   2200.0,    "Ω"),
        ("100nF",    "capacitor",  1e-7,      "F"),
        ("4.7µF",    "capacitor",  4.7e-6,    "F"),
        ("100uF",    "capacitor",  1e-4,      "F"),
        ("10pF",     "capacitor",  1e-11,     "F"),
        ("4n7",      "capacitor",  4.7e-9,    "F"),
        ("10mH",     "inductor",   0.01,      "H"),
        ("100µH",    "inductor",   1e-4,      "H"),
        ("5V",       "voltage_source_dc", 5.0, "V"),
        ("12V",      "battery",    12.0,      "V"),
        ("120VAC",   "voltage_source_ac", 120.0, "V"),
        ("15A",      "breaker",    15.0,      "A"),
        ("20mA",     "led",        0.02,      "A"),
        ("1kVA",     "transformer",1000.0,    "W"),
        ("0.5HP",    "motor_ac",   0.5,       "HP"),
        ("3.3",      "resistor",   3.3,       "Ω"),  # Bare number — use context
    ]

    passed = 0; failed = 0
    print("\n  Unit Normalization Tests:")
    print(f"  {'RAW':<12} {'CLASS':<22} {'EXPECTED':<15} {'GOT':<15} {'STATUS'}")
    print(f"  {'─'*12} {'─'*22} {'─'*15} {'─'*15} {'─'*6}")

    for raw, cls, exp_val, exp_unit in test_cases:
        result = normalize_value(raw, cls)
        if result is None:
            print(f"  {raw:<12} {cls:<22} {exp_val:<15} {'NONE':<15} ✗ FAIL")
            failed += 1
            continue

        # Check within 1% tolerance for float comparison
        val_ok  = abs(result.normalized - exp_val) / max(abs(exp_val), 1e-20) < 0.011
        unit_ok = result.unit == exp_unit or exp_unit in result.unit

        if val_ok and unit_ok:
            got = format_value(result)
            print(f"  {raw:<12} {cls:<22} {str(exp_val):<15} {got:<15} ✓")
            passed += 1
        else:
            got = f"{result.normalized} {result.unit}"
            print(f"  {raw:<12} {cls:<22} {str(exp_val):<15} {got:<15} ✗ FAIL")
            failed += 1

    total = passed + failed
    print(f"\n  Results: {passed}/{total} passed "
          f"({'%.1f' % (100*passed/total)}%)")
    return passed, failed


# ── Main demo ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  Stage 3 — OCR & Value Extraction Pipeline")
    print("=" * 60)

    # Run normalization tests (no OCR models needed)
    passed, failed = run_normalization_tests()

    # Save test results
    test_results = {
        "stage":  "Stage 3 - OCR & Value Extraction",
        "normalization_tests": {"passed": passed, "failed": failed,
                                "total": passed+failed},
        "ocr_engines": {
            "primary":  "PaddleOCR (offline, fast, print+handwriting)",
            "fallback": "TrOCR microsoft/trocr-base-handwritten",
            "strategy": "PaddleOCR first; TrOCR if confidence < 0.4",
        },
        "unit_normalization": {
            "si_prefixes_supported": list(SI_PREFIXES.keys()),
            "value_types":           list(UNIT_PATTERNS.keys()),
            "iec_shortform":         "4R7=4.7Ω, 2K2=2.2kΩ, 4n7=4.7nF",
        },
        "install_commands": {
            "paddleocr":  "pip install paddlepaddle paddleocr",
            "trocr":      "pip install transformers torch",
            "onnxruntime":"pip install onnxruntime-gpu",
        }
    }

    os.makedirs("/home/claude/phase2/outputs", exist_ok=True)
    with open("/home/claude/phase2/outputs/stage3_test_results.json","w") as f:
        json.dump(test_results, f, indent=2)

    print("\n  OCR engine availability:")
    try:
        from paddleocr import PaddleOCR
        print("  ✓ PaddleOCR installed")
    except ImportError:
        print("  ✗ PaddleOCR not installed (install: pip install paddlepaddle paddleocr)")

    try:
        from transformers import TrOCRProcessor
        print("  ✓ TrOCR (transformers) installed")
    except ImportError:
        print("  ✗ TrOCR not installed (install: pip install transformers)")

    print("\n  ✓ Stage 3 complete. Test results saved to outputs/stage3_test_results.json")
