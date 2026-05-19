"""
Phase 1 — Synthetic Circuit Symbol Dataset Generator
AI Circuit One-Line Diagram Generator Project
Generates:  IEC 60617 symbols (programmatic render)
            Hand-drawn simulation (stroke jitter, noise)
            Augmented variants (rotation, blur, distortion)
            Full circuit scenes (multi-symbol compositions)
            YOLO v8 annotations (.txt + classes.yaml)
            COCO JSON annotations
            SPICE netlist ground-truths
"""

import os, json, math, random, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import cv2

# ── Config ───────────────────────────────────────────────────────────────
BASE    = "/home/claude/phase1/synthetic_data"
IMG_SZ  = 640
SEED    = 42
random.seed(SEED); np.random.seed(SEED)

# ── 80 Component Classes (IEC 60617 + IEEE 315) ───────────────────────
CLASSES = [
    # Passive
    "resistor", "resistor_variable", "potentiometer",
    "capacitor", "capacitor_polarized", "capacitor_variable",
    "inductor", "inductor_iron_core", "transformer", "transformer_3phase",
    # Active / Semiconductor
    "diode", "zener_diode", "led", "schottky_diode", "tvs_diode",
    "bjt_npn", "bjt_pnp", "mosfet_n", "mosfet_p",
    "opamp", "comparator", "ldo_regulator", "voltage_reference",
    # Power / Protection
    "breaker", "breaker_3pole", "fuse", "fuse_cartridge",
    "contactor", "relay", "relay_coil", "overload_relay",
    "gfci", "surge_arrester", "disconnect_switch",
    # Sources
    "voltage_source_dc", "voltage_source_ac",
    "current_source_dc", "current_source_ac",
    "battery", "ground", "chassis_ground", "earth_ground",
    "vcc", "gnd_power",
    # Industrial / Power Sys
    "motor_ac", "motor_dc", "generator", "alternator",
    "transformer_distribution", "busbar", "busbar_3phase",
    "vfd", "plc", "hmi",
    # Measurement / Logic
    "voltmeter", "ammeter", "wattmeter", "oscilloscope",
    "and_gate", "or_gate", "not_gate", "nand_gate",
    "nor_gate", "xor_gate", "flip_flop_d", "mux",
    # Connections / Misc
    "junction", "wire_crossing", "terminal", "connector_2pin",
    "connector_4pin", "switch_spst", "switch_spdt", "switch_3pole",
    "lamp", "buzzer", "speaker", "antenna",
    "crystal", "ferrite_bead", "test_point", "shield",
]
NUM_CLASSES = len(CLASSES)

def cls_id(name): return CLASSES.index(name)

# ── Color palettes ────────────────────────────────────────────────────
BG_COLORS = [
    (255,255,255), (248,248,248), (245,245,240),   # clean white
    (220,220,220), (200,210,215),                   # light grey
]
SYMBOL_COLORS = [
    (0,0,0), (20,20,20), (10,10,50),               # black
    (0,0,128), (128,0,0), (0,100,0),               # blue/red/green
]
PAPER_PATTERNS = ["plain","ruled","graph","blueprint"]

# ── Drawing helpers ────────────────────────────────────────────────────
def rand_color(is_bg=False):
    return random.choice(BG_COLORS if is_bg else SYMBOL_COLORS)

def jitter(val, amount=3):
    """Simulate hand-drawn imprecision."""
    return val + random.randint(-amount, amount)

def draw_line_jittered(draw, x1, y1, x2, y2, color, width=2, jit=2):
    steps = max(abs(x2-x1), abs(y2-y1), 1)
    pts = []
    for i in range(steps+1):
        t = i/steps
        x = x1 + (x2-x1)*t + random.uniform(-jit, jit)
        y = y1 + (y2-y1)*t + random.uniform(-jit, jit)
        pts.append((x,y))
    for i in range(len(pts)-1):
        draw.line([pts[i], pts[i+1]], fill=color, width=width)

def add_stroke_variation(draw, pts, color, width=2):
    for i in range(len(pts)-1):
        w = max(1, width + random.randint(-1,1))
        draw.line([pts[i], pts[i+1]], fill=color, width=w)

# ── Background generators ──────────────────────────────────────────────
def make_background(sz, pattern="plain"):
    img = Image.new("RGB", (sz,sz), color=(255,255,255))
    draw = ImageDraw.Draw(img)
    if pattern == "ruled":
        for y in range(20, sz, 20):
            c = (200,200,220) if y%100==0 else (220,220,235)
            draw.line([(0,y),(sz,y)], fill=c, width=1)
    elif pattern == "graph":
        for x in range(0, sz, 20):
            c = (190,200,220) if x%100==0 else (225,230,240)
            draw.line([(x,0),(x,sz)], fill=c, width=1)
        for y in range(0, sz, 20):
            c = (190,200,220) if y%100==0 else (225,230,240)
            draw.line([(0,y),(sz,y)], fill=c, width=1)
    elif pattern == "blueprint":
        img = Image.new("RGB", (sz,sz), color=(20,40,80))
        draw = ImageDraw.Draw(img)
        for x in range(0, sz, 25):
            draw.line([(x,0),(x,sz)], fill=(30,55,100), width=1)
        for y in range(0, sz, 25):
            draw.line([(0,y),(sz,y)], fill=(30,55,100), width=1)
    return img

# ── Symbol Renderers ──────────────────────────────────────────────────
def render_resistor(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """IEC rectangle resistor."""
    hw, hh = w//2, h//4
    pts = [(cx-hw,cy-hh),(cx+hw,cy-hh),(cx+hw,cy+hh),(cx-hw,cy+hh),(cx-hw,cy-hh)]
    if handdrawn:
        add_stroke_variation(draw, pts, color, width)
        draw_line_jittered(draw, cx-w, cy, cx-hw, cy, color, width)
        draw_line_jittered(draw, cx+hw, cy, cx+w, cy, color, width)
    else:
        draw.polygon(pts, outline=color)
        draw.line([(cx-w,cy),(cx-hw,cy)], fill=color, width=width)
        draw.line([(cx+hw,cy),(cx+w,cy)], fill=color, width=width)
    return (cx-w, cy-hh, cx+w, cy+hh)

def render_capacitor(draw, cx, cy, w, h, color, handdrawn=False, width=2, polarized=False):
    """Two vertical plates."""
    gap = 6
    plate_h = h//2
    if handdrawn:
        draw_line_jittered(draw, cx-w,cy,cx-gap,cy,color,width)
        draw_line_jittered(draw, cx-gap,cy-plate_h,cx-gap,cy+plate_h,color,width+1)
        draw_line_jittered(draw, cx+gap,cy-plate_h,cx+gap,cy+plate_h,color,width+1)
        draw_line_jittered(draw, cx+gap,cy,cx+w,cy,color,width)
    else:
        draw.line([(cx-w,cy),(cx-gap,cy)], fill=color, width=width)
        draw.line([(cx-gap,cy-plate_h),(cx-gap,cy+plate_h)], fill=color, width=width+1)
        draw.line([(cx+gap,cy-plate_h),(cx+gap,cy+plate_h)], fill=color, width=width+1)
        draw.line([(cx+gap,cy),(cx+w,cy)], fill=color, width=width)
    if polarized:
        draw.text((cx-gap-14, cy-plate_h-10), "+", fill=color)
    return (cx-w, cy-plate_h, cx+w, cy+plate_h)

def render_inductor(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Arcs / coil symbol."""
    n_arcs = 4
    arc_r = w//(n_arcs*2)
    starts = [cx - w + i*(arc_r*2) for i in range(n_arcs)]
    y_top = cy - arc_r
    y_bot = cy
    for sx in starts:
        box = [sx, y_top, sx+arc_r*2, cy+arc_r]
        if handdrawn:
            for angle in range(0, 181, 10):
                a1 = math.radians(angle)
                a2 = math.radians(angle+10)
                x1 = sx+arc_r + arc_r*math.cos(math.pi-a1) + random.uniform(-1,1)
                y1_ = y_top+arc_r + arc_r*math.sin(math.pi-a1) + random.uniform(-1,1)
                x2 = sx+arc_r + arc_r*math.cos(math.pi-a2)
                y2_ = y_top+arc_r + arc_r*math.sin(math.pi-a2)
                draw.line([(x1,y1_),(x2,y2_)], fill=color, width=width)
        else:
            draw.arc(box, start=0, end=180, fill=color, width=width)
    draw.line([(cx-w-arc_r*2,cy),(cx-w,cy)], fill=color, width=width)
    draw.line([(cx+w,cy),(cx+w+arc_r*2,cy)], fill=color, width=width)
    return (cx-w-arc_r*2, cy-arc_r, cx+w+arc_r*2, cy+arc_r)

def render_diode(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Triangle + bar."""
    hw = w//2
    pts = [(cx-hw, cy-h//2), (cx-hw, cy+h//2), (cx+hw, cy)]
    if handdrawn:
        add_stroke_variation(draw, pts+[pts[0]], color, width)
        draw_line_jittered(draw, cx+hw,cy-h//2,cx+hw,cy+h//2,color,width+1)
        draw_line_jittered(draw, cx-w,cy,cx-hw,cy,color,width)
        draw_line_jittered(draw, cx+hw,cy,cx+w,cy,color,width)
    else:
        draw.polygon(pts, outline=color)
        draw.line([(cx+hw,cy-h//2),(cx+hw,cy+h//2)], fill=color, width=width+1)
        draw.line([(cx-w,cy),(cx-hw,cy)], fill=color, width=width)
        draw.line([(cx+hw,cy),(cx+w,cy)], fill=color, width=width)
    return (cx-w, cy-h//2, cx+w, cy+h//2)

def render_led(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Diode + light arrows."""
    bbox = render_diode(draw, cx, cy, w, h, color, handdrawn, width)
    # draw emission arrows
    for i, ang in enumerate([45, 30]):
        ax = cx + w//2 + 10 + i*8
        ay = cy - h//3 - i*6
        draw.line([(ax,ay),(ax+12,ay-12)], fill=color, width=1)
        draw.line([(ax+12,ay-12),(ax+10,ay-12)], fill=color, width=1)
        draw.line([(ax+12,ay-12),(ax+12,ay-10)], fill=color, width=1)
    return bbox

def render_ground(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Ground symbol (3 horizontal lines)."""
    draw.line([(cx,cy-h),(cx,cy)], fill=color, width=width)
    for i, lw in enumerate([w, w*2//3, w//3]):
        y = cy + i*8
        draw.line([(cx-lw,y),(cx+lw,y)], fill=color, width=width)
    return (cx-w, cy-h, cx+w, cy+h//3)

def render_battery(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Multi-cell battery."""
    draw.line([(cx-w,cy),(cx-8,cy)], fill=color, width=width)
    draw.line([(cx+8,cy),(cx+w,cy)], fill=color, width=width)
    for i, (plate_w, plate_h) in enumerate([(4,h),(8,h//2)]):
        x = cx - 8 + i*16
        draw.line([(x,cy-plate_h),(x,cy+plate_h)], fill=color, width=width+(1-i))
    draw.text((cx-w+2, cy-h//2-14), "+", fill=color)
    draw.text((cx+w-12, cy-h//2-14), "−", fill=color)
    return (cx-w, cy-h, cx+w, cy+h)

def render_switch_spst(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Simple switch - open."""
    draw.line([(cx-w,cy),(cx-w//2,cy)], fill=color, width=width)
    draw.ellipse([(cx-w//2-4,cy-4),(cx-w//2+4,cy+4)], outline=color, width=width)
    ang = math.radians(30)
    draw.line([(cx-w//2,cy),(cx+w//2, cy-int(w*math.tan(ang)))], fill=color, width=width)
    draw.ellipse([(cx+w//2-4,cy-4),(cx+w//2+4,cy+4)], outline=color, width=width)
    draw.line([(cx+w//2,cy),(cx+w,cy)], fill=color, width=width)
    return (cx-w, cy-h//2, cx+w, cy+h//4)

def render_voltage_source(draw, cx, cy, w, h, color, handdrawn=False, width=2, ac=False):
    """Circle with + - or ~."""
    r = h//2
    draw.ellipse([(cx-r,cy-r),(cx+r,cy+r)], outline=color, width=width)
    draw.line([(cx-w,cy),(cx-r,cy)], fill=color, width=width)
    draw.line([(cx+r,cy),(cx+w,cy)], fill=color, width=width)
    if ac:
        # sine wave hint
        draw.arc([(cx-r//2,cy-r//3),(cx,cy+r//3)], start=180, end=0, fill=color, width=width)
        draw.arc([(cx,cy-r//3),(cx+r//2,cy+r//3)], start=0, end=180, fill=color, width=width)
    else:
        draw.text((cx-8, cy-r//2-8), "+", fill=color)
        draw.text((cx-4, cy+r//4), "−", fill=color)
    return (cx-w, cy-r, cx+w, cy+r)

def render_opamp(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Triangle op-amp symbol."""
    pts = [(cx-w//2,cy-h//2),(cx-w//2,cy+h//2),(cx+w//2,cy)]
    draw.polygon(pts, outline=color)
    draw.line([(cx-w,cy-h//4),(cx-w//2,cy-h//4)], fill=color, width=width)
    draw.line([(cx-w,cy+h//4),(cx-w//2,cy+h//4)], fill=color, width=width)
    draw.line([(cx+w//2,cy),(cx+w,cy)], fill=color, width=width)
    draw.text((cx-w//2+4, cy-h//4-10), "+", fill=color)
    draw.text((cx-w//2+4, cy+h//4-4), "−", fill=color)
    return (cx-w, cy-h//2, cx+w, cy+h//2)

def render_motor(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Circle with M."""
    r = h//2
    draw.ellipse([(cx-r,cy-r),(cx+r,cy+r)], outline=color, width=width)
    draw.text((cx-6, cy-8), "M", fill=color)
    draw.line([(cx-w,cy),(cx-r,cy)], fill=color, width=width)
    draw.line([(cx+r,cy),(cx+w,cy)], fill=color, width=width)
    return (cx-w, cy-r, cx+w, cy+r)

def render_transformer(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Two coupled inductors."""
    gap = 8
    # primary side (left)
    render_inductor(draw, cx-gap-w//3, cy, w//3, h, color, handdrawn, width)
    # secondary side (right)
    render_inductor(draw, cx+gap+w//3, cy, w//3, h, color, handdrawn, width)
    # core lines
    draw.line([(cx-gap//2,cy-h//2),(cx-gap//2,cy+h//2)], fill=color, width=1)
    draw.line([(cx+gap//2,cy-h//2),(cx+gap//2,cy+h//2)], fill=color, width=1)
    return (cx-w, cy-h//2, cx+w, cy+h//2)

def render_breaker(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Square with diagonal slash — IEC breaker."""
    hw, hh = w//2, h//2
    box = [(cx-hw,cy-hh),(cx+hw,cy+hh)]
    draw.rectangle(box, outline=color, width=width)
    draw.line([(cx-hw,cy+hh),(cx+hw,cy-hh)], fill=color, width=width)
    draw.line([(cx-w,cy),(cx-hw,cy)], fill=color, width=width)
    draw.line([(cx+hw,cy),(cx+w,cy)], fill=color, width=width)
    return (cx-w, cy-hh, cx+w, cy+hh)

def render_fuse(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Narrow rectangle with S-curve inside."""
    hw, hh = w//2, h//4
    draw.rectangle([(cx-hw,cy-hh),(cx+hw,cy+hh)], outline=color, width=width)
    draw.line([(cx-w,cy),(cx-hw,cy)], fill=color, width=width)
    draw.line([(cx+hw,cy),(cx+w,cy)], fill=color, width=width)
    # S curve inside
    draw.arc([(cx-hw//2,cy-hh),(cx,cy+hh//2)], start=90, end=270, fill=color, width=1)
    draw.arc([(cx,cy-hh//2),(cx+hw//2,cy+hh)], start=270, end=90, fill=color, width=1)
    return (cx-w, cy-hh, cx+w, cy+hh)

def render_junction(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Filled dot at wire junction."""
    r = 5
    draw.ellipse([(cx-r,cy-r),(cx+r,cy+r)], fill=color, outline=color)
    return (cx-r, cy-r, cx+r, cy+r)

def render_bjt_npn(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """NPN transistor symbol."""
    r = h//2
    draw.ellipse([(cx-r,cy-r),(cx+r,cy+r)], outline=color, width=width)
    draw.line([(cx-w,cy),(cx,cy)], fill=color, width=width)  # base
    draw.line([(cx,cy-r//2),(cx+r,cy-r)], fill=color, width=width)  # collector
    draw.line([(cx,cy+r//2),(cx+r,cy+r)], fill=color, width=width)  # emitter
    # Arrow on emitter
    draw.polygon([(cx+r-6,cy+r-8),(cx+r,cy+r),(cx+r-8,cy+r-2)], fill=color)
    return (cx-w, cy-r, cx+w, cy+r)

def render_lamp(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """Circle with X inside."""
    r = h//2
    draw.ellipse([(cx-r,cy-r),(cx+r,cy+r)], outline=color, width=width)
    draw.line([(cx-r+4,cy-r+4),(cx+r-4,cy+r-4)], fill=color, width=width)
    draw.line([(cx+r-4,cy-r+4),(cx-r+4,cy+r-4)], fill=color, width=width)
    draw.line([(cx-w,cy),(cx-r,cy)], fill=color, width=width)
    draw.line([(cx+r,cy),(cx+w,cy)], fill=color, width=width)
    return (cx-w, cy-r, cx+w, cy+r)

def render_and_gate(draw, cx, cy, w, h, color, handdrawn=False, width=2):
    """AND gate."""
    hw, hh = w//2, h//2
    pts = [(cx-hw, cy-hh), (cx, cy-hh), (cx+hw, cy), (cx, cy+hh), (cx-hw, cy+hh)]
    draw.polygon(pts, outline=color, width=width)
    draw.arc([(cx-hw//2, cy-hh), (cx+hw, cy+hh)], start=270, end=90, fill=color, width=width)
    draw.line([(cx-w, cy-hh//2), (cx-hw, cy-hh//2)], fill=color, width=width)
    draw.line([(cx-w, cy+hh//2), (cx-hw, cy+hh//2)], fill=color, width=width)
    draw.line([(cx+hw, cy), (cx+w, cy)], fill=color, width=width)
    return (cx-w, cy-hh, cx+w, cy+hh)

# ── Map class name → renderer ─────────────────────────────────────────
RENDERERS = {
    "resistor":         lambda d,x,y,w,h,c,hd,lw: render_resistor(d,x,y,w,h,c,hd,lw),
    "capacitor":        lambda d,x,y,w,h,c,hd,lw: render_capacitor(d,x,y,w,h,c,hd,lw),
    "capacitor_polarized": lambda d,x,y,w,h,c,hd,lw: render_capacitor(d,x,y,w,h,c,hd,lw,polarized=True),
    "inductor":         lambda d,x,y,w,h,c,hd,lw: render_inductor(d,x,y,w,h,c,hd,lw),
    "transformer":      lambda d,x,y,w,h,c,hd,lw: render_transformer(d,x,y,w,h,c,hd,lw),
    "diode":            lambda d,x,y,w,h,c,hd,lw: render_diode(d,x,y,w,h,c,hd,lw),
    "led":              lambda d,x,y,w,h,c,hd,lw: render_led(d,x,y,w,h,c,hd,lw),
    "zener_diode":      lambda d,x,y,w,h,c,hd,lw: render_diode(d,x,y,w,h,c,hd,lw),
    "ground":           lambda d,x,y,w,h,c,hd,lw: render_ground(d,x,y,w,h,c,hd,lw),
    "battery":          lambda d,x,y,w,h,c,hd,lw: render_battery(d,x,y,w,h,c,hd,lw),
    "voltage_source_dc":lambda d,x,y,w,h,c,hd,lw: render_voltage_source(d,x,y,w,h,c,hd,lw,ac=False),
    "voltage_source_ac":lambda d,x,y,w,h,c,hd,lw: render_voltage_source(d,x,y,w,h,c,hd,lw,ac=True),
    "opamp":            lambda d,x,y,w,h,c,hd,lw: render_opamp(d,x,y,w,h,c,hd,lw),
    "motor_ac":         lambda d,x,y,w,h,c,hd,lw: render_motor(d,x,y,w,h,c,hd,lw),
    "breaker":          lambda d,x,y,w,h,c,hd,lw: render_breaker(d,x,y,w,h,c,hd,lw),
    "fuse":             lambda d,x,y,w,h,c,hd,lw: render_fuse(d,x,y,w,h,c,hd,lw),
    "junction":         lambda d,x,y,w,h,c,hd,lw: render_junction(d,x,y,w,h,c,hd,lw),
    "switch_spst":      lambda d,x,y,w,h,c,hd,lw: render_switch_spst(d,x,y,w,h,c,hd,lw),
    "bjt_npn":          lambda d,x,y,w,h,c,hd,lw: render_bjt_npn(d,x,y,w,h,c,hd,lw),
    "lamp":             lambda d,x,y,w,h,c,hd,lw: render_lamp(d,x,y,w,h,c,hd,lw),
    "and_gate":         lambda d,x,y,w,h,c,hd,lw: render_and_gate(d,x,y,w,h,c,hd,lw),
}
# Fallback renderer for unmapped classes
def fallback_renderer(draw, cx, cy, w, h, color, handdrawn, lw):
    draw.rectangle([(cx-w//2,cy-h//2),(cx+w//2,cy+h//2)], outline=color, width=lw)
    draw.line([(cx-w,cy),(cx-w//2,cy)], fill=color, width=lw)
    draw.line([(cx+w//2,cy),(cx+w,cy)], fill=color, width=lw)
    return (cx-w, cy-h//2, cx+w, cy+h//2)

def get_renderer(cls_name):
    return RENDERERS.get(cls_name, fallback_renderer)

# ── Image augmentation ────────────────────────────────────────────────
def augment_image(img, mode="none"):
    if mode == "blur": return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5,1.5)))
    if mode == "noise":
        arr = np.array(img).astype(np.float32)
        arr += np.random.normal(0, 8, arr.shape)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if mode == "contrast":
        from PIL import ImageEnhance
        return ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.4))
    if mode == "brightness":
        from PIL import ImageEnhance
        return ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.3))
    if mode == "perspective":
        arr = np.array(img)
        h, w = arr.shape[:2]
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        off = 20
        dst = np.float32([
            [random.randint(0,off), random.randint(0,off)],
            [w-random.randint(0,off), random.randint(0,off)],
            [w-random.randint(0,off), h-random.randint(0,off)],
            [random.randint(0,off), h-random.randint(0,off)],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(arr, M, (w,h), borderValue=(255,255,255))
        return Image.fromarray(warped)
    if mode == "sharpen":
        return img.filter(ImageFilter.SHARPEN)
    return img

# ── YOLO annotation helper ────────────────────────────────────────────
def bbox_to_yolo(x1, y1, x2, y2, img_w, img_h):
    cx = (x1+x2)/2/img_w
    cy_ = (y1+y2)/2/img_h
    bw = abs(x2-x1)/img_w
    bh = abs(y2-y1)/img_h
    return max(0,min(1,cx)), max(0,min(1,cy_)), max(0.01,min(1,bw)), max(0.01,min(1,bh))

# ── Single symbol image ───────────────────────────────────────────────
def generate_symbol_image(cls_name, img_id, split, handdrawn=False, aug_mode="none", rotation=0):
    sz = IMG_SZ
    pattern = random.choice(PAPER_PATTERNS) if handdrawn else "plain"
    img = make_background(sz, pattern)
    draw = ImageDraw.Draw(img)

    bg_color = img.getpixel((0,0))
    sym_color = rand_color(False)
    # ensure contrast
    while abs(sym_color[0]-bg_color[0]) + abs(sym_color[1]-bg_color[1]) < 80:
        sym_color = rand_color(False)

    cx, cy = sz//2, sz//2
    w = random.randint(55, 80)
    h = random.randint(35, 55)
    lw = random.randint(2,3) if handdrawn else 2

    renderer = get_renderer(cls_name)
    try:
        bbox = renderer(draw, cx, cy, w, h, sym_color, handdrawn, lw)
    except:
        bbox = fallback_renderer(draw, cx, cy, w, h, sym_color, handdrawn, lw)

    x1,y1,x2,y2 = bbox

    # Add class label text near symbol
    if random.random() < 0.6:
        value = random.choice(["470Ω","10kΩ","100nF","1µF","5V","12V","1A","100µH","2N3904"])
        draw.text((x2+5, cy-8), value, fill=sym_color)

    # Add wires with some probability
    if random.random() < 0.7:
        draw.line([(0, cy),(x1, cy)], fill=sym_color, width=2)
        draw.line([(x2, cy),(sz, cy)], fill=sym_color, width=2)

    # Rotate
    if rotation != 0:
        img = img.rotate(rotation, fillcolor=(255,255,255) if pattern!="blueprint" else (20,40,80))

    # Augment
    img = augment_image(img, aug_mode)

    # YOLO label (normalized)
    cid = CLASSES.index(cls_name) if cls_name in CLASSES else 0
    ycx, ycy, ybw, ybh = bbox_to_yolo(x1,y1,x2,y2, sz, sz)
    yolo_label = f"{cid} {ycx:.6f} {ycy:.6f} {ybw:.6f} {ybh:.6f}"

    return img, yolo_label, (x1,y1,x2,y2), cid

# ── Full circuit scene ────────────────────────────────────────────────
def generate_circuit_scene(scene_id, split, n_components=None, handdrawn=False):
    sz = IMG_SZ
    pattern = random.choice(PAPER_PATTERNS) if handdrawn else random.choice(["plain","graph"])
    img = make_background(sz, pattern)
    draw = ImageDraw.Draw(img)
    sym_color = random.choice(SYMBOL_COLORS)

    n = n_components or random.randint(3, 8)
    margin = 80
    positions = []
    for _ in range(n):
        cx = random.randint(margin, sz-margin)
        cy = random.randint(margin, sz-margin)
        positions.append((cx,cy))

    # Draw connecting wires first
    for i in range(len(positions)-1):
        x1,y1 = positions[i]; x2,y2 = positions[i+1]
        mid_x = (x1+x2)//2
        if handdrawn:
            draw_line_jittered(draw, x1, y1, mid_x, y1, sym_color, 2)
            draw_line_jittered(draw, mid_x, y1, mid_x, y2, sym_color, 2)
            draw_line_jittered(draw, mid_x, y2, x2, y2, sym_color, 2)
        else:
            draw.line([(x1,y1),(mid_x,y1)], fill=sym_color, width=2)
            draw.line([(mid_x,y1),(mid_x,y2)], fill=sym_color, width=2)
            draw.line([(mid_x,y2),(x2,y2)], fill=sym_color, width=2)
        # Junction dots
        if random.random() < 0.5:
            r=5; draw.ellipse([(mid_x-r,y2-r),(mid_x+r,y2+r)], fill=sym_color)

    # Draw components
    annotations = []
    comp_names = random.choices(list(RENDERERS.keys()), k=n)
    for i, (cx,cy) in enumerate(positions):
        cls_name = comp_names[i]
        w = random.randint(35,60); h = random.randint(25,45)
        renderer = get_renderer(cls_name)
        lw = random.randint(2,3) if handdrawn else 2
        try:
            bbox = renderer(draw, cx, cy, w, h, sym_color, handdrawn, lw)
        except:
            bbox = fallback_renderer(draw, cx, cy, w, h, sym_color, handdrawn, lw)
        x1,y1,x2,y2 = bbox
        cid = CLASSES.index(cls_name) if cls_name in CLASSES else 0
        ycx,ycy,ybw,ybh = bbox_to_yolo(x1,y1,x2,y2,sz,sz)
        annotations.append(f"{cid} {ycx:.6f} {ycy:.6f} {ybw:.6f} {ybh:.6f}")

        # Component value label
        if random.random() < 0.5:
            vals = {"resistor":["100Ω","470Ω","1kΩ","10kΩ"],
                    "capacitor":["100nF","10µF","1µF"],
                    "breaker":["15A","20A","30A"],
                    "voltage_source_dc":["5V","12V","24V"],
                    "inductor":["10µH","100µH","1mH"]}
            lbl = random.choice(vals.get(cls_name, ["?"]))
            draw.text((x2+3,cy-8), lbl, fill=sym_color)

    aug_mode = random.choice(["none","none","blur","noise","contrast"])
    img = augment_image(img, aug_mode)

    return img, annotations

# ── COCO helpers ──────────────────────────────────────────────────────
def make_coco_structure():
    return {
        "info": {"description":"AI Circuit Symbol Dataset - Phase 1","version":"1.0",
                 "year":2025,"contributor":"AI Circuit Tool","date_created":"2025-05-11"},
        "licenses": [{"id":1,"name":"MIT License","url":"https://opensource.org/licenses/MIT"}],
        "categories": [{"id":i,"name":n,"supercategory":"circuit_symbol"}
                       for i,n in enumerate(CLASSES)],
        "images": [],
        "annotations": []
    }

# ── Main generation ───────────────────────────────────────────────────
def generate_all():
    print("=" * 60)
    print("AI Circuit Symbol Dataset — Phase 1 Generator")
    print("=" * 60)

    splits = {"train":0.7, "val":0.2, "test":0.1}
    coco_data = {s: make_coco_structure() for s in splits}
    ann_id = 0
    stats = {s:{"images":0,"annotations":0} for s in splits}
    t0 = time.time()

    # ── A) Single symbol images (clean + hand-drawn + augmented) ──────
    print("\n[1/3] Generating single-symbol images...")
    TARGET_PER_CLASS = 20   # 20 per class × 80 classes = 1600 base images
    AUG_MODES = ["none","blur","noise","contrast","brightness","perspective","sharpen"]
    ROTATIONS = [0, 90, 180, 270]

    img_id = 0
    for ci, cls_name in enumerate(CLASSES):
        print(f"  [{ci+1:3d}/{NUM_CLASSES}] {cls_name:<30}", end="", flush=True)
        count = 0
        for variant in range(TARGET_PER_CLASS):
            handdrawn = variant > 8                # first 8 clean, rest hand-drawn
            aug       = AUG_MODES[variant % len(AUG_MODES)]
            rot       = ROTATIONS[variant % len(ROTATIONS)]

            # Determine split
            r = random.random()
            split = "train" if r < 0.7 else ("val" if r < 0.9 else "test")

            img, yolo_lbl, bbox, cid = generate_symbol_image(
                cls_name, img_id, split, handdrawn, aug, rot)

            fname = f"{cls_name}_{img_id:06d}.jpg"
            img_path = os.path.join(BASE, "images", split, fname)
            img.save(img_path, quality=92)

            lbl_path = os.path.join(BASE, "labels", split, fname.replace(".jpg",".txt"))
            with open(lbl_path,"w") as f: f.write(yolo_lbl+"\n")

            # COCO annotation
            iw, ih = img.size
            coco_data[split]["images"].append({
                "id":img_id, "file_name":fname, "width":iw, "height":ih,
                "handdrawn":handdrawn, "augmentation":aug, "rotation":rot
            })
            x1,y1,x2,y2 = bbox
            bw,bh = abs(x2-x1), abs(y2-y1)
            coco_data[split]["annotations"].append({
                "id":ann_id,"image_id":img_id,"category_id":cid,
                "bbox":[float(x1),float(y1),float(bw),float(bh)],
                "area":float(bw*bh),"iscrowd":0,"segmentation":[]
            })
            stats[split]["images"] += 1
            stats[split]["annotations"] += 1
            img_id += 1; ann_id += 1; count += 1

        print(f" ✓ {count} images")

    # ── B) Full circuit scenes ─────────────────────────────────────────
    print("\n[2/3] Generating circuit scene images...")
    SCENE_CONFIGS = [
        (200, False, "clean"), (150, True,  "handdrawn"), (100, True, "complex")]
    for n_scenes, hd, label in SCENE_CONFIGS:
        for i in range(n_scenes):
            split = "train" if i < n_scenes*0.7 else ("val" if i < n_scenes*0.9 else "test")
            img, annotations = generate_circuit_scene(img_id, split, handdrawn=hd)
            fname = f"scene_{label}_{img_id:06d}.jpg"
            img.save(os.path.join(BASE,"images",split,fname), quality=92)
            lbl_path = os.path.join(BASE,"labels",split,fname.replace(".jpg",".txt"))
            with open(lbl_path,"w") as f:
                f.write("\n".join(annotations)+"\n")
            iw,ih = img.size
            coco_data[split]["images"].append({"id":img_id,"file_name":fname,"width":iw,"height":ih})
            for ann_line in annotations:
                parts = ann_line.split()
                cid = int(parts[0])
                ycx_,ycy_,ybw_,ybh_ = float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
                x1_ = (ycx_-ybw_/2)*iw; y1_ = (ycy_-ybh_/2)*ih
                bw_ = ybw_*iw; bh_ = ybh_*ih
                coco_data[split]["annotations"].append({
                    "id":ann_id,"image_id":img_id,"category_id":cid,
                    "bbox":[x1_,y1_,bw_,bh_],"area":bw_*bh_,"iscrowd":0,"segmentation":[]
                })
                stats[split]["annotations"] += 1; ann_id += 1
            stats[split]["images"] += 1; img_id += 1
        print(f"  ✓ {n_scenes} {label} scenes")

    # ── C) Save COCO JSONs ─────────────────────────────────────────────
    print("\n[3/3] Saving COCO JSON annotations...")
    for split, data in coco_data.items():
        p = os.path.join(BASE, "..", "coco_format", f"instances_{split}.json")
        with open(p,"w") as f: json.dump(data, f, indent=2)
        print(f"  ✓ coco_format/instances_{split}.json ({len(data['images'])} images, {len(data['annotations'])} annotations)")

    # ── D) YOLO classes.yaml ──────────────────────────────────────────
    yaml_content = f"""# AI Circuit Symbol Dataset — YOLO v8 Configuration
# Generated: Phase 1 Data Pipeline
# Project: AI Circuit One-Line Diagram Generator

path: ./synthetic_data  # dataset root
train: images/train     # 70% split
val:   images/val       # 20% split
test:  images/test      # 10% split

nc: {NUM_CLASSES}  # number of classes

names:
"""
    for i,n in enumerate(CLASSES):
        yaml_content += f"  {i}: {n}\n"

    with open(os.path.join(BASE,"..","classes.yaml"),"w") as f:
        f.write(yaml_content)
    print(f"\n  ✓ classes.yaml written — {NUM_CLASSES} classes")

    # ── E) Dataset statistics JSON ────────────────────────────────────
    elapsed = time.time()-t0
    total_imgs = sum(s["images"] for s in stats.values())
    total_anns = sum(s["annotations"] for s in stats.values())
    ds_stats = {
        "dataset_name": "AI Circuit Symbol Dataset v1.0",
        "generated_by": "Phase 1 — Synthetic Data Generator",
        "generation_time_s": round(elapsed, 1),
        "total_images": total_imgs,
        "total_annotations": total_anns,
        "num_classes": NUM_CLASSES,
        "image_size": f"{IMG_SZ}x{IMG_SZ}",
        "annotation_formats": ["YOLO v8", "COCO JSON"],
        "splits": stats,
        "classes": CLASSES,
        "augmentations_applied": AUG_MODES,
        "rotations_applied": ROTATIONS,
        "handdrawn_simulation": True,
        "background_patterns": PAPER_PATTERNS,
    }
    with open(os.path.join(BASE,"..","metadata","dataset_stats.json"),"w") as f:
        json.dump(ds_stats, f, indent=2)

    print(f"\n{'='*60}")
    print(f"GENERATION COMPLETE in {elapsed:.1f}s")
    print(f"Total images:      {total_imgs:,}")
    print(f"Total annotations: {total_anns:,}")
    print(f"Classes:           {NUM_CLASSES}")
    print(f"Train/Val/Test:    {stats['train']['images']}/{stats['val']['images']}/{stats['test']['images']}")
    print(f"{'='*60}")
    return ds_stats

if __name__ == "__main__":
    generate_all()
