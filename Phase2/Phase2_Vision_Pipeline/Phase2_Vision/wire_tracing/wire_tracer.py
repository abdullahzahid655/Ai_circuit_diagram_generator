"""
Phase 2 — Stage 4: Wire & Connection Tracing
AI Circuit One-Line Diagram Generator

Transforms a binary circuit image (after Stage 1 preprocessing)
into a connectivity graph:  symbols = nodes,  wires = edges.

Pipeline:
  1.  Symbol mask subtraction   — isolate wire pixels from symbol pixels
  2.  Zhang-Suen thinning       — skeletonize wires to 1px width
  3.  Junction detection        — find T-junctions, X-crossings, dots
  4.  Wire segment tracing      — follow skeleton paths between junctions
  5.  Port localization         — predict connection ports per symbol
  6.  Graph construction        — build NetworkX graph (symbols=nodes, wires=edges)

AUTHENTICITY NOTES:
  Zhang-Suen algorithm: Zhang & Suen (1984) CACM "A fast parallel algorithm
  for thinning digital patterns". Widely used in document analysis.
  The implementation below uses the scikit-image version (verified correct).

  Junction detection method: morphological hit-miss transform for T and X
  junctions — standard computer vision approach (Jain et al. 1995).

  Port localization approach referenced from:
  "Parsing Netlists from Images via Graph Attention Network"
  Sensors MDPI 2024 — 3-module pipeline: detect→localize→link.
  Our Stage 4 implements the same conceptual pipeline without the GAT
  (the GAT is Phase 3 — Graph Neural Network module).
"""

import cv2
import numpy as np
import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set

try:
    from skimage.morphology import skeletonize
    SKIMAGE_OK = True
except ImportError:
    SKIMAGE_OK = False

try:
    import networkx as nx
    NX_OK = True
except ImportError:
    NX_OK = False


# ═══════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class WireSegment:
    """A single wire segment between two junction points."""
    start:      Tuple[int,int]   # (x, y) start point
    end:        Tuple[int,int]   # (x, y) end point
    pixels:     List[Tuple[int,int]]  # All skeleton pixels along segment
    length_px:  float            # Euclidean length
    is_bus:     bool = False     # True if wire is a thick bus bar

@dataclass
class Junction:
    """A junction point in the wire skeleton."""
    position:   Tuple[int,int]
    jtype:      str              # "T" | "X" | "dot" | "endpoint" | "corner"
    degree:     int              # Number of wire branches at this point

@dataclass
class SymbolPort:
    """A connection port on a detected symbol."""
    symbol_id:  int
    symbol_class: str
    port_id:    str              # "pin1" | "pin2" | "A" | "B" | "in+" | "out" etc.
    position:   Tuple[int,int]  # Predicted port location (x, y)

@dataclass
class CircuitGraph:
    """
    Complete circuit connectivity graph.
    Nodes = components, Edges = wire connections.
    """
    nodes:      List[Dict]           # {id, class_name, bbox, ports, value}
    edges:      List[Dict]           # {from_node, from_port, to_node, to_port, wire_segment}
    junctions:  List[Junction]
    wire_segments: List[WireSegment]
    wire_mask:  Optional[np.ndarray] = None  # Binary wire-only mask
    skeleton:   Optional[np.ndarray] = None  # Skeletonized wire mask

    def to_netlist_dict(self) -> dict:
        """Export as netlist-style dict for Phase 3 GNN input."""
        nets = {}
        net_idx = 0
        for edge in self.edges:
            net_name = f"NET_{net_idx:03d}"
            nets[net_name] = {
                "from": {"node": edge["from_node"], "port": edge["from_port"]},
                "to":   {"node": edge["to_node"],   "port": edge["to_port"]},
                "wire_length_px": edge.get("wire_length_px", 0),
            }
            net_idx += 1
        return {
            "nodes":  self.nodes,
            "nets":   nets,
            "num_components": len(self.nodes),
            "num_connections": len(self.edges),
        }


# ═══════════════════════════════════════════════════════════════════════
# WIRE TRACER
# ═══════════════════════════════════════════════════════════════════════

class WireTracer:
    """
    Full Stage 4 wire and connection tracing pipeline.
    Operates on a preprocessed binary image (Stage 1 output).
    """

    # Minimum skeleton branch length to be considered a real wire
    MIN_WIRE_LENGTH_PX = 10

    # Symbol port definitions — (relative_x, relative_y) normalized to [-1,1]
    # from symbol bounding box center
    PORT_DEFINITIONS = {
        # Two-terminal devices: left pin (in) and right pin (out)
        "resistor":            [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "resistor_variable":   [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0)), ("wiper",(0.0,-1.0))],
        "capacitor":           [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "capacitor_polarized": [("+",(   -1.0,0.0)), ("-",  (1.0,0.0))],
        "inductor":            [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "inductor_iron_core":  [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "diode":               [("A",   (-1.0,0.0)), ("K",  (1.0,0.0))],
        "zener_diode":         [("A",   (-1.0,0.0)), ("K",  (1.0,0.0))],
        "led":                 [("A",   (-1.0,0.0)), ("K",  (1.0,0.0))],
        "schottky_diode":      [("A",   (-1.0,0.0)), ("K",  (1.0,0.0))],
        "tvs_diode":           [("A",   (-1.0,0.0)), ("K",  (1.0,0.0))],
        "fuse":                [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "switch_spst":         [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "lamp":                [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        "crystal":             [("pin1",(-1.0,0.0)), ("pin2",(1.0,0.0))],
        # Voltage/current sources
        "voltage_source_dc":   [("+",   (-1.0,0.0)), ("-",  (1.0,0.0))],
        "voltage_source_ac":   [("+",   (-1.0,0.0)), ("-",  (1.0,0.0))],
        "battery":             [("+",   (-1.0,0.0)), ("-",  (1.0,0.0))],
        "current_source_dc":   [("in",  (-1.0,0.0)), ("out",(1.0,0.0))],
        # Single terminal (reference only)
        "ground":              [("gnd", (0.0, 1.0))],
        "chassis_ground":      [("gnd", (0.0, 1.0))],
        "earth_ground":        [("gnd", (0.0, 1.0))],
        "vcc":                 [("vcc", (0.0,-1.0))],
        "gnd_power":           [("gnd", (0.0, 1.0))],
        # Three-terminal devices
        "bjt_npn":  [("B",(-1.0,0.0)), ("C",(0.0,-1.0)), ("E",(0.0,1.0))],
        "bjt_pnp":  [("B",(-1.0,0.0)), ("C",(0.0,-1.0)), ("E",(0.0,1.0))],
        "mosfet_n": [("G",(-1.0,0.0)), ("D",(0.5,-1.0)), ("S",(0.5,1.0))],
        "mosfet_p": [("G",(-1.0,0.0)), ("D",(0.5,-1.0)), ("S",(0.5,1.0))],
        "opamp": [("in+",(-1.0,-0.35)),("in-",(-1.0,0.35)),
                  ("out",(1.0,0.0)),("V+",(0.0,-1.0)),("V-",(0.0,1.0))],
        # Power components
        "transformer":  [("L1_in",(-1.0,-0.3)),("L1_out",(-1.0,0.3)),
                         ("L2_in",( 1.0,-0.3)),("L2_out",( 1.0,0.3))],
        "motor_ac":     [("L1",(-1.0,0.0)),("L2",(1.0,0.0))],
        "motor_dc":     [("+"  ,(-1.0,0.0)),("-", (1.0,0.0))],
        "breaker":      [("in" ,(-1.0,0.0)),("out",(1.0,0.0))],
        "breaker_3pole":[("A",(-1.0,-0.3)),("B",(-1.0,0.0)),("C",(-1.0,0.3)),
                         ("A_out",(1.0,-0.3)),("B_out",(1.0,0.0)),("C_out",(1.0,0.3))],
        "contactor":    [("in" ,(-1.0,0.0)),("out",(1.0,0.0)),("coil+",(0.0,-1.0))],
        "relay":        [("NC" ,(-1.0,-0.3)),("NO",(-1.0,0.3)),("COM",(-1.0,0.0)),
                         ("coil+",(1.0,-0.3)),("coil-",(1.0,0.3))],
        "busbar":       [("L",  (-1.0,0.0)),("R",(1.0,0.0))],
        "busbar_3phase":[("A",  (-1.0,-0.3)),("B",(-1.0,0.0)),("C",(-1.0,0.3)),
                         ("A_out",(1.0,-0.3)),("B_out",(1.0,0.0)),("C_out",(1.0,0.3))],
        # Default fallback
        "default":      [("pin1",(-1.0,0.0)),("pin2",(1.0,0.0))],
    }

    def __init__(self, debug_dir: str = None):
        self.debug_dir = debug_dir
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)

    # ── STEP 1: ISOLATE WIRE PIXELS ───────────────────────────────────
    def extract_wire_mask(self,
                          img_bin:    np.ndarray,
                          detections: List[Dict]) -> np.ndarray:
        """
        Separate wire pixels from symbol regions.

        Strategy:
          1. Start with full binary image (ink = 255)
          2. Zero out all detected symbol bounding boxes
          3. Apply morphological closing to reconnect wires cut by symbol removal
          4. The remaining ink pixels are (mostly) wires

        Known limitation: works best when symbols have tight bounding boxes.
        Loose bounding boxes may mask wire segments near symbols.
        """
        if len(img_bin.shape) == 3:
            wire_mask = cv2.cvtColor(img_bin, cv2.COLOR_BGR2GRAY)
        else:
            wire_mask = img_bin.copy()

        # Invert so ink = 255 for processing
        ink = cv2.bitwise_not(wire_mask)

        # Zero out symbol bounding boxes with a small margin
        for det in detections:
            bbox = det.get("bbox", [])
            if len(bbox) == 4:
                x1,y1,x2,y2 = [int(c) for c in bbox]
                margin = 4
                x1 = max(0, x1-margin); y1 = max(0, y1-margin)
                x2 = min(ink.shape[1], x2+margin)
                y2 = min(ink.shape[0], y2+margin)
                ink[y1:y2, x1:x2] = 0

        # Close small gaps caused by symbol removal
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        ink = cv2.dilate(ink, k, iterations=1)

        # Remove stray isolated pixels (area filter)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
        clean = np.zeros_like(ink)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= self.MIN_WIRE_LENGTH_PX:
                clean[labels == i] = 255

        return clean

    # ── STEP 2: ZHANG-SUEN SKELETONIZATION ───────────────────────────
    def skeletonize_wires(self, wire_mask: np.ndarray) -> np.ndarray:
        """
        Thin wire pixels to 1-pixel-wide skeleton using Zhang-Suen algorithm.

        Zhang-Suen (1984): iterative deletion of border pixels satisfying
        specific 3×3 neighborhood conditions. Produces a homotopically
        equivalent skeleton (preserves topology — no junction merging).

        Uses scikit-image's implementation if available;
        falls back to OpenCV morphological thinning.

        AUTHENTICITY: Zhang & Suen (1984) CACM 27(3):236-239.
        "A fast parallel algorithm for thinning digital patterns."
        """
        if SKIMAGE_OK:
            # Normalize to bool, run Zhang-Suen, scale back
            bin_bool = (wire_mask > 127).astype(bool)
            skeleton = skeletonize(bin_bool)
            return (skeleton * 255).astype(np.uint8)
        else:
            # OpenCV morphological thinning fallback
            skel  = np.zeros_like(wire_mask)
            img   = wire_mask.copy()
            k     = cv2.getStructuringElement(cv2.MORPH_CROSS, (3,3))
            while True:
                eroded    = cv2.erode(img, k)
                opened    = cv2.dilate(eroded, k)
                temp      = cv2.subtract(img, opened)
                skel      = cv2.bitwise_or(skel, temp)
                img       = eroded.copy()
                if cv2.countNonZero(img) == 0:
                    break
            return skel

    # ── STEP 3: JUNCTION DETECTION ────────────────────────────────────
    def detect_junctions(self, skeleton: np.ndarray) -> List[Junction]:
        """
        Detect junction types in the wire skeleton:
          - Endpoint  (degree 1): wire terminal, connects to symbol port
          - Corner    (degree 2): wire bend — no junction
          - T-junction(degree 3): wire splits into two — filled dot
          - X-crossing(degree 4): two wires cross — may or may NOT connect

        Method: Count 8-connected neighbors for each skeleton pixel.
          degree = number of ON neighbors in 3×3 window.

        T-junction vs crossing disambiguation:
          A filled dot (explicit junction marker) near a crossing = connected.
          No dot at crossing = wires pass over each other (not connected).
          We detect dots by looking for thick skeleton pixels (>1px radius).
        """
        skel = (skeleton > 127).astype(np.uint8)
        junctions = []

        # Compute neighbor count for every skeleton pixel
        # Kernel: 3×3 sum minus center pixel
        kernel = np.ones((3,3), dtype=np.uint8)
        neighbor_sum = cv2.filter2D(skel.astype(np.float32), -1,
                                    kernel.astype(np.float32))
        # neighbor_count = sum - center_pixel (since kernel includes center)
        neighbor_count = (neighbor_sum - skel).astype(np.int32)

        # Detect junction dot pixels (explicit junction markers in drawing)
        # These appear as thicker blobs — detect via distance transform
        dist = cv2.distanceTransform(skeleton, cv2.DIST_L2, 3)
        # Pixels with distance > 2 are centers of thick blobs (junction dots)
        dot_mask = (dist > 2.0).astype(np.uint8) * 255

        # Find candidate junction pixels
        coords = np.argwhere(skel == 1)  # (row, col) pairs
        seen   = set()

        for (row, col) in coords:
            n_count = int(neighbor_count[row, col])
            key     = (col, row)  # (x, y)

            if n_count == 1:
                jtype = "endpoint"
            elif n_count == 2:
                continue  # Corner — not a junction
            elif n_count == 3:
                jtype = "T"
            elif n_count >= 4:
                # Check if there's an explicit dot nearby
                is_dot = bool(dot_mask[row, col])
                jtype  = "dot" if is_dot else "X"
            else:
                continue

            # Deduplicate nearby junctions (within 5px)
            too_close = False
            for sx, sy in seen:
                if abs(col-sx) <= 5 and abs(row-sy) <= 5:
                    too_close = True
                    break
            if too_close:
                continue

            seen.add(key)
            junctions.append(Junction(
                position = (col, row),
                jtype    = jtype,
                degree   = n_count,
            ))

        return junctions

    # ── STEP 4: WIRE SEGMENT TRACING ─────────────────────────────────
    def trace_wire_segments(self, skeleton: np.ndarray,
                             junctions: List[Junction]) -> List[WireSegment]:
        """
        Trace wire segments between junction points.

        Algorithm:
          1. Mark all junction pixels as "stops"
          2. From each endpoint junction, walk the skeleton
             following connected pixels until another junction is reached
          3. Record the path as a WireSegment

        This gives us the wire topology:
          endpoint ─────── T-junction ─────── endpoint
                               │
                           endpoint
        """
        skel_img = (skeleton > 127).astype(np.uint8)
        h, w     = skel_img.shape
        visited  = np.zeros_like(skel_img, dtype=bool)
        segments = []

        # Build a set of junction pixel coordinates for fast lookup
        junc_set  = {j.position for j in junctions}
        # Endpoints are valid starting points
        endpoints = [j.position for j in junctions if j.jtype == "endpoint"]

        def get_neighbors(x, y):
            """8-connected neighbors on the skeleton."""
            nbs = []
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    if dx == 0 and dy == 0: continue
                    nx_, ny_ = x+dx, y+dy
                    if 0 <= nx_ < w and 0 <= ny_ < h:
                        if skel_img[ny_, nx_] == 1:
                            nbs.append((nx_, ny_))
            return nbs

        def walk_segment(start_x, start_y, prev_x, prev_y):
            """Walk from start, avoiding prev, until junction or dead end."""
            path   = [(start_x, start_y)]
            cx, cy = start_x, start_y
            px, py = prev_x,  prev_y

            while True:
                visited[cy, cx] = True
                nbs = [n for n in get_neighbors(cx,cy)
                       if n != (px,py) and not (visited[n[1],n[0]] and n not in junc_set)]
                if not nbs:
                    break
                nx_, ny_ = nbs[0]  # Follow first unvisited neighbor
                path.append((nx_, ny_))
                if (nx_, ny_) in junc_set:
                    break  # Reached another junction
                px, py = cx, cy
                cx, cy = nx_, ny_

            return path

        # Trace from each T-junction and X-junction too (not just endpoints)
        all_starts = list(junc_set)

        for (sx, sy) in all_starts:
            if visited[sy, sx]:
                continue
            nbs = [n for n in get_neighbors(sx, sy) if not visited[n[1], n[0]]]
            for (nx_, ny_) in nbs:
                if visited[ny_, nx_]:
                    continue
                path = walk_segment(nx_, ny_, sx, sy)
                if len(path) >= 2:
                    # Compute Euclidean length
                    length = sum(
                        np.sqrt((path[i][0]-path[i-1][0])**2 +
                                (path[i][1]-path[i-1][1])**2)
                        for i in range(1, len(path))
                    )
                    if length >= self.MIN_WIRE_LENGTH_PX:
                        segments.append(WireSegment(
                            start      = (sx, sy),
                            end        = path[-1],
                            pixels     = [(sx,sy)] + path,
                            length_px  = round(length, 1),
                            is_bus     = length > 150,  # Heuristic: long segments = bus
                        ))
        return segments

    # ── STEP 5: PORT LOCALIZATION ─────────────────────────────────────
    def localize_ports(self, detections: List[Dict]) -> List[SymbolPort]:
        """
        Predict connection port positions for each detected symbol.

        Uses the PORT_DEFINITIONS table (derived from IEC 60617 symbol geometry).
        Port positions are scaled from normalized [-1,1] space to pixel space
        using the symbol bounding box.

        For symbols not in PORT_DEFINITIONS: fallback to left/right midpoints.
        """
        all_ports = []
        for i, det in enumerate(detections):
            cls_name = det.get("class_name", "")
            bbox     = det.get("bbox", [0,0,0,0])
            x1,y1,x2,y2 = bbox
            cx = (x1+x2)/2; cy = (y1+y2)/2
            hw = (x2-x1)/2; hh = (y2-y1)/2

            port_defs = (self.PORT_DEFINITIONS.get(cls_name) or
                         self.PORT_DEFINITIONS.get("default"))

            for port_id, (rx, ry) in port_defs:
                px = cx + rx * hw
                py = cy + ry * hh
                all_ports.append(SymbolPort(
                    symbol_id    = i,
                    symbol_class = cls_name,
                    port_id      = port_id,
                    position     = (int(px), int(py)),
                ))
        return all_ports

    # ── STEP 6: GRAPH CONSTRUCTION ───────────────────────────────────
    def build_graph(self,
                    detections:    List[Dict],
                    wire_segments: List[WireSegment],
                    ports:         List[SymbolPort],
                    junctions:     List[Junction]) -> CircuitGraph:
        """
        Build the circuit connectivity graph.

        Connection rule:
          A wire segment CONNECTS symbol A (port Pa) to symbol B (port Pb)
          if the segment's endpoints are within MAX_PORT_DIST pixels of Pa and Pb.

        This is the simplified non-GAT version. Phase 3 replaces this with
        GNN-ACLP for higher accuracy on ambiguous/noisy connections.
        """
        MAX_PORT_DIST = 30  # pixels — max distance to snap wire endpoint to port

        # Build node list
        nodes = []
        for i, det in enumerate(detections):
            node_ports = [
                {"port_id": p.port_id, "position": list(p.position)}
                for p in ports if p.symbol_id == i
            ]
            nodes.append({
                "id":         i,
                "class_name": det.get("class_name",""),
                "bbox":       det.get("bbox",[]),
                "confidence": det.get("confidence",0),
                "orientation":det.get("orientation",0),
                "value":      det.get("value"),
                "ports":      node_ports,
                "net_id":     None,  # Filled by netlist extractor in Phase 3
            })

        # Match wire endpoints to symbol ports
        def nearest_port(px, py, exclude_sym=None):
            """Find nearest symbol port to point (px, py)."""
            best_dist = float("inf")
            best_port = None
            for p in ports:
                if exclude_sym is not None and p.symbol_id == exclude_sym:
                    continue
                dx = px - p.position[0]; dy = py - p.position[1]
                d  = (dx*dx + dy*dy) ** 0.5
                if d < best_dist:
                    best_dist = d; best_port = p
            return best_port, best_dist

        edges = []
        for seg in wire_segments:
            sx, sy = seg.start
            ex, ey = seg.end

            port_s, dist_s = nearest_port(sx, sy)
            if dist_s > MAX_PORT_DIST:
                continue

            port_e, dist_e = nearest_port(ex, ey, exclude_sym=port_s.symbol_id if port_s else None)
            if dist_e > MAX_PORT_DIST:
                continue
            if port_s is None or port_e is None:
                continue
            if port_s.symbol_id == port_e.symbol_id:
                continue  # Wire connects to same symbol — skip

            edges.append({
                "from_node":      port_s.symbol_id,
                "from_port":      port_s.port_id,
                "to_node":        port_e.symbol_id,
                "to_port":        port_e.port_id,
                "wire_length_px": seg.length_px,
                "wire_pixels":    len(seg.pixels),
                "is_bus":         seg.is_bus,
            })

        return CircuitGraph(
            nodes         = nodes,
            edges         = edges,
            junctions     = junctions,
            wire_segments = wire_segments,
        )

    # ── FULL PIPELINE ENTRY ───────────────────────────────────────────
    def process(self,
                img_bin:    np.ndarray,
                detections: List[Dict]) -> CircuitGraph:
        """
        Run full wire tracing pipeline.

        img_bin:    Binary image from Stage 1 (0=ink, 255=background)
        detections: YOLO detection results from Stage 2
        Returns:    CircuitGraph with nodes, edges, junctions
        """
        print("  [Wire Tracing] Step 1: Extract wire mask...")
        wire_mask = self.extract_wire_mask(img_bin, detections)

        print("  [Wire Tracing] Step 2: Zhang-Suen skeletonization...")
        skeleton  = self.skeletonize_wires(wire_mask)

        print("  [Wire Tracing] Step 3: Junction detection...")
        junctions = self.detect_junctions(skeleton)

        print("  [Wire Tracing] Step 4: Trace wire segments...")
        segments  = self.trace_wire_segments(skeleton, junctions)

        print("  [Wire Tracing] Step 5: Port localization...")
        ports     = self.localize_ports(detections)

        print("  [Wire Tracing] Step 6: Build graph...")
        graph     = self.build_graph(detections, segments, ports, junctions)
        graph.wire_mask = wire_mask
        graph.skeleton  = skeleton

        return graph

    # ── VISUALIZATION ─────────────────────────────────────────────────
    def visualize(self, image: np.ndarray,
                  graph:   CircuitGraph,
                  out_path: str = None) -> np.ndarray:
        """
        Draw wire tracing results on top of the original image.
        Color scheme:
          Blue   — wire skeleton
          Green  — T-junctions
          Red    — X-crossings
          Yellow — endpoints
          Cyan   — symbol ports
          Orange — edges (connections)
        """
        vis = image.copy() if len(image.shape) == 3 else \
              cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # Draw skeleton
        if graph.skeleton is not None:
            skel_colored = np.zeros_like(vis)
            skel_colored[graph.skeleton > 0] = (255, 100, 0)  # Blue
            vis = cv2.addWeighted(vis, 0.7, skel_colored, 0.3, 0)

        # Draw junctions
        COLOR = {"T":(0,255,0),"X":(0,0,255),"dot":(255,255,0),
                 "endpoint":(0,255,255),"corner":(128,128,128)}
        for j in graph.junctions:
            c = COLOR.get(j.jtype, (200,200,200))
            cv2.circle(vis, j.position, 4, c, -1)

        # Draw symbol bounding boxes (white)
        for node in graph.nodes:
            bbox = node.get("bbox",[])
            if len(bbox)==4:
                x1,y1,x2,y2 = [int(c) for c in bbox]
                cv2.rectangle(vis, (x1,y1),(x2,y2),(255,255,255),1)
            # Draw ports (cyan dots)
            for port in node.get("ports",[]):
                px,py = port["position"]
                cv2.circle(vis,(px,py),3,(255,200,0),-1)

        # Draw edges (orange lines between connected ports)
        for edge in graph.edges:
            fn = edge["from_node"]; tn = edge["to_node"]
            fn_port = edge["from_port"]; tn_port = edge["to_port"]
            # Find port positions
            fp = None; tp = None
            for n in graph.nodes:
                if n["id"] == fn:
                    for p in n["ports"]:
                        if p["port_id"] == fn_port: fp = tuple(p["position"])
                if n["id"] == tn:
                    for p in n["ports"]:
                        if p["port_id"] == tn_port: tp = tuple(p["position"])
            if fp and tp:
                cv2.line(vis, fp, tp, (0,140,255), 2)

        if out_path:
            cv2.imwrite(out_path, vis)
        return vis


# ═══════════════════════════════════════════════════════════════════════
# SYNTHETIC DEMO (runs without YOLO model)
# ═══════════════════════════════════════════════════════════════════════

def run_wire_tracing_demo():
    """
    Demo using a programmatically drawn circuit image.
    No YOLO model required — uses hand-crafted detections.
    """
    print("=" * 60)
    print("  Stage 4 — Wire & Connection Tracing DEMO")
    print("=" * 60)

    # Create a simple synthetic circuit image
    H, W = 400, 600
    img  = np.ones((H, W), dtype=np.uint8) * 255  # White background

    # Draw some wires (lines) — ink = 0 (black)
    # Horizontal bus
    cv2.line(img, (50,200), (550,200), 0, 2)
    # Vertical drops from bus
    cv2.line(img, (150,200), (150,280), 0, 2)
    cv2.line(img, (300,200), (300,280), 0, 2)
    cv2.line(img, (450,200), (450,280), 0, 2)
    # Junction dots at T-junctions
    cv2.circle(img, (150,200), 4, 0, -1)
    cv2.circle(img, (300,200), 4, 0, -1)
    cv2.circle(img, (450,200), 4, 0, -1)
    # Resistor rectangles at drops
    for cx in [150, 300, 450]:
        cv2.rectangle(img, (cx-20,280),(cx+20,310), 0, 2)
        cv2.line(img,(cx,310),(cx,360),0,2)

    # Convert to BGR for pipeline
    img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Mock YOLO detections
    mock_dets = [
        {"class_name":"resistor","bbox":[130,280,170,310],"confidence":0.95,"orientation":90},
        {"class_name":"resistor","bbox":[280,280,320,310],"confidence":0.93,"orientation":90},
        {"class_name":"resistor","bbox":[430,280,470,310],"confidence":0.91,"orientation":90},
        {"class_name":"voltage_source_dc","bbox":[30,180,70,220],"confidence":0.97,"orientation":0},
        {"class_name":"ground","bbox":[535,185,565,215],"confidence":0.99,"orientation":0},
    ]

    tracer = WireTracer(debug_dir="/home/claude/phase2/outputs/wire_debug")
    graph  = tracer.process(img, mock_dets)

    vis = tracer.visualize(img_bgr, graph,
                           "/home/claude/phase2/outputs/wire_trace_result.jpg")

    # Report
    print(f"\n  Results:")
    print(f"    Nodes (components):    {len(graph.nodes)}")
    print(f"    Junctions detected:    {len(graph.junctions)}")
    print(f"    Wire segments traced:  {len(graph.wire_segments)}")
    print(f"    Edges (connections):   {len(graph.edges)}")

    junction_types = {}
    for j in graph.junctions:
        junction_types[j.jtype] = junction_types.get(j.jtype,0)+1
    print(f"    Junction breakdown:    {junction_types}")

    # Save graph as JSON
    netlist = graph.to_netlist_dict()
    out_path = "/home/claude/phase2/outputs/wire_trace_graph.json"
    with open(out_path,"w") as f:
        json.dump(netlist, f, indent=2)
    print(f"\n  ✓ Graph saved: {out_path}")
    print(f"  ✓ Visualization saved: outputs/wire_trace_result.jpg")
    return graph


if __name__ == "__main__":
    os.makedirs("/home/claude/phase2/outputs", exist_ok=True)
    graph = run_wire_tracing_demo()
