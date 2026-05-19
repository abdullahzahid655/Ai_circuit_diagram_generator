"""
Phase 3 — Synthetic Circuit Graph Dataset Generator
AI Circuit One-Line Diagram Generator

Generates training data for the GNN models WITHOUT needing YOLO weights.
Creates realistic circuit graphs with ground-truth netlist connections.

Each sample contains:
  - Node features  (component class embedding + electrical parameters)
  - Edge index     (ground-truth connections between components)
  - Edge labels    (1 = connected, 0 = not connected — for link prediction)
  - Netlist JSON   (ground-truth for loss calculation)

Topology patterns covered:
  Series chain, parallel bank, star (bus), H-bridge, ladder network,
  motor branch circuit, RC filter, transformer distribution, mixed hybrid
"""

import os, json, math, random, copy
import numpy as np
import networkx as nx
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from pathlib import Path

random.seed(42)
np.random.seed(42)

# ── Class taxonomy (must match Phase 1/2 exactly) ─────────────────────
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
CLS2ID = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)

# ── Electrical parameter ranges per class ─────────────────────────────
PARAM_RANGES = {
    "resistor":          {"value": (1e0, 1e7),  "unit": "Ω",  "voltage": (5,  480)},
    "capacitor":         {"value": (1e-12,1e-2), "unit": "F",  "voltage": (5,  1000)},
    "capacitor_polarized":{"value":(1e-6,1e-2),  "unit": "F",  "voltage": (5,  450)},
    "inductor":          {"value": (1e-9, 1e0),  "unit": "H",  "voltage": (5,  480)},
    "transformer":       {"value": (1.0, 10.0),  "unit": "kVA","voltage": (120,13800)},
    "diode":             {"value": (0.7, 1.2),   "unit": "V",  "voltage": (50, 1000)},
    "led":               {"value": (0.02,0.02),  "unit": "A",  "voltage": (5,  48)},
    "bjt_npn":           {"value": (100, 400),   "unit": "β",  "voltage": (5,  60)},
    "mosfet_n":          {"value": (1e-3,10.0),  "unit": "Ω",  "voltage": (12, 600)},
    "breaker":           {"value": (15,  6000),  "unit": "A",  "voltage": (120,15000)},
    "fuse":              {"value": (1,   800),   "unit": "A",  "voltage": (120,600)},
    "motor_ac":          {"value": (0.5, 500),   "unit": "HP", "voltage": (120,4160)},
    "voltage_source_dc": {"value": (1.5, 1000),  "unit": "V",  "voltage": (1.5,1000)},
    "voltage_source_ac": {"value": (12,  13800), "unit": "V",  "voltage": (12, 13800)},
    "battery":           {"value": (1.5, 48),    "unit": "V",  "voltage": (1.5,48)},
    "ground":            {"value": (0,   0),     "unit": "V",  "voltage": (0,  0)},
    "vcc":               {"value": (3.3, 48),    "unit": "V",  "voltage": (3.3,48)},
}

# ── Standard NEC breaker ratings (must snap to these) ─────────────────
STANDARD_BREAKER_A = [15,20,25,30,35,40,45,50,60,70,80,90,100,
                       110,125,150,175,200,225,250,300,350,400,
                       450,500,600,700,800,1000,1200]

# ── Circuit topology templates ────────────────────────────────────────
TOPOLOGY_TEMPLATES = {

    # Electronics domain
    "led_driver": {
        "domain": "electronics",
        "components": [
            ("voltage_source_dc", {"value": 5.0,  "unit": "V"}),
            ("resistor",          {"value": 150.0,"unit": "Ω"}),
            ("led",               {"value": 0.02, "unit": "A"}),
            ("ground",            {"value": 0.0,  "unit": "V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,0)],
        "net_names":   ["VCC","NET_001","NET_002","GND"],
    },

    "voltage_divider": {
        "domain": "electronics",
        "components": [
            ("voltage_source_dc",{"value":12.0,"unit":"V"}),
            ("resistor",         {"value":10e3,"unit":"Ω"}),
            ("resistor",         {"value":4.7e3,"unit":"Ω"}),
            ("ground",           {"value":0.0, "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,0)],
        "net_names":   ["VCC","NET_001","VOUT","GND"],
    },

    "bjt_switch": {
        "domain": "electronics",
        "components": [
            ("voltage_source_dc",{"value":12.0,"unit":"V"}),
            ("resistor",         {"value":1e3, "unit":"Ω"}),
            ("bjt_npn",          {"value":200, "unit":"β"}),
            ("resistor",         {"value":10e3,"unit":"Ω"}),
            ("voltage_source_dc",{"value":3.3, "unit":"V"}),
            ("ground",           {"value":0.0, "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,5),(3,2),(4,3),(5,0)],
        "net_names":   ["VCC","Vc","Ve","Vb","VIN","GND"],
    },

    "rc_filter": {
        "domain": "electronics",
        "components": [
            ("voltage_source_ac",{"value":120.0,"unit":"V"}),
            ("resistor",         {"value":1e3,  "unit":"Ω"}),
            ("capacitor",        {"value":100e-9,"unit":"F"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,0)],
        "net_names":   ["VIN","NET_001","VOUT","GND"],
    },

    "power_supply": {
        "domain": "electronics",
        "components": [
            ("voltage_source_ac", {"value":120.0,"unit":"V"}),
            ("fuse",              {"value":2.0,  "unit":"A"}),
            ("transformer",       {"value":1.0,  "unit":"kVA"}),
            ("diode",             {"value":0.7,  "unit":"V"}),
            ("capacitor_polarized",{"value":1e-3,"unit":"F"}),
            ("ground",            {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)],
        "net_names":   ["L1","FUSED","SEC","RECT","FILTERED","GND"],
    },

    "opamp_inverting": {
        "domain": "electronics",
        "components": [
            ("voltage_source_dc",{"value":15.0, "unit":"V"}),
            ("voltage_source_dc",{"value":-15.0,"unit":"V"}),
            ("resistor",         {"value":10e3, "unit":"Ω"}),
            ("opamp",            {"value":1e6,  "unit":"β"}),
            ("resistor",         {"value":100e3,"unit":"Ω"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,3),(1,3),(2,3),(3,4),(4,5),(5,0)],
        "net_names":   ["VCC","VEE","VIN","VINV","VOUT","GND"],
    },

    # Power domain
    "motor_branch_circuit": {
        "domain": "power",
        "components": [
            ("voltage_source_ac",{"value":480.0,"unit":"V"}),
            ("breaker",          {"value":25.0, "unit":"A"}),
            ("fuse",             {"value":40.0, "unit":"A"}),
            ("contactor",        {"value":20.0, "unit":"A"}),
            ("overload_relay",   {"value":18.0, "unit":"A"}),
            ("motor_ac",         {"value":5.0,  "unit":"HP"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,0)],
        "net_names":   ["L1","L1_FUSED","L1_PROT","L1_CTR","L1_OL","L1_MTR","GND"],
    },

    "transformer_distribution": {
        "domain": "power",
        "components": [
            ("voltage_source_ac",      {"value":13800.0,"unit":"V"}),
            ("disconnect_switch",      {"value":100.0,  "unit":"A"}),
            ("transformer_distribution",{"value":250.0, "unit":"kVA"}),
            ("breaker",                {"value":400.0,  "unit":"A"}),
            ("busbar",                 {"value":400.0,  "unit":"A"}),
            ("ground",                 {"value":0.0,    "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)],
        "net_names":   ["MV_BUS","MV_DISC","LV_SEC","MAIN_BRK","LV_BUS","GND"],
    },

    "panel_with_branches": {
        "domain": "power",
        "components": [
            ("voltage_source_ac",{"value":240.0,"unit":"V"}),
            ("breaker",          {"value":200.0,"unit":"A"}),
            ("busbar",           {"value":200.0,"unit":"A"}),
            ("breaker",          {"value":20.0, "unit":"A"}),
            ("breaker",          {"value":20.0, "unit":"A"}),
            ("breaker",          {"value":15.0, "unit":"A"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(2,4),(2,5),(3,6),(4,6),(5,6),(6,0)],
        "net_names":   ["UTILITY","MAIN","BUS","BR1","BR2","BR3","GND"],
    },

    "plc_control_panel": {
        "domain": "power",
        "components": [
            ("voltage_source_ac",{"value":120.0,"unit":"V"}),
            ("breaker",          {"value":15.0, "unit":"A"}),
            ("plc",              {"value":5.0,  "unit":"A"}),
            ("contactor",        {"value":10.0, "unit":"A"}),
            ("motor_ac",         {"value":2.0,  "unit":"HP"}),
            ("overload_relay",   {"value":6.0,  "unit":"A"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,5),(5,4),(4,6),(6,0)],
        "net_names":   ["L1","L1_PROT","CTRL","L1_OUT","MTR_T1","OL_OUT","GND"],
    },

    # Hybrid
    "vfd_motor_drive": {
        "domain": "hybrid",
        "components": [
            ("voltage_source_ac",{"value":480.0,"unit":"V"}),
            ("breaker",          {"value":60.0, "unit":"A"}),
            ("disconnect_switch",{"value":60.0, "unit":"A"}),
            ("vfd",              {"value":25.0, "unit":"HP"}),
            ("motor_ac",         {"value":25.0, "unit":"HP"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,4),(4,5),(5,0)],
        "net_names":   ["L1","L1_BRK","L1_DISC","VFD_OUT","MTR_T1","GND"],
    },

    "embedded_power_circuit": {
        "domain": "hybrid",
        "components": [
            ("battery",          {"value":12.0, "unit":"V"}),
            ("fuse",             {"value":5.0,  "unit":"A"}),
            ("ldo_regulator",    {"value":5.0,  "unit":"V"}),
            ("capacitor_polarized",{"value":100e-6,"unit":"F"}),
            ("resistor",         {"value":10e3, "unit":"Ω"}),
            ("led",              {"value":0.02, "unit":"A"}),
            ("ground",           {"value":0.0,  "unit":"V"}),
        ],
        "connections": [(0,1),(1,2),(2,3),(3,6),(2,4),(4,5),(5,6),(6,0)],
        "net_names":   ["VBAT","VBAT_F","V5","V5_BULK","NET_001","NET_002","GND"],
    },
}


# ═══════════════════════════════════════════════════════════════════════
# NODE FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════

FEATURE_DIM = 80  # Total node feature vector size

def get_node_features(cls_name: str, params: Dict) -> np.ndarray:
    """
    Build a fixed-size node feature vector for a component.

    Feature vector layout (80 dims):
      [0:82]  One-hot class encoding           (82 dims)
      [82]    Log10(value) normalized           (1 dim)
      [83]    Log10(voltage) normalized         (1 dim)
      [84]    Domain indicator (0=elec, 1=pwr)  (1 dim)
      [85]    Is source (1) or load (0)         (1 dim)
      [86]    Is protective device              (1 dim)
      [87]    Num ports (normalized 0-1)        (1 dim)
      [88:96] Position placeholder (8 dims)    (8 dims) — filled by pipeline
    """
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)

    # One-hot class — truncated to FEATURE_DIM if > classes
    cid = CLS2ID.get(cls_name, 0)
    feat[min(cid, FEATURE_DIM-1)] = 1.0

    # Normalized log value
    val = params.get("value", 1.0)
    if val and val > 0:
        feat[min(82, FEATURE_DIM-1)] = np.clip(math.log10(abs(val)+1e-12)/12, -1, 1)

    # Normalized log voltage
    volt = params.get("voltage", params.get("value", 5.0))
    if volt and abs(volt) > 0:
        feat[min(83, FEATURE_DIM-1)] = np.clip(math.log10(abs(volt)+1e-12)/5, 0, 1)

    # Domain
    POWER_CLASSES = {"breaker","breaker_3pole","fuse","fuse_cartridge","contactor",
                     "relay","motor_ac","motor_dc","generator","transformer_distribution",
                     "busbar","busbar_3phase","vfd","plc","disconnect_switch","gfci"}
    feat[min(84, FEATURE_DIM-1)] = 1.0 if cls_name in POWER_CLASSES else 0.0

    # Is source
    SOURCE_CLASSES = {"voltage_source_dc","voltage_source_ac","battery","vcc",
                      "current_source_dc","current_source_ac","generator"}
    feat[min(85, FEATURE_DIM-1)] = 1.0 if cls_name in SOURCE_CLASSES else 0.0

    # Is protective
    PROT_CLASSES = {"breaker","breaker_3pole","fuse","fuse_cartridge","gfci",
                    "surge_arrester","tvs_diode","overload_relay","relay"}
    feat[min(86, FEATURE_DIM-1)] = 1.0 if cls_name in PROT_CLASSES else 0.0

    # Num ports (normalized: max 6 ports)
    PORT_COUNT = {
        "bjt_npn":3,"bjt_pnp":3,"mosfet_n":3,"mosfet_p":3,
        "opamp":5,"transformer":4,"transformer_3phase":6,
        "breaker_3pole":6,"busbar_3phase":6,"relay":5,
        "contactor":3,"switch_spdt":3,"resistor_variable":3,
    }
    nports = PORT_COUNT.get(cls_name, 2)
    feat[min(87, FEATURE_DIM-1)] = nports / 6.0

    return feat


# ═══════════════════════════════════════════════════════════════════════
# CIRCUIT GRAPH DATA STRUCTURE
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class CircuitGraphData:
    """
    A single circuit graph training sample.
    Format is framework-agnostic — works with PyTorch Geometric,
    DGL, or pure NumPy for inference.
    """
    # Core graph data
    node_features:   np.ndarray       # Shape: [N, FEATURE_DIM]
    edge_index:      np.ndarray       # Shape: [2, E] — positive edges (connected)
    neg_edge_index:  np.ndarray       # Shape: [2, E_neg] — negative edges (not connected)
    edge_labels:     np.ndarray       # Shape: [E+E_neg] — 1=connected, 0=not connected

    # Metadata
    node_classes:    List[str]        # Class name for each node
    node_params:     List[Dict]       # Electrical parameters per node
    net_names:       List[str]        # Net name per node
    domain:          str              # "electronics" | "power" | "hybrid"
    template_name:   str              # Which topology template was used
    num_nodes:       int
    num_edges:       int

    # Ground-truth netlist (for loss + evaluation)
    netlist:         Dict             # JSON netlist dict

    def to_dict(self) -> Dict:
        """Serialize to JSON-compatible dict."""
        return {
            "node_features":  self.node_features.tolist(),
            "edge_index":     self.edge_index.tolist(),
            "neg_edge_index": self.neg_edge_index.tolist(),
            "edge_labels":    self.edge_labels.tolist(),
            "node_classes":   self.node_classes,
            "node_params":    self.node_params,
            "net_names":      self.net_names,
            "domain":         self.domain,
            "template_name":  self.template_name,
            "num_nodes":      self.num_nodes,
            "num_edges":      self.num_edges,
            "netlist":        self.netlist,
            "feature_dim":    FEATURE_DIM,
            "num_classes":    NUM_CLASSES,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "CircuitGraphData":
        return cls(
            node_features  = np.array(d["node_features"], dtype=np.float32),
            edge_index     = np.array(d["edge_index"],    dtype=np.int64),
            neg_edge_index = np.array(d["neg_edge_index"],dtype=np.int64),
            edge_labels    = np.array(d["edge_labels"],   dtype=np.float32),
            node_classes   = d["node_classes"],
            node_params    = d["node_params"],
            net_names      = d["net_names"],
            domain         = d["domain"],
            template_name  = d["template_name"],
            num_nodes      = d["num_nodes"],
            num_edges      = d["num_edges"],
            netlist        = d["netlist"],
        )


# ═══════════════════════════════════════════════════════════════════════
# GRAPH GENERATOR
# ═══════════════════════════════════════════════════════════════════════

class CircuitGraphGenerator:
    """
    Generates synthetic circuit graph samples for GNN training.
    Produces both positive edges (true connections) and
    negative edges (sampled non-connections) for link prediction.
    """

    NEG_RATIO = 3  # Negative samples per positive edge

    def __init__(self, noise_prob: float = 0.05):
        """
        noise_prob: probability of adding noise (missing/extra edge) to
                    simulate imperfect Phase 2 detection output.
        """
        self.noise_prob = noise_prob

    def generate_from_template(self, template_name: str,
                                add_noise: bool = False) -> CircuitGraphData:
        """Generate one graph sample from a named template."""
        tmpl = TOPOLOGY_TEMPLATES[template_name]
        components = tmpl["components"]
        connections = tmpl["connections"]
        net_names   = tmpl.get("net_names", [f"NET_{i}" for i in range(len(components))])

        N = len(components)
        node_classes = [c[0] for c in components]
        node_params  = []
        node_feats   = []

        for cls_name, params in components:
            # Randomize values slightly (±20%) for diversity
            p = dict(params)
            if "value" in p and p["value"] != 0:
                p["value"] *= random.uniform(0.8, 1.2)
            node_params.append(p)
            node_feats.append(get_node_features(cls_name, p))

        node_features = np.stack(node_feats)  # [N, FEATURE_DIM]

        # Build positive edge set (bidirectional)
        pos_edges = set()
        for u, v in connections:
            pos_edges.add((u, v))
            pos_edges.add((v, u))

        # Optionally add noise
        if add_noise and random.random() < self.noise_prob:
            # Randomly drop one edge (simulates missed wire detection)
            if len(connections) > 1:
                drop = random.choice(connections)
                pos_edges.discard((drop[0], drop[1]))
                pos_edges.discard((drop[1], drop[0]))

        # Negative edge sampling — pairs NOT in pos_edges
        all_pairs = set()
        for i in range(N):
            for j in range(N):
                if i != j:
                    all_pairs.add((i, j))
        neg_candidates = list(all_pairs - pos_edges)
        random.shuffle(neg_candidates)
        n_neg = min(len(pos_edges) * self.NEG_RATIO, len(neg_candidates))
        neg_edges = neg_candidates[:n_neg]

        # Stack edges
        pos_list = list(pos_edges)
        if not pos_list:
            pos_list = [(0, 1)]

        edge_index     = np.array(pos_list, dtype=np.int64).T      # [2, E_pos]
        neg_edge_index = np.array(neg_edges, dtype=np.int64).T if neg_edges \
                         else np.zeros((2, 0), dtype=np.int64)     # [2, E_neg]
        edge_labels    = np.concatenate([
            np.ones(edge_index.shape[1],     dtype=np.float32),
            np.zeros(neg_edge_index.shape[1],dtype=np.float32),
        ])

        # Build netlist dict
        netlist = self._build_netlist(node_classes, node_params,
                                       connections, net_names, tmpl["domain"])

        return CircuitGraphData(
            node_features  = node_features,
            edge_index     = edge_index,
            neg_edge_index = neg_edge_index,
            edge_labels    = edge_labels,
            node_classes   = node_classes,
            node_params    = node_params,
            net_names      = net_names,
            domain         = tmpl["domain"],
            template_name  = template_name,
            num_nodes      = N,
            num_edges      = len(pos_list),
            netlist        = netlist,
        )

    def generate_random(self, n_nodes: int = None,
                         domain: str = "electronics") -> CircuitGraphData:
        """
        Generate a random circuit graph with realistic topology.
        Uses Barabási-Albert preferential attachment for realistic
        scale-free topology (matches real circuit structure).
        """
        n = n_nodes or random.randint(4, 12)

        # Domain-appropriate component pools
        ELEC_POOL = ["resistor","capacitor","inductor","diode","led",
                     "bjt_npn","mosfet_n","opamp","voltage_source_dc",
                     "battery","ground","vcc","switch_spst","capacitor_polarized"]
        POWER_POOL= ["breaker","fuse","contactor","motor_ac","busbar",
                     "voltage_source_ac","ground","overload_relay","vfd",
                     "transformer","disconnect_switch"]
        HYBRID_POOL = ELEC_POOL[:8] + POWER_POOL[:6]

        pool = {"electronics":ELEC_POOL,"power":POWER_POOL}.get(domain, HYBRID_POOL)

        # Ensure at least one source and one ground
        node_classes = []
        sources = [c for c in pool if c in
                   ("voltage_source_dc","voltage_source_ac","battery","vcc")]
        if sources:
            node_classes.append(random.choice(sources))
        node_classes.append("ground")
        while len(node_classes) < n:
            node_classes.append(random.choice(pool))
        random.shuffle(node_classes)

        node_params = []
        node_feats  = []
        for cls_name in node_classes:
            rng = PARAM_RANGES.get(cls_name, {"value":(1,1000),"voltage":(5,480)})
            val = random.uniform(*rng["value"])
            volt= random.uniform(*rng["voltage"])
            p   = {"value": val, "voltage": volt, "unit": rng.get("unit","?")}
            node_params.append(p)
            node_feats.append(get_node_features(cls_name, p))

        node_features = np.stack(node_feats)

        # Barabási-Albert graph for realistic scale-free topology
        # Then ensure connectivity (no isolated nodes)
        G = nx.barabasi_albert_graph(n, m=min(2, n-1), seed=random.randint(0,9999))
        connections = list(G.edges())

        # Ensure at least one path from source to ground
        src_idx = next((i for i,c in enumerate(node_classes)
                        if c in ("voltage_source_dc","voltage_source_ac","battery","vcc")), 0)
        gnd_idx = next((i for i,c in enumerate(node_classes)
                        if c == "ground"), n-1)

        if not nx.has_path(G, src_idx, gnd_idx):
            connections.append((src_idx, gnd_idx))

        net_names = [f"NET_{i:03d}" for i in range(n)]

        pos_edges = set()
        for u,v in connections:
            pos_edges.add((u,v)); pos_edges.add((v,u))

        all_pairs = {(i,j) for i in range(n) for j in range(n) if i!=j}
        neg_candidates = list(all_pairs - pos_edges)
        random.shuffle(neg_candidates)
        neg_edges = neg_candidates[:len(pos_edges)*self.NEG_RATIO]

        edge_index     = np.array(list(pos_edges), dtype=np.int64).T
        neg_edge_index = np.array(neg_edges,       dtype=np.int64).T \
                         if neg_edges else np.zeros((2,0),dtype=np.int64)
        edge_labels    = np.concatenate([
            np.ones(edge_index.shape[1],     dtype=np.float32),
            np.zeros(neg_edge_index.shape[1],dtype=np.float32),
        ])

        netlist = self._build_netlist(node_classes, node_params,
                                       connections, net_names, domain)

        return CircuitGraphData(
            node_features=node_features, edge_index=edge_index,
            neg_edge_index=neg_edge_index, edge_labels=edge_labels,
            node_classes=node_classes, node_params=node_params,
            net_names=net_names, domain=domain,
            template_name="random_barabasi_albert",
            num_nodes=n, num_edges=edge_index.shape[1],
            netlist=netlist,
        )

    def _build_netlist(self, node_classes: List[str],
                        node_params: List[Dict],
                        connections: List[Tuple],
                        net_names: List[str],
                        domain: str) -> Dict:
        """Build ground-truth netlist dict from graph components."""
        nodes = []
        for i, (cls_name, params) in enumerate(zip(node_classes, node_params)):
            nodes.append({
                "id":         i,
                "class_name": cls_name,
                "net_id":     net_names[i] if i < len(net_names) else f"NET_{i}",
                "parameters": params,
            })

        edges = []
        for idx, (u, v) in enumerate(connections):
            edges.append({
                "net_id":   f"NET_{idx:03d}",
                "from_node": u,
                "to_node":   v,
                "from_class":node_classes[u],
                "to_class":  node_classes[v],
            })

        return {
            "domain":     domain,
            "num_nodes":  len(nodes),
            "num_edges":  len(edges),
            "nodes":      nodes,
            "connections":edges,
        }

    def generate_dataset(self, n_samples: int = 2000,
                          out_dir: str = None,
                          split: Tuple = (0.7, 0.2, 0.1)) -> Dict:
        """
        Generate full dataset for GNN training.
        Returns stats dict. Saves JSON files if out_dir provided.
        """
        if out_dir:
            for s in ["train","val","test"]:
                os.makedirs(os.path.join(out_dir, s), exist_ok=True)

        templates = list(TOPOLOGY_TEMPLATES.keys())
        samples   = {"train":[], "val":[], "test":[]}
        stats     = {"train":0, "val":0, "test":0,
                     "domains":{"electronics":0,"power":0,"hybrid":0}}

        print(f"  Generating {n_samples} circuit graph samples...")

        for i in range(n_samples):
            # Determine split
            r = random.random()
            sp = "train" if r < split[0] else ("val" if r < split[0]+split[1] else "test")

            # Alternate between template-based and random graphs
            if i % 3 == 0 and templates:
                tmpl = templates[i % len(templates)]
                g = self.generate_from_template(tmpl, add_noise=(sp=="train"))
            else:
                domain = random.choice(["electronics","power","hybrid"])
                g = self.generate_random(domain=domain)

            stats[sp]               += 1
            stats["domains"][g.domain] = stats["domains"].get(g.domain,0)+1

            if out_dir:
                fname = f"graph_{i:06d}_{g.template_name[:12]}.json"
                fpath = os.path.join(out_dir, sp, fname)
                with open(fpath,"w") as f:
                    json.dump(g.to_dict(), f, separators=(",",":"))
            else:
                samples[sp].append(g)

            if (i+1) % 500 == 0:
                print(f"  [{i+1}/{n_samples}] generated...")

        total = sum(v for k,v in stats.items() if k in ("train","val","test"))
        stats["total"] = total
        print(f"  ✓ Done: {total} graphs  "
              f"train={stats['train']} val={stats['val']} test={stats['test']}")
        print(f"  Domains: {stats['domains']}")
        return stats


# ── Main demo ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs","graph_dataset")

    print("="*60)
    print("  Phase 3 — Circuit Graph Dataset Generator")
    print("="*60)
    print(f"  Templates: {len(TOPOLOGY_TEMPLATES)}")
    print(f"  Classes:   {NUM_CLASSES}")
    print(f"  Feat dim:  {FEATURE_DIM}")

    gen = CircuitGraphGenerator(noise_prob=0.05)

    # Demo: show a single template
    print("\n  Sample graph — motor_branch_circuit:")
    g = gen.generate_from_template("motor_branch_circuit")
    print(f"    Nodes:      {g.num_nodes}")
    print(f"    Pos edges:  {g.edge_index.shape[1]}")
    print(f"    Neg edges:  {g.neg_edge_index.shape[1]}")
    print(f"    Feat shape: {g.node_features.shape}")
    print(f"    Domain:     {g.domain}")
    print(f"    Classes:    {g.node_classes}")

    # Generate small dataset for testing
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    stats = gen.generate_dataset(n_samples=n, out_dir=OUT)

    # Save stats
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),"outputs"), exist_ok=True)
    spath = os.path.join(os.path.dirname(os.path.abspath(__file__)),"outputs","graph_dataset_stats.json")
    with open(spath,"w") as f:
        json.dump({**stats, "feature_dim":FEATURE_DIM,
                   "num_classes":NUM_CLASSES,
                   "templates":list(TOPOLOGY_TEMPLATES.keys())}, f, indent=2)
    print(f"\n  ✓ Stats saved: {spath}")
    print(f"  ✓ Dataset at:  {OUT}")
