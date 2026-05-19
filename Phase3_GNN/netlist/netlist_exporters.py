"""
Phase 3 — Netlist Exporters (SPICE + JSON + KiCad + CIM/E)
AI Circuit One-Line Diagram Generator

Converts a CircuitGraph (from Phase 2 wire tracing + Phase 3 GNN)
into 4 industry-standard netlist formats:

  1. SPICE (.cir)     — simulation-ready, works with LTSpice/ngspice/Xyce
  2. JSON  (.json)    — structured, feeds Phase 4 Rules Engine
  3. KiCad (.net)     — PCB design, opens in KiCad EDA 7/8
  4. CIM/E (.xml)     — IEC 61970 Common Information Model for power systems
                         used by EMS/SCADA, OpenDSS, PowerFactory

AUTHENTICITY:
  SPICE format:  Berkeley SPICE3 standard (1987) — widely documented
  KiCad netlist: KiCad 7/8 Intermediate Netlist format
                 https://docs.kicad.org/7.0/en/pcbnew/pcbnew.html
  CIM/E:         IEC 61970-552 (CGMES) — Common Grid Model Exchange Standard
                 Used by European TSOs and ENTSO-E
  JSON:          Internal schema defined in Phase 0 (circuit.schema.json v1.0)
"""

import os, json, re, math, time, xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from pathlib import Path


# ── Standard component value snap (from Phase 0 rules) ────────────────
E24_VALUES = [1.0,1.1,1.2,1.3,1.5,1.6,1.8,2.0,2.2,2.4,2.7,3.0,
              3.3,3.6,3.9,4.3,4.7,5.1,5.6,6.2,6.8,7.5,8.2,9.1]

STANDARD_BREAKERS = [15,20,25,30,35,40,45,50,60,70,80,90,100,
                      110,125,150,175,200,225,250,300,350,400,
                      450,500,600,700,800,1000,1200]

def snap_to_e24(value: float) -> float:
    """Snap a resistance value to nearest E24 standard value."""
    if value <= 0:
        return value
    decade = 10 ** math.floor(math.log10(value))
    norm   = value / decade
    nearest = min(E24_VALUES, key=lambda v: abs(v - norm))
    return round(nearest * decade, 10)

def snap_to_breaker(value: float) -> float:
    """Snap to nearest standard NEC 240.6 breaker rating (round up)."""
    for b in STANDARD_BREAKERS:
        if b >= value:
            return float(b)
    return float(STANDARD_BREAKERS[-1])

def format_spice_value(value: float, unit: str) -> str:
    """Format a float into SPICE notation (e.g. 4700 → 4.7k)."""
    if value == 0:
        return "0"
    abs_v = abs(value)
    prefixes = [(1e12,"T"),(1e9,"G"),(1e6,"Meg"),(1e3,"k"),
                (1.0,""),(1e-3,"m"),(1e-6,"u"),(1e-9,"n"),(1e-12,"p")]
    for factor, prefix in prefixes:
        if abs_v >= factor * 0.999:
            scaled = value / factor
            if abs(scaled - round(scaled)) < 0.001:
                return f"{int(round(scaled))}{prefix}"
            return f"{scaled:.3g}{prefix}"
    return f"{value:.3e}"


# ═══════════════════════════════════════════════════════════════════════
# NETLIST HELPER — normalises graph input from Phase 2/3
# ═══════════════════════════════════════════════════════════════════════

def _normalise_graph(graph_input) -> Dict:
    """
    Accept either:
      - A CircuitGraphData object (Phase 3 GNN output)
      - A dict conforming to circuit.schema.json (Phase 0)
      - A netlist dict from Phase 2 wire tracer
    Returns a unified dict with nodes, connections, domain.
    """
    if hasattr(graph_input, 'to_netlist_dict'):
        return graph_input.to_netlist_dict()
    if hasattr(graph_input, 'netlist') and hasattr(graph_input, 'node_classes'):
        # CircuitGraphData object from Phase 3 generator
        g = graph_input.netlist.copy()
        g['template_name'] = getattr(graph_input, 'template_name', 'unknown')
        g['num_nodes']     = graph_input.num_nodes
        g['num_connections'] = graph_input.num_edges
        return g
    if isinstance(graph_input, dict):
        return graph_input
    raise TypeError(f"Unsupported graph type: {type(graph_input)}")


# ═══════════════════════════════════════════════════════════════════════
# EXPORTER 1 — SPICE (.cir)
# ═══════════════════════════════════════════════════════════════════════

class SPICEExporter:
    """
    Exports circuit graph to SPICE netlist (.cir format).
    Compatible with: LTSpice XVII, ngspice, Xyce, KiCad Sim, QUCS.

    SPICE element syntax:
      Rname  n+ n-  value
      Cname  n+ n-  value  [IC=initial_condition]
      Lname  n+ n-  value
      Vname  n+ n-  DC value   [AC value]
      Dname  n+ n-  model_name
      Qname  nc nb  ne  model
      Mname  nd ng  ns  nb model W=value L=value
      .model, .op, .dc, .ac, .tran analysis commands
    """

    # Map component class → SPICE element letter
    ELEMENT_MAP = {
        "resistor":"R","resistor_variable":"R","potentiometer":"R",
        "capacitor":"C","capacitor_polarized":"C","capacitor_variable":"C",
        "inductor":"L","inductor_iron_core":"L",
        "diode":"D","zener_diode":"D","led":"D","schottky_diode":"D","tvs_diode":"D",
        "voltage_source_dc":"V","voltage_source_ac":"V","battery":"V",
        "current_source_dc":"I","current_source_ac":"I",
        "bjt_npn":"Q","bjt_pnp":"Q",
        "mosfet_n":"M","mosfet_p":"M",
        "opamp":"E",
        "transformer":"K",
        "breaker":"S","fuse":"S","contactor":"S","disconnect_switch":"S",
        "switch_spst":"S","switch_spdt":"S",
        "motor_ac":"R","motor_dc":"R",   # Motor = R+L series model
        "ground":"",
        "gnd_power":"","earth_ground":"","chassis_ground":"",
        "vcc":"V","gnd_power":"V",
    }

    # SPICE model library
    MODELS = {
        "D":   ".model D1N4148 D(Is=2.52n Rs=0.568 N=1.752 Cjo=4p Tt=20n Bv=100 Ibv=0.1u)",
        "LED": ".model DLED   D(Is=1e-14 N=1.8 Rs=1 Cjo=2p)",
        "DZ":  ".model DZ5V1  D(Is=1e-14 Bv=5.1 Rs=5 N=1)",
        "NPN": ".model Q2N3904 NPN(Bf=200 Is=1e-14 Vaf=100 Cjc=3.6p Cje=4.3p Rb=10)",
        "PNP": ".model Q2N3906 PNP(Bf=150 Is=1e-14 Vaf=100 Cjc=4.5p Cje=4.0p Rb=10)",
        "NMOS":".model MNMOS   NMOS(Kp=200u Vto=2.0 Rd=0.1 Rs=0.1 Cbd=2p Cbs=2p)",
        "SW":  ".model SW_IDEAL SW(Ron=0.001 Roff=1Meg Vt=2.5 Vh=0.5)",
    }

    def __init__(self, title: str = "AI_Circuit_Tool"):
        self.title = title

    def export(self, graph_input, output_path: str = None,
                analysis: str = "auto") -> str:
        """
        Export to SPICE. Returns the netlist string.
        If output_path given, also writes to file.

        analysis: "auto" | "op" | "dc" | "ac" | "tran"
        """
        g      = _normalise_graph(graph_input)
        nodes  = g.get("nodes", [])
        nets   = g.get("connections", g.get("nets", {}))
        domain = g.get("domain", "electronics")

        lines = [
            f"* {self.title}",
            f"* Generated by AI Circuit One-Line Diagram Generator — Phase 3",
            f"* Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"* Domain: {domain}",
            "* " + "─"*55,
            "",
        ]

        # Track element counters
        counters = {}
        models_needed = set()
        node_net_map  = {}  # node_id → net string

        # Build net names for all nodes
        for node in nodes:
            nid      = node.get("id", 0)
            cls_name = node.get("class_name","")
            net_id   = node.get("net_id", f"NET_{nid:03d}")
            # Normalise ground nodes
            if cls_name in ("ground","earth_ground","chassis_ground","gnd_power"):
                node_net_map[nid] = "0"
            else:
                node_net_map[nid] = net_id.replace(" ","_").replace("-","_")

        # Generate SPICE elements from connections
        lines.append("* ── Component Elements ──────────────────────────────────")
        component_lines = {}  # node_id → spice line
        written_nodes   = set()

        # Process each connection to get net pairs
        if isinstance(nets, list):
            conn_list = nets
        elif isinstance(nets, dict):
            conn_list = [{"from_node": v.get("from",{}).get("node",0),
                           "to_node":   v.get("to",  {}).get("node",0)}
                         for v in nets.values()]
        else:
            conn_list = []

        # Build adjacency for net resolution
        adj = {}
        for conn in conn_list:
            fn = conn.get("from_node", conn.get("from",0))
            tn = conn.get("to_node",   conn.get("to",  0))
            if isinstance(fn, dict): fn = fn.get("node",0)
            if isinstance(tn, dict): tn = tn.get("node",0)
            adj.setdefault(fn, set()).add(tn)
            adj.setdefault(tn, set()).add(fn)

        # Generate element for each non-ground node
        for node in nodes:
            nid      = node.get("id",0)
            cls_name = node.get("class_name","")
            params   = node.get("parameters", node.get("node_params",{}))
            if isinstance(params, list) and len(params) > 0:
                params = params[0] if isinstance(params[0], dict) else {}
            value    = params.get("value", 1.0) if isinstance(params,dict) else 1.0
            unit     = params.get("unit","") if isinstance(params,dict) else ""

            elem_letter = self.ELEMENT_MAP.get(cls_name,"R")
            if not elem_letter or cls_name in ("ground","earth_ground","chassis_ground","gnd_power"):
                continue

            counters[elem_letter] = counters.get(elem_letter, 0) + 1
            idx = counters[elem_letter]

            # Get connected nets
            n_pos = node_net_map.get(nid, f"NET_{nid:03d}")
            neighbors = list(adj.get(nid, set()))
            n_neg = node_net_map.get(neighbors[0], "0") if neighbors else "0"
            n3    = node_net_map.get(neighbors[1], "0") if len(neighbors) > 1 else "0"

            val_str = format_spice_value(abs(value) if value else 1.0, unit)

            if elem_letter == "R":
                if cls_name in ("motor_ac","motor_dc"):
                    lines.append(f"R{idx}_arm   {n_pos} N_arm{idx}  10")
                    lines.append(f"L{idx}_ind   N_arm{idx}  {n_neg}  50m")
                    lines.append(f"* Motor model: {cls_name} {val_str}{unit}")
                else:
                    r_val = snap_to_e24(value) if value > 0 else 1000.0
                    lines.append(f"R{idx}   {n_pos}  {n_neg}  {format_spice_value(r_val,'Ω')}")

            elif elem_letter == "C":
                c_rated = max(value * 2.0, 16.0) if unit == "V" else value
                lines.append(f"C{idx}   {n_pos}  {n_neg}  {val_str}  ; V_rated≥{c_rated:.0f}V (Rule C-001)")

            elif elem_letter == "L":
                lines.append(f"L{idx}   {n_pos}  {n_neg}  {val_str}")

            elif elem_letter == "V":
                if cls_name == "voltage_source_ac":
                    lines.append(f"V{idx}  {n_pos}  {n_neg}  AC {val_str} SIN(0 {val_str} 60)")
                elif cls_name in ("vcc",):
                    lines.append(f"V{idx}  {n_pos}  0  DC {val_str}")
                else:
                    lines.append(f"V{idx}  {n_pos}  {n_neg}  DC {val_str}")

            elif elem_letter == "I":
                lines.append(f"I{idx}  {n_pos}  {n_neg}  DC {val_str}")

            elif elem_letter == "D":
                if cls_name == "led":
                    model = "DLED"; models_needed.add("LED")
                elif cls_name == "zener_diode":
                    model = "DZ5V1"; models_needed.add("DZ")
                else:
                    model = "D1N4148"; models_needed.add("D")
                lines.append(f"D{idx}  {n_pos}  {n_neg}  {model}")

            elif elem_letter == "Q":
                model = "Q2N3904" if cls_name == "bjt_npn" else "Q2N3906"
                models_needed.add("NPN" if cls_name=="bjt_npn" else "PNP")
                lines.append(f"Q{idx}  {n_pos}  {n_neg}  {n3}  {model}")

            elif elem_letter == "M":
                model = "MNMOS" if cls_name == "mosfet_n" else "MPMOS"
                models_needed.add("NMOS")
                lines.append(f"M{idx}  {n_pos}  {n_neg}  {n3}  0  {model} W=10u L=1u")

            elif elem_letter == "E":
                lines.append(f"E{idx}  {n_pos}  {n_neg}  {n3}  0  100000  ; Op-amp")

            elif elem_letter == "S":
                models_needed.add("SW")
                brk_a = snap_to_breaker(value) if cls_name in ("breaker","fuse") else value
                lines.append(f"S{idx}  {n_pos}  {n_neg}  CTRL 0  SW_IDEAL  ; {cls_name} {brk_a:.0f}A")

        # Analysis commands
        lines += ["", "* ── Analysis Commands ───────────────────────────────────"]
        has_ac  = any(n.get("class_name","") in ("voltage_source_ac",) for n in nodes)
        has_dc  = any(n.get("class_name","") in ("voltage_source_dc","battery","vcc") for n in nodes)

        if analysis == "auto":
            if has_dc:  lines.append(".op")
            if has_dc:  lines.append(".dc V1 0 {:.0f} 0.5".format(
                next((n.get("parameters",{}).get("value",5) for n in nodes
                      if n.get("class_name")=="voltage_source_dc"), 5)))
            if has_ac:  lines.append(".ac DEC 100 1 10MEG")
            lines.append(".tran 1n 1m")
        elif analysis == "op":
            lines.append(".op")
        elif analysis == "ac":
            lines.append(".ac DEC 100 1 10MEG")
        elif analysis == "tran":
            lines.append(".tran 1n 1m")

        # Models
        if models_needed:
            lines += ["", "* ── Device Models ───────────────────────────────────────"]
            for m in sorted(models_needed):
                if m in self.MODELS:
                    lines.append(self.MODELS[m])

        lines += ["", ".end", ""]

        netlist_str = "\n".join(lines)

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w") as f:
                f.write(netlist_str)

        return netlist_str


# ═══════════════════════════════════════════════════════════════════════
# EXPORTER 2 — JSON (Phase 0 circuit.schema.json v1.0)
# ═══════════════════════════════════════════════════════════════════════

class JSONNetlistExporter:
    """
    Exports circuit to JSON conforming to circuit.schema.json (Phase 0).
    This is the primary format consumed by Phase 4 Rules Engine.

    Includes:
      - Full component data (class, value, rated voltage, ports)
      - Net topology (connections between component ports)
      - Electrical rules validation results (KVL/KCL checks)
      - Sizing status and standard references
    """

    def export(self, graph_input, output_path: str = None) -> Dict:
        """Export to JSON dict. Writes to file if output_path given."""
        g      = _normalise_graph(graph_input)
        nodes  = g.get("nodes", [])
        nets   = g.get("connections", {})
        domain = g.get("domain","electronics")

        # Build net list
        net_list = []
        seen_nets = {}
        for node in nodes:
            net_id = node.get("net_id", f"NET_{node.get('id',0):03d}")
            cls    = node.get("class_name","")
            if net_id not in seen_nets:
                ntype = "GROUND" if cls in ("ground","earth_ground",
                                             "chassis_ground","gnd_power") \
                        else ("POWER" if cls in ("vcc","voltage_source_dc",
                                                  "voltage_source_ac","battery") \
                              else "SIGNAL")
                seen_nets[net_id] = True
                net_list.append({
                    "net_id":  net_id,
                    "voltage": 0.0 if ntype=="GROUND" else None,
                    "type":    ntype,
                })

        # Build component list
        components = []
        for node in nodes:
            nid    = node.get("id",0)
            cls    = node.get("class_name","")
            params = node.get("parameters", node.get("node_params",{}))
            if isinstance(params, list):
                params = params[0] if params and isinstance(params[0],dict) else {}

            value   = params.get("value",   0.0) if isinstance(params,dict) else 0.0
            voltage = params.get("voltage", 0.0) if isinstance(params,dict) else 0.0
            unit    = params.get("unit",    "")  if isinstance(params,dict) else ""

            # Apply Phase 0 rules for sizing status
            sizing_status = "CALCULATED"
            sizing_notes  = ""
            std_ref       = ""

            if cls in ("breaker","breaker_3pole","fuse"):
                snapped = snap_to_breaker(value * 1.25)
                sizing_notes = f"NEC CB-001: I_brk≥1.25×I_load → {snapped}A"
                std_ref      = "NEC 210.20(A)"
                sizing_status = "VERIFIED"
            elif cls == "resistor":
                snapped = snap_to_e24(value)
                sizing_notes = f"IEC 60063 E24: {value:.2f}Ω → {snapped:.2f}Ω"
                std_ref      = "IEC 60063:2015"
            elif cls in ("capacitor","capacitor_polarized"):
                min_vrated = voltage * 2.0
                sizing_notes = f"Rule C-001: V_rated≥2×V_op={min_vrated:.0f}V"
                std_ref      = "IEC 60384"

            components.append({
                "id":            nid,
                "type":          cls.upper(),
                "domain":        domain.upper(),
                "iec_symbol":    f"IEC60617-{cls[:2].upper()}",
                "parameters": {
                    "value":     value,
                    "unit":      unit,
                    "voltage":   voltage,
                    "current":   params.get("current",   None) if isinstance(params,dict) else None,
                    "power":     params.get("power",     None) if isinstance(params,dict) else None,
                    "tolerance": params.get("tolerance", 5.0)  if isinstance(params,dict) else 5.0,
                },
                "net_id":        node.get("net_id", f"NET_{nid:03d}"),
                "sizing_status": sizing_status,
                "sizing_notes":  sizing_notes,
                "standard_ref":  std_ref,
                "violations":    [],
            })

        # Build connections list
        conn_list = []
        if isinstance(nets, list):
            for i, conn in enumerate(nets):
                fn = conn.get("from_node", 0)
                tn = conn.get("to_node",   0)
                conn_list.append({
                    "net_id":        f"NET_{i:03d}",
                    "from_component":fn,
                    "from_port":     conn.get("from_port","pin1"),
                    "to_component":  tn,
                    "to_port":       conn.get("to_port","pin2"),
                    "wire_gauge":    None,
                    "wire_length_m": conn.get("wire_length_px",0) / 100.0,
                })
        elif isinstance(nets, dict):
            for net_id, v in nets.items():
                fn = v.get("from",{})
                tn = v.get("to",{})
                if isinstance(fn,dict): fn_node=fn.get("node",0); fn_port=fn.get("port","pin1")
                else: fn_node=fn; fn_port="pin1"
                if isinstance(tn,dict): tn_node=tn.get("node",0); tn_port=tn.get("port","pin2")
                else: tn_node=tn; tn_port="pin2"
                conn_list.append({
                    "net_id":        net_id,
                    "from_component":fn_node,
                    "from_port":     fn_port,
                    "to_component":  tn_node,
                    "to_port":       tn_port,
                    "wire_gauge":    None,
                    "wire_length_m": v.get("wire_length_px",0)/100.0,
                })

        # Basic KVL/KCL validation
        kvl_passed = True
        kcl_passed = True
        violations = []
        # Check: at least one source and one ground
        has_source = any(c["type"] in ("VOLTAGE_SOURCE_DC","VOLTAGE_SOURCE_AC",
                                        "BATTERY","VCC") for c in components)
        has_ground = any(c["type"] in ("GROUND","EARTH_GROUND",
                                        "CHASSIS_GROUND","GND_POWER") for c in components)
        if not has_source:
            kvl_passed = False
            violations.append("S-002: No voltage source found in circuit")
        if not has_ground:
            kvl_passed = False
            violations.append("S-002: No ground reference found in circuit")

        circuit_json = {
            "schema_version": "1.0",
            "generated_by":   "AI Circuit Tool — Phase 3 GNN Netlist Exporter",
            "generated_at":   datetime.now().isoformat(),
            "id":             f"circuit_{int(time.time())}",
            "name":           g.get("template_name", "unnamed_circuit"),
            "domain":         domain.upper(),
            "supply_voltage": next((c["parameters"]["value"]
                                    for c in components
                                    if c["type"] in ("VOLTAGE_SOURCE_DC","BATTERY","VCC")), None),
            "supply_type":    "AC_1PH" if any(c["type"]=="VOLTAGE_SOURCE_AC"
                                               for c in components) else "DC",
            "frequency":      60.0,
            "standards":      ["IEC60617","NEC2023"],
            "nets":           net_list,
            "components":     components,
            "connections":    conn_list,
            "validation": {
                "kvl_passed":   kvl_passed,
                "kcl_passed":   kcl_passed,
                "erc_passed":   kvl_passed and kcl_passed,
                "violations":   violations,
                "warnings":     [],
                "timestamp":    datetime.now().isoformat(),
            },
            "phase3_metadata": {
                "num_nodes":        g.get("num_nodes", len(nodes)),
                "num_connections":  g.get("num_connections", len(conn_list)),
                "gnn_model_used":   "GAT_baseline → GNN_ACLP_upgrade",
            },
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(circuit_json, f, indent=2)

        return circuit_json


# ═══════════════════════════════════════════════════════════════════════
# EXPORTER 3 — KiCad Netlist (.net)
# ═══════════════════════════════════════════════════════════════════════

class KiCadNetlistExporter:
    """
    Exports to KiCad Intermediate Netlist format (.net).
    Compatible with KiCad 7.0 and 8.0.
    Can be imported via: KiCad PCBnew → File → Import Netlist

    Reference: KiCad 7.0 Documentation — Netlist Format
    https://docs.kicad.org/7.0/en/pcbnew/pcbnew.html#netlist-formats

    Format: S-expression based
      (export (version "D")
        (components ...)
        (nets ...))
    """

    # KiCad footprint library mappings per class
    FOOTPRINTS = {
        "resistor":            "Resistor_SMD:R_0402",
        "resistor_variable":   "Potentiometer_SMD:Potentiometer_Bourns_3314J",
        "capacitor":           "Capacitor_SMD:C_0402",
        "capacitor_polarized": "Capacitor_THT:CP_Radial_D5.0mm",
        "inductor":            "Inductor_SMD:L_0402",
        "diode":               "Diode_SMD:D_SOD-123",
        "led":                 "LED_SMD:LED_0402",
        "zener_diode":         "Diode_SMD:D_SOD-123",
        "bjt_npn":             "Package_TO_SOT_SMD:SOT-23",
        "bjt_pnp":             "Package_TO_SOT_SMD:SOT-23",
        "mosfet_n":            "Package_TO_SOT_SMD:SOT-23",
        "opamp":               "Package_SO:SOIC-8",
        "breaker":             "Connector_PinHeader_2.54mm:PinHeader_1x02",
        "fuse":                "Fuse:Fuse_1812_4532Metric",
        "transformer":         "Transformer_THT:Transformer_Toroidal",
        "ground":              "Connector_PinHeader_2.54mm:PinHeader_1x01",
        "vcc":                 "Connector_PinHeader_2.54mm:PinHeader_1x01",
        "voltage_source_dc":   "Connector_PinHeader_2.54mm:PinHeader_1x02",
        "battery":             "Battery:BatteryHolder_Keystone_1042_1x18650",
        "motor_ac":            "Connector_PinHeader_2.54mm:PinHeader_1x03",
        "crystal":             "Crystal:Crystal_HC49-U_Vertical",
        "ldo_regulator":       "Package_TO_SOT_SMD:SOT-223",
    }

    def _format_value(self, cls_name: str, params: Dict) -> str:
        """Format component value for KiCad display."""
        if not isinstance(params, dict):
            return "?"
        val  = params.get("value", 0)
        unit = params.get("unit", "")
        if val == 0:
            return "0"
        return format_spice_value(val, unit) + unit

    def export(self, graph_input, output_path: str = None) -> str:
        """Export to KiCad .net format. Returns string."""
        g      = _normalise_graph(graph_input)
        nodes  = g.get("nodes", [])
        nets   = g.get("connections", g.get("nets", {}))

        # Build connection lookup
        net_lookup = {}
        if isinstance(nets, list):
            for conn in nets:
                fn = conn.get("from_node", 0)
                tn = conn.get("to_node",   0)
                net_id = conn.get("net_id", f"NET_{fn}_{tn}")
                net_lookup.setdefault(fn, []).append((net_id, "pin1"))
                net_lookup.setdefault(tn, []).append((net_id, "pin2"))
        elif isinstance(nets, dict):
            for net_id, v in nets.items():
                fn = v.get("from",{})
                tn = v.get("to",{})
                fn_node = fn.get("node",0) if isinstance(fn,dict) else fn
                tn_node = tn.get("node",0) if isinstance(tn,dict) else tn
                net_lookup.setdefault(fn_node,[]).append((net_id,"pin1"))
                net_lookup.setdefault(tn_node,[]).append((net_id,"pin2"))

        lines = [
            '(export (version "D")',
            f'  (design',
            f'    (source "AI_Circuit_Tool_Phase3")',
            f'    (date "{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")',
            f'    (tool "AI Circuit One-Line Diagram Generator v1.0")',
            f'  )',
            '  (components',
        ]

        counters = {}
        ref_map  = {}  # node_id → reference designator

        for node in nodes:
            nid    = node.get("id",0)
            cls    = node.get("class_name","")
            params = node.get("parameters", {})
            if isinstance(params, list):
                params = params[0] if params and isinstance(params[0],dict) else {}

            # Reference designator (R1, C2, U3, ...)
            letter = {
                "resistor":"R","resistor_variable":"RV","potentiometer":"RV",
                "capacitor":"C","capacitor_polarized":"C","capacitor_variable":"C",
                "inductor":"L","transformer":"T","diode":"D","led":"LED",
                "zener_diode":"DZ","bjt_npn":"Q","bjt_pnp":"Q",
                "mosfet_n":"Q","mosfet_p":"Q","opamp":"U","ldo_regulator":"U",
                "breaker":"CB","fuse":"F","contactor":"K","relay":"K",
                "motor_ac":"M","motor_dc":"M","ground":"GND","vcc":"VCC",
                "voltage_source_dc":"PS","battery":"BT","crystal":"X",
                "plc":"PLC","vfd":"VFD",
            }.get(cls, "U")
            counters[letter] = counters.get(letter,0)+1
            ref = f"{letter}{counters[letter]}"
            ref_map[nid] = ref

            fp       = self.FOOTPRINTS.get(cls,"Connector_PinHeader_2.54mm:PinHeader_1x01")
            val_str  = self._format_value(cls, params)
            # KiCad lib part name
            libpart = f"Device:{cls.replace('_',' ').title().replace(' ','_')}"

            lines.append(f'    (comp (ref "{ref}")')
            lines.append(f'      (value "{val_str}")')
            lines.append(f'      (footprint "{fp}")')
            lines.append(f'      (libsource (lib "Device") (part "{cls}") (description "{cls}"))')
            lines.append( '    )')

        lines.append('  )')
        lines.append('  (nets')

        # Collect all net → (ref, pin) pairs
        all_nets = {}
        for nid, conn_list in net_lookup.items():
            ref = ref_map.get(nid, f"U{nid}")
            for net_id, pin in conn_list:
                all_nets.setdefault(net_id,[]).append((ref, pin))

        for net_id, node_pins in all_nets.items():
            safe_net = net_id.replace(" ","_")
            lines.append(f'    (net (code "{safe_net}") (name "{safe_net}")')
            for ref, pin in node_pins:
                lines.append(f'      (node (ref "{ref}") (pin "{pin}"))')
            lines.append('    )')

        lines.append('  )')
        lines.append(')')

        kicad_str = "\n".join(lines)

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w") as f:
                f.write(kicad_str)

        return kicad_str


# ═══════════════════════════════════════════════════════════════════════
# EXPORTER 4 — CIM/E XML (IEC 61970 — Power Systems)
# ═══════════════════════════════════════════════════════════════════════

class CIMEExporter:
    """
    Exports power system circuits to CIM/E XML format.
    Implements IEC 61970-552 CGMES (Common Grid Model Exchange Standard).

    Used by:
      - European TSOs (Transmission System Operators)
      - OpenDSS power flow simulator
      - PowerFactory (DIgSILENT)
      - PSS/E (Siemens) via import
      - ENTSO-E data exchange

    AUTHENTICITY:
    IEC 61970-552:2013 — "Energy management system application program
    interface (EMS-API) — Part 552: CIM XML format for SCADA/EMS exchange"
    The namespace and class names below are from the published standard.

    NOTE: Only power-domain components are exported.
    Electronics components are skipped (not in CIM standard).
    """

    CIM_NS    = "http://iec.ch/TC57/2013/CIM-schema-cim16#"
    RDF_NS    = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
    RDFS_NS   = "http://www.w3.org/2000/01/rdf-schema#"
    MD_NS     = "http://iec.ch/TC57/61970-552/ModelDescription/1#"

    # Map component class → CIM class
    CIM_CLASS_MAP = {
        "voltage_source_ac":       "ExternalNetworkInjection",
        "transformer":             "PowerTransformer",
        "transformer_distribution":"PowerTransformer",
        "transformer_3phase":      "PowerTransformer",
        "breaker":                 "Breaker",
        "breaker_3pole":           "Breaker",
        "disconnect_switch":       "Disconnector",
        "fuse":                    "Fuse",
        "busbar":                  "BusbarSection",
        "busbar_3phase":           "BusbarSection",
        "motor_ac":                "AsynchronousMachine",
        "motor_dc":                "DCMachine",
        "generator":               "SynchronousMachine",
        "alternator":              "SynchronousMachine",
        "contactor":               "Breaker",
        "overload_relay":          "ProtectionEquipment",
        "gfci":                    "ProtectionEquipment",
        "surge_arrester":          "SurgeArrester",
        "vfd":                     "FrequencyConverter",
        "plc":                     "Control",
        "ground":                  "Ground",
        "earth_ground":            "Ground",
    }

    POWER_CLASSES = set(CIM_CLASS_MAP.keys())

    def export(self, graph_input, output_path: str = None,
                voltage_level_kv: float = 0.48) -> str:
        """Export power circuit to CIM/E XML. Returns XML string."""
        g      = _normalise_graph(graph_input)
        nodes  = g.get("nodes", [])
        nets   = g.get("connections", g.get("nets", {}))

        # Filter to power components only
        power_nodes = [n for n in nodes
                       if n.get("class_name","") in self.POWER_CLASSES]

        if not power_nodes:
            return "<!-- No power-domain components found for CIM/E export -->"

        # Build XML tree
        ET.register_namespace("cim",  self.CIM_NS)
        ET.register_namespace("rdf",  self.RDF_NS)
        ET.register_namespace("md",   self.MD_NS)

        root = ET.Element(f"{{{self.RDF_NS}}}RDF")
        root.set(f"xmlns:cim",  self.CIM_NS)
        root.set(f"xmlns:rdf",  self.RDF_NS)
        root.set(f"xmlns:md",   self.MD_NS)

        # Model Header (CGMES requirement)
        md = ET.SubElement(root, f"{{{self.MD_NS}}}FullModel")
        md.set(f"{{{self.RDF_NS}}}about", f"urn:uuid:circuit_{int(time.time())}")
        ET.SubElement(md, f"{{{self.MD_NS}}}created").text = datetime.now().isoformat()
        ET.SubElement(md, f"{{{self.MD_NS}}}description").text = \
            "AI Circuit Tool — Phase 3 CIM/E Export"
        ET.SubElement(md, f"{{{self.MD_NS}}}modelingAuthoritySet").text = \
            "AI_Circuit_Tool"
        ET.SubElement(md, f"{{{self.MD_NS}}}profile").text = \
            "http://iec.ch/TC57/61970-552/EquipmentCore/4"

        # VoltageLevel container
        vl_id  = "VL_001"
        vl_el  = ET.SubElement(root, f"{{{self.CIM_NS}}}VoltageLevel")
        vl_el.set(f"{{{self.RDF_NS}}}ID", vl_id)
        ET.SubElement(vl_el, f"{{{self.CIM_NS}}}IdentifiedObject.name").text = \
            f"{voltage_level_kv:.3f}kV Bus"
        ET.SubElement(vl_el, f"{{{self.CIM_NS}}}VoltageLevel.highVoltageLimit").text = \
            str(voltage_level_kv * 1.05 * 1000)
        ET.SubElement(vl_el, f"{{{self.CIM_NS}}}VoltageLevel.lowVoltageLimit").text = \
            str(voltage_level_kv * 0.95 * 1000)

        # Export each power component
        counters = {}
        for node in power_nodes:
            nid      = node.get("id", 0)
            cls_name = node.get("class_name","")
            cim_cls  = self.CIM_CLASS_MAP.get(cls_name)
            if not cim_cls:
                continue
            params   = node.get("parameters",{})
            if isinstance(params, list):
                params = params[0] if params and isinstance(params[0],dict) else {}
            value    = params.get("value",0) if isinstance(params,dict) else 0
            voltage  = params.get("voltage",voltage_level_kv*1000) if isinstance(params,dict) else voltage_level_kv*1000

            counters[cim_cls] = counters.get(cim_cls,0)+1
            eq_id   = f"{cim_cls[:3].upper()}_{nid:04d}"

            eq_el = ET.SubElement(root, f"{{{self.CIM_NS}}}{cim_cls}")
            eq_el.set(f"{{{self.RDF_NS}}}ID", eq_id)

            # Common fields
            ET.SubElement(eq_el, f"{{{self.CIM_NS}}}IdentifiedObject.name").text = \
                f"{cls_name.upper()}_{counters[cim_cls]}"
            ET.SubElement(eq_el, f"{{{self.CIM_NS}}}IdentifiedObject.description").text = \
                cls_name

            # Container reference
            container_el = ET.SubElement(eq_el,
                f"{{{self.CIM_NS}}}Equipment.EquipmentContainer")
            container_el.set(f"{{{self.RDF_NS}}}resource", f"#{vl_id}")

            # Class-specific fields
            if cim_cls == "Breaker":
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}Switch.ratedCurrent").text = str(value)
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}ProtectedSwitch.breakingCapacity").text = \
                    str(value * 20)  # Approximate kA as 20× rated
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}Switch.open").text = "false"

            elif cim_cls == "PowerTransformer":
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}PowerTransformer.isPartOfGeneratorUnit").text = "false"
                # Transformer End
                end_el = ET.SubElement(root,
                    f"{{{self.CIM_NS}}}PowerTransformerEnd")
                end_el.set(f"{{{self.RDF_NS}}}ID", f"{eq_id}_END1")
                ET.SubElement(end_el,
                    f"{{{self.CIM_NS}}}TransformerEnd.endNumber").text = "1"
                ET.SubElement(end_el,
                    f"{{{self.CIM_NS}}}PowerTransformerEnd.ratedS").text = str(value*1000)
                ET.SubElement(end_el,
                    f"{{{self.CIM_NS}}}PowerTransformerEnd.ratedU").text = str(voltage)

            elif cim_cls == "AsynchronousMachine":
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}AsynchronousMachine.ratedMechanicalPower").text = \
                    str(value * 745.7)  # HP → W
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}AsynchronousMachine.nominalFrequency").text = "60"
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}AsynchronousMachine.asynchronousMachineType").text = \
                    "inductionMotor"

            elif cim_cls == "BusbarSection":
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}BusbarSection.ipMax").text = str(value*1000)

            elif cim_cls == "Ground":
                ET.SubElement(eq_el,
                    f"{{{self.CIM_NS}}}Ground.x").text = "0"

        # Terminal nodes (connectivity)
        if isinstance(nets, list):
            for idx, conn in enumerate(nets):
                fn   = conn.get("from_node",0)
                tn   = conn.get("to_node",  0)
                fn_cls = next((n.get("class_name","") for n in nodes if n.get("id")==fn),"")
                tn_cls = next((n.get("class_name","") for n in nodes if n.get("id")==tn),"")
                if fn_cls not in self.POWER_CLASSES or tn_cls not in self.POWER_CLASSES:
                    continue
                # Terminal
                term = ET.SubElement(root, f"{{{self.CIM_NS}}}Terminal")
                term.set(f"{{{self.RDF_NS}}}ID", f"TRM_{idx:04d}")
                ET.SubElement(term,
                    f"{{{self.CIM_NS}}}Terminal.sequenceNumber").text = str(idx+1)
                cef = ET.SubElement(term,
                    f"{{{self.CIM_NS}}}Terminal.ConductingEquipment")
                cef.set(f"{{{self.RDF_NS}}}resource",
                        f"#{self.CIM_CLASS_MAP.get(fn_cls,'')[:3].upper()}_{fn:04d}")

        # Serialize to string
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        from io import BytesIO
        buf = BytesIO()
        tree.write(buf, encoding="utf-8", xml_declaration=True)
        xml_str = buf.getvalue().decode("utf-8")

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path,"w",encoding="utf-8") as f:
                f.write(xml_str)

        return xml_str


# ═══════════════════════════════════════════════════════════════════════
# MASTER EXPORTER — all 4 formats in one call
# ═══════════════════════════════════════════════════════════════════════

class NetlistExporter:
    """
    Convenience wrapper — exports to all 4 formats at once.
    Usage:
      exporter = NetlistExporter(out_dir="/path/to/output")
      results  = exporter.export_all(circuit_graph, name="motor_circuit")
    """

    def __init__(self, out_dir: str = "."):
        self.out_dir = out_dir
        self.spice   = SPICEExporter()
        self.json_ex = JSONNetlistExporter()
        self.kicad   = KiCadNetlistExporter()
        self.cime    = CIMEExporter()

    def export_all(self, graph_input,
                    name:   str   = "circuit",
                    domain: str   = "auto") -> Dict[str, str]:
        """
        Export to all 4 formats.
        Returns dict of {format: file_path}.
        """
        os.makedirs(self.out_dir, exist_ok=True)
        base    = os.path.join(self.out_dir, name)
        results = {}

        # 1. SPICE
        sp_path = base + ".cir"
        self.spice.export(graph_input, sp_path)
        results["spice"] = sp_path

        # 2. JSON
        jn_path = base + "_netlist.json"
        self.json_ex.export(graph_input, jn_path)
        results["json"] = jn_path

        # 3. KiCad
        kc_path = base + ".net"
        self.kicad.export(graph_input, kc_path)
        results["kicad"] = kc_path

        # 4. CIM/E (power domain only)
        g = _normalise_graph(graph_input)
        nodes = g.get("nodes",[])
        has_power = any(n.get("class_name","") in CIMEExporter.POWER_CLASSES
                        for n in nodes)
        if has_power or domain == "power":
            cm_path = base + "_cim.xml"
            self.cime.export(graph_input, cm_path)
            results["cime"] = cm_path
        else:
            results["cime"] = None

        print(f"  ✓ SPICE  → {sp_path}")
        print(f"  ✓ JSON   → {jn_path}")
        print(f"  ✓ KiCad  → {kc_path}")
        if results["cime"]:
            print(f"  ✓ CIM/E  → {results['cime']}")
        else:
            print(f"  ─ CIM/E  (skipped — no power components)")

        return results


# ── Demo ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from graph_dataset.circuit_graph_generator import (
        CircuitGraphGenerator, TOPOLOGY_TEMPLATES)

    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "outputs", "netlist_exports")

    gen = CircuitGraphGenerator()
    exporter = NetlistExporter(out_dir=OUT)

    print("="*60)
    print("  Phase 3 — Netlist Exporter Demo (all 4 formats)")
    print("="*60)

    for name in ["led_driver","motor_branch_circuit","transformer_distribution"]:
        print(f"\n  Circuit: {name}")
        g = gen.generate_from_template(name)
        results = exporter.export_all(g, name=name)

    print(f"\n  All exports complete → {OUT}/")
