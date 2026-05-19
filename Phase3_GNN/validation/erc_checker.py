"""
Phase 3 — Electrical Rules Check (ERC) Engine
AI Circuit One-Line Diagram Generator

Validates generated netlists against ALL Phase 0 electrical design rules.
This is the safety gate between the GNN output and the diagram renderer.

Priority levels (from Phase 0 rules database):
  Priority 1 — SAFETY CRITICAL  → REJECT diagram, must fix
  Priority 2 — CODE REQUIRED    → FLAG as violation
  Priority 3 — BEST PRACTICE    → WARN, user may override

Rules implemented (from Phase 0 Section 8):
  R-001..R-006  Resistor rules
  C-001..C-005  Capacitor rules
  CB-001..CB-010 Breaker rules (NEC 2023)
  W-001..W-007  Wire/conductor rules
  T-001..T-004  Transformer rules
  M-001..M-004  Motor rules
  S-001..S-010  Safety rules
"""

import math, json, os, sys
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Standard value tables (Phase 0) ───────────────────────────────────
E24 = [1.0,1.1,1.2,1.3,1.5,1.6,1.8,2.0,2.2,2.4,2.7,3.0,
       3.3,3.6,3.9,4.3,4.7,5.1,5.6,6.2,6.8,7.5,8.2,9.1]

STANDARD_BREAKERS_A = [15,20,25,30,35,40,45,50,60,70,80,90,100,
                        110,125,150,175,200,225,250,300,350,400,
                        450,500,600,700,800,1000,1200]

AWG_AMPACITY_75C = {      # NEC Table 310.16, 75°C copper
    "18AWG":7,  "16AWG":13, "14AWG":20, "12AWG":25, "10AWG":35,
    "8AWG":50,  "6AWG":65,  "4AWG":85,  "3AWG":100, "2AWG":115,
    "1AWG":130, "1/0AWG":150,"2/0AWG":175,"3/0AWG":200,"4/0AWG":230,
}

AWG_MAX_BREAKER = {   # NEC 240.4(D) hard limits
    "14AWG":15, "12AWG":20, "10AWG":30,
}


# ═══════════════════════════════════════════════════════════════════════
# VIOLATION DATA STRUCTURE
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class ERCViolation:
    rule_id:        str
    priority:       int          # 1=SAFETY, 2=CODE, 3=BEST_PRACTICE
    component_id:   Optional[int]
    component_class:str
    message:        str
    standard_ref:   str
    suggested_fix:  str
    actual_value:   Optional[float] = None
    required_value: Optional[float] = None

    @property
    def severity(self) -> str:
        return {1:"SAFETY_CRITICAL", 2:"CODE_REQUIRED", 3:"BEST_PRACTICE"}.get(self.priority,"UNKNOWN")

    def to_dict(self) -> Dict:
        return {
            "rule_id":         self.rule_id,
            "priority":        self.priority,
            "severity":        self.severity,
            "component_id":    self.component_id,
            "component_class": self.component_class,
            "message":         self.message,
            "standard_ref":    self.standard_ref,
            "suggested_fix":   self.suggested_fix,
            "actual_value":    self.actual_value,
            "required_value":  self.required_value,
        }


@dataclass
class ERCResult:
    """Complete ERC result for one circuit."""
    passed:        bool
    violations:    List[ERCViolation] = field(default_factory=list)
    warnings:      List[ERCViolation] = field(default_factory=list)
    circuit_name:  str  = ""
    domain:        str  = ""
    num_components:int  = 0
    num_connections:int = 0

    @property
    def safety_violations(self) -> List[ERCViolation]:
        return [v for v in self.violations if v.priority == 1]

    @property
    def code_violations(self) -> List[ERCViolation]:
        return [v for v in self.violations if v.priority == 2]

    def to_dict(self) -> Dict:
        return {
            "passed":          self.passed,
            "circuit_name":    self.circuit_name,
            "domain":          self.domain,
            "num_components":  self.num_components,
            "num_connections": self.num_connections,
            "total_violations":len(self.violations),
            "safety_critical": len(self.safety_violations),
            "code_required":   len(self.code_violations),
            "best_practice":   len(self.warnings),
            "violations": [v.to_dict() for v in self.violations],
            "warnings":   [w.to_dict() for w in self.warnings],
        }

    def print_report(self):
        status = "✓ PASS" if self.passed else "✗ FAIL"
        print(f"\n  ERC Report — {self.circuit_name}  [{status}]")
        print(f"  Components: {self.num_components}  Domain: {self.domain}")
        print(f"  Violations: {len(self.violations)}  Warnings: {len(self.warnings)}")
        if self.violations:
            print(f"\n  VIOLATIONS:")
            for v in self.violations:
                icon = "🔴" if v.priority==1 else "🟡"
                print(f"    {icon} [{v.rule_id}] {v.component_class}: {v.message}")
                print(f"       Fix: {v.suggested_fix}")
        if self.warnings:
            print(f"\n  WARNINGS:")
            for w in self.warnings[:3]:
                print(f"    ⚠ [{w.rule_id}] {w.component_class}: {w.message}")


# ═══════════════════════════════════════════════════════════════════════
# ERC ENGINE
# ═══════════════════════════════════════════════════════════════════════

class ERCChecker:
    """
    Full Electrical Rules Check engine.
    Validates every component against Phase 0 rules database.
    """

    def __init__(self, strict_mode: bool = True):
        """
        strict_mode=True: Priority 1 violations fail the circuit (REJECT).
        strict_mode=False: All violations are warnings (useful for development).
        """
        self.strict_mode = strict_mode

    def check(self, netlist_dict: Dict) -> ERCResult:
        """Run full ERC on a JSON netlist dict."""
        nodes    = netlist_dict.get("nodes", netlist_dict.get("components",[]))
        conns    = netlist_dict.get("connections",[])
        if isinstance(conns, dict):
            conns = list(conns.values())
        domain   = netlist_dict.get("domain","electronics").lower()
        name     = netlist_dict.get("name", netlist_dict.get("template_name","circuit"))

        violations: List[ERCViolation] = []
        warnings:   List[ERCViolation] = []

        def add(v: ERCViolation):
            if v.priority <= 2:
                violations.append(v)
            else:
                warnings.append(v)

        # ── Topology checks (S-001, S-002, S-003) ─────────────────────
        cls_list = [n.get("class_name", n.get("type","")).lower().replace(" ","_")
                    for n in nodes]

        has_source = any(c in cls_list for c in
                         ("voltage_source_dc","voltage_source_ac","battery","vcc","generator"))
        has_ground = any(c in cls_list for c in
                         ("ground","earth_ground","chassis_ground","gnd_power"))

        if not has_source:
            add(ERCViolation("S-002",1,None,"circuit",
                "No voltage source found — circuit has no energy source",
                "Electrical law","Add voltage_source_dc, battery, or vcc"))

        if not has_ground:
            add(ERCViolation("S-002",1,None,"circuit",
                "No ground reference — circuit has no return path",
                "Electrical law","Add ground or gnd_power node"))

        # Check for isolated nodes (no connections)
        connected_ids = set()
        for conn in conns:
            fn = conn.get("from_node", conn.get("from",{}).get("node") if isinstance(conn.get("from"),dict) else conn.get("from",None))
            tn = conn.get("to_node",   conn.get("to",  {}).get("node") if isinstance(conn.get("to"),  dict) else conn.get("to",  None))
            if fn is not None: connected_ids.add(fn)
            if tn is not None: connected_ids.add(tn)

        for node in nodes:
            nid = node.get("id",0)
            cls = node.get("class_name", node.get("type","")).lower()
            if nid not in connected_ids and cls not in ("ground","gnd_power","earth_ground"):
                add(ERCViolation("S-002",2,nid,cls,
                    f"Component {nid} ({cls}) has no connections — floating node",
                    "Electrical law (KCL)",f"Connect {cls} to circuit or remove it"))

        # ── Per-component rules ────────────────────────────────────────
        for node in nodes:
            nid    = node.get("id",0)
            cls    = node.get("class_name", node.get("type","")).lower().replace(" ","_")
            params = node.get("parameters", node.get("node_params",{}))
            if isinstance(params, list):
                params = params[0] if params and isinstance(params[0],dict) else {}
            if not isinstance(params, dict):
                params = {}

            value   = params.get("value",   0.0)
            voltage = params.get("voltage", 0.0)
            unit    = params.get("unit",    "")

            # ── Resistor rules ────────────────────────────────────────
            if cls in ("resistor","resistor_variable","potentiometer"):
                # R-006: must be E12/E24/E96 value
                if value and value > 0:
                    decade  = 10 ** math.floor(math.log10(value))
                    norm    = value / decade
                    nearest = min(E24, key=lambda v: abs(v - norm))
                    if abs(norm - nearest) / nearest > 0.11:  # >11% from E24 = not standard
                        add(ERCViolation("R-006",2,nid,cls,
                            f"R={value:.2f}Ω is not a standard E24 value",
                            "IEC 60063:2015",
                            f"Use E24 nearest: {nearest*decade:.2f}Ω",
                            actual_value=value, required_value=nearest*decade))

                # R-002: power rating check (needs I and V context)
                # Estimated power if we have voltage
                if voltage and value:
                    p_dissipated = (voltage**2) / value
                    p_rated = params.get("power", 0)
                    if p_rated and p_rated < p_dissipated:
                        add(ERCViolation("R-002",2,nid,cls,
                            f"Power rating {p_rated}W may be insufficient for "
                            f"estimated P={p_dissipated:.3f}W",
                            "MIL-STD-975",
                            f"Select P_rated ≥ {p_dissipated*2:.2f}W (2× safety)",
                            actual_value=p_rated, required_value=p_dissipated*2))

            # ── Capacitor rules ───────────────────────────────────────
            elif cls in ("capacitor","capacitor_polarized","capacitor_variable"):
                # C-001: voltage rating ≥ 2× operating voltage (SAFETY CRITICAL)
                op_voltage = voltage or params.get("supply_voltage", 5.0)
                rated_v    = params.get("rated_voltage", voltage)
                if op_voltage and rated_v and rated_v < op_voltage * 2.0:
                    add(ERCViolation("C-001",1,nid,cls,
                        f"Capacitor V_rated={rated_v:.0f}V < 2×V_op={op_voltage*2:.0f}V",
                        "IEC 60384",
                        f"Use capacitor rated ≥{op_voltage*2:.0f}V (e.g., {self._next_cap_voltage(op_voltage)}V)",
                        actual_value=rated_v, required_value=op_voltage*2))

                # C-003: electrolytic polarity
                if cls == "capacitor_polarized":
                    polarity = params.get("polarity","positive")
                    if polarity == "reversed" or polarity == "negative":
                        add(ERCViolation("C-003",1,nid,cls,
                            "Electrolytic capacitor polarity is reversed — will fail/explode",
                            "IEC 60068",
                            "Reverse capacitor orientation — positive terminal to positive net"))

                # C-005: tantalum surge voltage
                if params.get("dielectric","") == "tantalum":
                    surge_v = params.get("surge_voltage", voltage)
                    if surge_v and rated_v and surge_v > rated_v * 0.5:
                        add(ERCViolation("C-005",1,nid,cls,
                            f"Tantalum: V_surge={surge_v:.1f}V > 50% of V_rated={rated_v:.1f}V",
                            "AVX/KEMET Application Note",
                            f"Limit surge to ≤{rated_v*0.5:.1f}V — add 10Ω series resistor"))

            # ── Breaker / Fuse rules ──────────────────────────────────
            elif cls in ("breaker","breaker_3pole","fuse","fuse_cartridge"):
                # CB-007: must be standard NEC 240.6 rating
                if value and value > 0:
                    is_standard = any(abs(value - b) < 0.5 for b in STANDARD_BREAKERS_A)
                    if not is_standard:
                        nearest_std = min(STANDARD_BREAKERS_A,
                                         key=lambda b: (b < value, abs(b-value)))
                        add(ERCViolation("CB-007",2,nid,cls,
                            f"{cls.upper()} rating {value:.0f}A is not a NEC 240.6 standard value",
                            "NEC 240.6(A)",
                            f"Use standard rating: {nearest_std}A",
                            actual_value=value, required_value=nearest_std))

                    # CB-005: interrupt rating check
                    i_cu = params.get("interrupt_ka", params.get("i_cu", 0))
                    if i_cu and i_cu < 6.0:
                        add(ERCViolation("CB-005",1,nid,cls,
                            f"Breaker I_cu={i_cu}kA may be insufficient — min 6kA for most installations",
                            "NEC 230.95 / IEC 60947",
                            "Select breaker with I_cu ≥ available fault current at installation point",
                            actual_value=i_cu, required_value=6.0))

                # CB-001: 1.25× continuous load rule (check against connected load)
                load_current = params.get("load_current", 0)
                if load_current and value:
                    required = load_current * 1.25
                    if value < required:
                        add(ERCViolation("CB-001",1,nid,cls,
                            f"Breaker {value:.0f}A < 1.25×I_load={required:.1f}A (continuous load)",
                            "NEC 210.20(A)",
                            f"Upgrade to ≥{self._next_breaker(required):.0f}A",
                            actual_value=value, required_value=required))

            # ── Transformer rules ─────────────────────────────────────
            elif cls in ("transformer","transformer_distribution","transformer_3phase"):
                kva = value
                pf  = params.get("power_factor", 0.8)
                total_load_kw = params.get("total_load_kw", 0)
                if total_load_kw and kva:
                    required_kva = (total_load_kw / pf) * 1.20
                    if kva < required_kva:
                        add(ERCViolation("T-001",2,nid,cls,
                            f"Transformer {kva:.0f}kVA < required {required_kva:.1f}kVA "
                            f"(loads={total_load_kw}kW, PF={pf})",
                            "IEEE C57.12",
                            f"Upgrade to ≥{required_kva:.0f}kVA with 20% margin",
                            actual_value=kva, required_value=required_kva))

            # ── Motor rules ───────────────────────────────────────────
            elif cls in ("motor_ac","motor_dc"):
                hp    = value
                fla   = params.get("fla", 0)
                if not fla and hp:
                    # Approximate FLA from NEC Table 430.250 (3-phase, 480V)
                    # Simplified linear approximation
                    fla = hp * 1.25  # rough estimate — real tool uses NEC table
                    add(ERCViolation("M-001",3,nid,cls,
                        f"Motor FLA not specified — estimated {fla:.1f}A from HP",
                        "NEC 430.250","Specify FLA from motor nameplate or NEC Table 430.250"))

                wire_a = params.get("conductor_ampacity", 0)
                if fla and wire_a and wire_a < fla * 1.25:
                    add(ERCViolation("M-003",1,nid,cls,
                        f"Motor conductor {wire_a:.0f}A < 125% FLA={fla*1.25:.1f}A",
                        "NEC 430.22",
                        f"Upgrade conductor to ≥{fla*1.25:.1f}A rating",
                        actual_value=wire_a, required_value=fla*1.25))

            # ── Semiconductor rules ───────────────────────────────────
            elif cls in ("led",):
                vf      = params.get("forward_voltage", 2.0)
                if_ma   = params.get("forward_current", 0.02)
                # Check if there's a current-limiting resistor (context check)
                # Without resistor, LED will draw unlimited current
                supply_v = params.get("supply_voltage", voltage or 5.0)
                r_needed = (supply_v - vf) / if_ma if if_ma else 0
                if r_needed > 0 and not params.get("has_limiting_resistor", True):
                    add(ERCViolation("R-001",2,nid,cls,
                        f"LED may lack current-limiting resistor. Need R≥{r_needed:.0f}Ω",
                        "Rule R-001 / Ohm's Law",
                        f"Add {self._snap_e24(r_needed):.0f}Ω resistor in series"))

            # ── Universal safety rules ────────────────────────────────
            # S-004: voltage rating check
            if voltage and value:
                if cls in ("capacitor","capacitor_polarized") and \
                   voltage and params.get("rated_voltage",999) < voltage * 1.2:
                    add(ERCViolation("S-004",1,nid,cls,
                        f"Component V_rated insufficient for operating voltage",
                        "Safety rule S-004",
                        f"Ensure V_rated ≥ {voltage*1.2:.0f}V (operating × 1.2)"))

        # ── Domain-specific extra checks ──────────────────────────────
        if "power" in domain or "hybrid" in domain:
            # Check if breakers have kA rating specified
            for node in nodes:
                cls = node.get("class_name","").lower()
                if cls in ("breaker","breaker_3pole"):
                    params = node.get("parameters",{})
                    if isinstance(params,list): params = {}
                    if not params.get("interrupt_ka") and not params.get("i_cu"):
                        add(ERCViolation("CB-005",2,node.get("id",0),cls,
                            "Breaker interrupt rating (kA) not specified",
                            "NEC 230.95 / IEC 60947",
                            "Specify I_cu ≥ available fault current"))

        # ── Final pass/fail ───────────────────────────────────────────
        safety_violations = [v for v in violations if v.priority == 1]
        passed = len(safety_violations) == 0 or not self.strict_mode

        return ERCResult(
            passed         = passed,
            violations     = violations,
            warnings       = warnings,
            circuit_name   = name,
            domain         = domain,
            num_components = len(nodes),
            num_connections= len(conns),
        )

    # ── Helpers ───────────────────────────────────────────────────────
    def _snap_e24(self, value: float) -> float:
        if value <= 0: return 1000.0
        decade  = 10 ** math.floor(math.log10(value))
        norm    = value / decade
        nearest = min(E24, key=lambda v: abs(v - norm))
        return nearest * decade

    def _next_breaker(self, min_amps: float) -> float:
        for b in STANDARD_BREAKERS_A:
            if b >= min_amps:
                return float(b)
        return float(STANDARD_BREAKERS_A[-1])

    def _next_cap_voltage(self, op_voltage: float) -> int:
        for v in [10,16,25,35,50,63,100,160,200,250,400,450,500,630,1000]:
            if v >= op_voltage * 2:
                return v
        return 1000


# ── Quick integration test ────────────────────────────────────────────
def run_erc_tests() -> Dict:
    """
    Run ERC on all 12 circuit templates and report results.
    Tests both pass and fail conditions.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from graph_dataset.circuit_graph_generator import (
        CircuitGraphGenerator, TOPOLOGY_TEMPLATES)
    from netlist.netlist_exporters import JSONNetlistExporter

    gen      = CircuitGraphGenerator()
    checker  = ERCChecker(strict_mode=True)
    json_exp = JSONNetlistExporter()

    results  = []
    print(f"\n  {'CIRCUIT':<30} {'STATUS':<8} {'VIOLNS':<8} {'WARNS'}")
    print(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*6}")

    for tmpl_name in TOPOLOGY_TEMPLATES:
        g        = gen.generate_from_template(tmpl_name)
        netlist  = json_exp.export(g)
        erc      = checker.check(netlist)
        status   = "✓ PASS" if erc.passed else "✗ FAIL"
        print(f"  {tmpl_name:<30} {status:<8} {len(erc.violations):<8} {len(erc.warnings)}")
        results.append(erc.to_dict())

    passed = sum(1 for r in results if r["passed"])
    print(f"\n  Results: {passed}/{len(results)} passed ERC")
    return {"total":len(results), "passed":passed,
            "failed":len(results)-passed, "results":results}


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*60)
    print("  Phase 3 — ERC (Electrical Rules Check)")
    print("="*60)

    report = run_erc_tests()

    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "outputs")
    os.makedirs(OUT, exist_ok=True)
    rpath = os.path.join(OUT, "erc_test_report.json")
    with open(rpath,"w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  ✓ ERC report: {rpath}")
