#!/opt/anaconda3/bin/python3
"""
query_builder.py — Telemetry-to-RAG Query Builder & Telemetry Formatter
=======================================================================
Translates TCN RUL predictions, calibrated conformal intervals, and causal
C-MAPSS sensor drift findings into domain-grounded queries for the frozen
Configuration A hybrid RAG retriever (`AeroEngineRAGInterface`), and formats
structured telemetry blocks for the grounded Gemini diagnostic prompt.

No hardcoded chunk IDs, no ground-truth RUL leakage, and no modifications to
the frozen retrieval algorithm (FAISS 60 + BM25 60 -> RRF 20 -> MiniLM Top 8).
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from tcn_predictor import TCNDiagnosticPrediction

# Physical turbine-engine maintenance keywords mapped from C-MAPSS subsystems
SUBSYSTEM_FAA_TERMS: Dict[str, str] = {
    "High-Pressure Compressor (HPC)": (
        "axial-flow compressor blade deterioration stall surge discharge pressure loss borescope inspection"
    ),
    "Low-Pressure Compressor (LPC)": (
        "compressor inlet blade erosion fouling airflow pressure temperature inspection"
    ),
    "Low-Pressure Turbine (LPT) / Exhaust": (
        "exhaust gas temperature EGT monitoring turbine blade overheating creep thermal stress hot section inspection"
    ),
    "High-Pressure Turbine (HPT) Cooling": (
        "turbine blade cooling air passages overheating stress rupture hot section inspection"
    ),
    "Low-Pressure Turbine (LPT) Cooling": (
        "turbine cooling airflow exhaust gas temperature hot section inspection"
    ),
    "Fuel / Combustion System": (
        "fuel metering fuel flow control combustion liner hot spots exhaust gas temperature"
    ),
    "Fan / Low-Pressure Spool": (
        "fan blade inspection rotor speed vibration balance compressor"
    ),
    "Core / High-Pressure Spool": (
        "turbine rotor speed N2 core spool bearing vibration lubrication chip detector"
    ),
    "Fan / Bypass Duct": (
        "turbofan bypass duct airflow fan blade erosion efficiency"
    ),
    "Compressor Bleed Air System": (
        "compressor bleed valve air extraction anti-stall surge control"
    ),
    "Overall Gas Path / Thrust": (
        "engine pressure ratio EPR gas path performance monitoring trend"
    ),
}


@dataclass
class DiagnosticQueryPlan:
    mode: str  # "auto_diagnostic" | "contextual_qa"
    faa_inspection_query: str
    pdm_prognostic_query: str
    user_question: Optional[str] = None
    target_subsystems: List[str] = field(default_factory=list)
    top_sensor_symbols: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_diagnostic_query_plan(
    pred: TCNDiagnosticPrediction,
    user_question: Optional[str] = None,
) -> DiagnosticQueryPlan:
    """
    Build structured, domain-grounded retrieval queries from TCN telemetry and
    an optional engineer question.
    """
    subsystems = pred.affected_subsystems[:3] if pred.affected_subsystems else [
        "High-Pressure Compressor (HPC)",
        "Low-Pressure Turbine (LPT) / Exhaust",
    ]
    top_symbols = [
        f"{s['symbol']} ({s['description']})"
        for s in pred.top_drifting_sensors[:4]
    ]
    short_symbols = [s["symbol"] for s in pred.top_drifting_sensors[:4]]

    # 1. FAA maintenance & physics query driven by top drifting subsystems
    faa_fragments: List[str] = []
    for sub in subsystems[:2]:
        terms = SUBSYSTEM_FAA_TERMS.get(sub)
        if terms:
            faa_fragments.append(terms)
    if not faa_fragments:
        faa_fragments.append(
            "turbine engine compressor degradation exhaust gas temperature EGT hot section borescope inspection"
        )
    if pred.risk_level in ("CRITICAL", "HIGH"):
        faa_fragments.append("turbine engine troubleshooting inspection criteria")

    faa_query = "turbine engine " + " ".join(faa_fragments)

    # 2. PDM / C-MAPSS prognostic interpretation query
    sensor_clause = ", ".join(short_symbols) if short_symbols else "T30, T50, Ps30, W31"
    pdm_query = (
        f"C-MAPSS FD001 turbofan HPC degradation sensors {sensor_clause} "
        f"remaining useful life RUL prediction uncertainty predictive maintenance"
    )

    if user_question and user_question.strip():
        q_clean = user_question.strip()
        # Keep the user's exact question as primary retrieval query while
        # retaining the subsystem/PDM query as secondary telemetry context
        return DiagnosticQueryPlan(
            mode="contextual_qa",
            faa_inspection_query=q_clean,
            pdm_prognostic_query=(
                f"{q_clean} — engine telemetry context: {', '.join(subsystems[:2])}, "
                f"C-MAPSS sensors {sensor_clause}"
            ),
            user_question=q_clean,
            target_subsystems=subsystems,
            top_sensor_symbols=top_symbols,
        )

    return DiagnosticQueryPlan(
        mode="auto_diagnostic",
        faa_inspection_query=faa_query,
        pdm_prognostic_query=pdm_query,
        user_question=None,
        target_subsystems=subsystems,
        top_sensor_symbols=top_symbols,
    )


def format_telemetry_block(pred: TCNDiagnosticPrediction) -> str:
    """
    Format structured TCN telemetry as a crisp, unambiguous context block for
    Gemini so the model cites exact numbers as `[TCN Telemetry]` without
    confusing telemetry with retrieved KB passages `[E1]..[E8]`.
    """
    lines = [
        "=== TCN PROGNOSTIC TELEMETRY INPUT (LIVE MODEL OUTPUT — RESEARCH PROTOTYPE) ===",
        f"Engine ID: #{pred.engine_id} | Dataset: {pred.dataset_source}",
        f"Observed Operating Cycles: {pred.observed_cycles} (of {pred.max_available_cycles} available)",
        f"Prognostic Model: {pred.model_name}",
        f"Predicted RUL (Point Estimate): {pred.pred_rul_cycles:.2f} cycles (capped-125 display: {pred.pred_rul_capped:.2f} cycles)",
        f"Ensemble Members: TCN-40 = {pred.pred_tcn40:.2f} cycles | TCN-60 = {pred.pred_tcn60:.2f} cycles | Disagreement = {pred.member_disagreement:.2f} cycles",
        f"MC Dropout Std (50 passes): {pred.mc_std:.3f} cycles",
        f"Calibrated 90% Conformal Interval: [{pred.conformal_90_low:.2f}, {pred.conformal_90_high:.2f}] cycles",
        f"Calibrated 95% Conformal Interval: [{pred.conformal_95_low:.2f}, {pred.conformal_95_high:.2f}] cycles (width = {pred.conformal_95_width:.2f} cycles)",
        f"Conservative Lower 95% Bound: {pred.conformal_95_low:.2f} cycles",
        f"Prototype Risk Tier (NOT an FAA limit): {pred.risk_level} — {pred.risk_rationale}",
        f"Uncertainty Advisory: {'HIGH UNCERTAINTY — ' if pred.high_uncertainty_warning else ''}{pred.uncertainty_note}",
    ]
    if pred.degradation_slope_per_cycle is not None:
        lines.append(
            f"Recent RUL Trajectory Slope: {pred.degradation_slope_per_cycle:+.4f} predicted RUL cycles per operating cycle"
        )
    if pred.attention_peak_cycles:
        lines.append(
            f"TCN-60 Temporal Attention Peak Cycles: {pred.attention_peak_cycles}"
        )
    lines.append(
        f"Affected Subsystems (from causal sensor drift): {', '.join(pred.affected_subsystems) if pred.affected_subsystems else 'None detected'}"
    )
    lines.append("Top Drifting C-MAPSS Sensors (recent window vs engine initial baseline, normalized by FD001 training std):")
    for s in pred.top_drifting_sensors:
        lines.append(
            f"  - {s['sensor']} ({s['symbol']} — {s['description']}, {s['unit']} | {s['subsystem']}): "
            f"init={s['initial_mean']} -> recent={s['recent_mean']} (delta={s['delta']:+.4f}, "
            f"z_drift={s['z_drift']:+.2f}, {s['direction']}, severity={s['severity']})"
        )
    lines.append("=== END TCN TELEMETRY INPUT ===")
    return "\n".join(lines)
