#!/opt/anaconda3/bin/python3
"""
contextual_query_rewriter.py — Single-Query Context-Aware Rewriter (Tasks 1 & 3)
================================================================================
Resolves technical spelling errors, context-dependent RUL typos (such as "rules"
when clearly referring to Remaining Useful Life of an active engine), pronouns,
ambiguous references, follow-ups, prior prediction references, and C-MAPSS sensor
identifiers BEFORE passing a SINGLE focused query into the unmodified frozen
Configuration A RAG retrieval pipeline.

Strict design constraints:
  1. Single-query rewriting ONLY — NEVER introduces multi-query decomposition.
  2. NEVER blindly replaces every occurrence of "rules" with "RUL". Literal uses
     such as "FAA rules", "safety rules", "rule-based", "prognostic rules", or
     "rules of thumb" remain strictly untouched.
  3. Always preserves the original user message separately from the rewritten
     retrieval query and emits explicit audit metadata (`QueryRewriteResult`).
  4. Detects genuine ambiguity where the intended meaning cannot be reliably
     established and returns `needs_clarification=True` with a clear prompt.
  5. Distinguishes physical engine life preservation (`improve_physical_engine_life`)
     from TCN model accuracy improvement (`improve_tcn_model_accuracy`) and
     unsupported exact post-maintenance RUL requests (`unsupported_post_maintenance_rul`).
  6. For engine life-preservation and maintenance questions, crafts a focused
     single retrieval query targeting engine degradation, HPC performance,
     condition monitoring, preventive/predictive maintenance, inspection
     principles, sensor interpretation, and operating-condition effects — without
     pulling in unrelated fuel-control trim adjustments.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple


# ── Exact C-MAPSS Sensor Alias Catalog (Matches Remadna Table II.2 / NASA) ───

SENSOR_ALIAS_MAP: Dict[str, Dict[str, str]] = {
    "sensor_2":  {"symbol": "T24",     "desc": "LPC outlet total temperature",       "subsystem": "Low-Pressure Compressor (LPC)"},
    "sensor_3":  {"symbol": "T30",     "desc": "HPC outlet total temperature",       "subsystem": "High-Pressure Compressor (HPC)"},
    "sensor_4":  {"symbol": "T50",     "desc": "LPT outlet total temperature (EGT)", "subsystem": "Low-Pressure Turbine (LPT) / Exhaust"},
    "sensor_6":  {"symbol": "P15",     "desc": "bypass-duct total pressure",         "subsystem": "Fan / Bypass Duct"},
    "sensor_7":  {"symbol": "P30",     "desc": "HPC outlet total pressure",          "subsystem": "High-Pressure Compressor (HPC)"},
    "sensor_8":  {"symbol": "Nf",      "desc": "physical fan speed",                 "subsystem": "Fan / Low-Pressure Spool"},
    "sensor_9":  {"symbol": "Nc",      "desc": "physical core speed",                "subsystem": "Core / High-Pressure Spool"},
    "sensor_11": {"symbol": "Ps30",    "desc": "HPC outlet static pressure",         "subsystem": "High-Pressure Compressor (HPC)"},
    "sensor_12": {"symbol": "phi",     "desc": "ratio of fuel flow to Ps30",         "subsystem": "Fuel / Combustion System"},
    "sensor_13": {"symbol": "NRf",     "desc": "corrected fan speed",                "subsystem": "Fan / Low-Pressure Spool"},
    "sensor_14": {"symbol": "NRc",     "desc": "corrected core speed",               "subsystem": "Core / High-Pressure Spool"},
    "sensor_15": {"symbol": "BPR",     "desc": "bypass ratio",                       "subsystem": "Fan / Bypass Duct"},
    "sensor_17": {"symbol": "htBleed", "desc": "compressor bleed enthalpy",          "subsystem": "Compressor Bleed Air System"},
    "sensor_20": {"symbol": "W31",     "desc": "HPT coolant bleed airflow",          "subsystem": "High-Pressure Turbine (HPT) Cooling"},
    "sensor_21": {"symbol": "W32",     "desc": "LPT coolant bleed airflow",          "subsystem": "Low-Pressure Turbine (LPT) Cooling"},
}

_SYMBOL_TO_SENSOR: Dict[str, str] = {
    meta["symbol"].lower(): sid for sid, meta in SENSOR_ALIAS_MAP.items()
}


# ── Curated Aerospace & Prognostics Spelling Corrections ─────────────────────

_SAFE_SPELLING_MAP: Dict[str, str] = {
    "compresor": "compressor",
    "compressr": "compressor",
    "compresser": "compressor",
    "compessor": "compressor",
    "turbne": "turbine",
    "trubine": "turbine",
    "turbin": "turbine",
    "turbfan": "turbofan",
    "turbofn": "turbofan",
    "engin": "engine",
    "engnie": "engine",
    "engien": "engine",
    "sensro": "sensor",
    "snesor": "sensor",
    "sensers": "sensors",
    "sensros": "sensors",
    "temprature": "temperature",
    "tempurature": "temperature",
    "temperture": "temperature",
    "temparature": "temperature",
    "pressre": "pressure",
    "presure": "pressure",
    "pressuer": "pressure",
    "degradaton": "degradation",
    "degridation": "degradation",
    "degration": "degradation",
    "degradtion": "degradation",
    "maintenence": "maintenance",
    "maintanance": "maintenance",
    "maintainance": "maintenance",
    "maintinance": "maintenance",
    "predictin": "prediction",
    "prediciton": "prediction",
    "predicton": "prediction",
    "predicitons": "predictions",
    "inspction": "inspection",
    "insepction": "inspection",
    "conditon": "condition",
    "condtion": "condition",
    "monitering": "monitoring",
    "montoring": "monitoring",
    "uncerainty": "uncertainty",
    "uncertanty": "uncertainty",
    "intervl": "interval",
    "inteval": "interval",
    "overhal": "overhaul",
    "overhual": "overhaul",
    "vibraton": "vibration",
    "vibraion": "vibration",
    "lubricaton": "lubrication",
    "borecsope": "borescope",
    "boroscope": "borescope",
    "remaning": "remaining",
    "remianing": "remaining",
    "usful": "useful",
    "usefull": "useful",
    "cyles": "cycles",
    "cycls": "cycles",
    "acuracy": "accuracy",
    "accurcy": "accuracy",
    "prognostcs": "prognostics",
    "prognstic": "prognostic",
    "exhausts": "exhaust",
    "combuster": "combustor",
    "effiency": "efficiency",
    "efficency": "efficiency",
    "impove": "improve",
    "imporve": "improve",
}

# Unambiguous RUL spelling variants (always clearly RUL, never English word "rules")
_EXPLICIT_RUL_TYPO_RE = re.compile(
    r"\b(?:r\.u\.l\.?|ruls|rull|rull's|ruls'|remaining\s+useful\s+live|remaining\s+usefull?\s+lif)\b",
    flags=re.IGNORECASE,
)

# Literal "rules" negative-guard patterns — NEVER rewrite these to RUL!
_LITERAL_RULES_GUARD_RE = re.compile(
    r"\b(?:"
    r"faa\s+rules?|aviation\s+rules?|safety\s+rules?|regulatory\s+rules?|regulation\s+rules?|"
    r"airworthiness\s+rules?|inspection\s+rules?|maintenance\s+rules?|operating\s+rules?|"
    r"ground\s+rules?|flight\s+rules?|rules?\s+of\s+thumb|rules?\s+and\s+regulations?|"
    r"association\s+rules?|fuzzy\s+rules?|decision\s+rules?|prognostic\s+rules?|"
    r"expert\s+rules?|inference\s+rules?|production\s+rules?|business\s+rules?|"
    r"rule[\s\-]based|if[\s\-]then\s+rules?|follow(?:ing)?\s+the\s+rules?|"
    r"comply\s+with\s+rules?|violation\s+of\s+rules?"
    r")\b",
    flags=re.IGNORECASE,
)

# Contextual patterns where "rule" / "rules" almost certainly means "RUL" when engine/RUL context exists
_CONTEXTUAL_RULES_AS_RUL_RE = re.compile(
    r"\b(?:"
    r"(?:improve|extend|increase|preserve|prolong|maximize|boost|raise|better|higher|longer|predict|estimate|explain|interpret|check|calculate|compute|understand|why\s+is)\s+(?:the\s+|this\s+|its\s+|my\s+|our\s+)?rules?(?:\s+(?:of|for|on)\s+(?:this|my|the|our|that)\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|\s+(?:prediction|estimate|value|interval|trend|slope|drop|score|cycles?))?|"
    r"(?:this|my|the|our|that)\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine(?:'s)?\s+rules?|"
    r"engine\s+#?\d+\s+rules?|"
    r"rules?\s+(?:of|for)\s+(?:this|my|the|our|that)\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|"
    r"rules?\s+(?:of|for)\s+engine\s+#?\d+|"
    r"predicted\s+rules?|remaining\s+rules?|current\s+rules?|saved\s+rules?|low\s+rules?|rules?\s+(?:prediction|interval|trend|drop|decreased|dropped|changed)"
    r")\b",
    flags=re.IGNORECASE,
)

# Pronouns & engine/conversation coreference triggers (includes "this aero engine", "this turbofan", etc.)
_COREF_RE = re.compile(
    r"\b(?:"
    r"it|its|this\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|"
    r"that\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|"
    r"my\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|"
    r"our\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|"
    r"the\s+(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine|"
    r"this\s+turbofan|that\s+turbofan|this\s+unit|the\s+unit|"
    r"that\s+sensor|this\s+sensor|those\s+sensors|these\s+sensors|the\s+drifting\s+sensors?|"
    r"previous\s+prediction|last\s+prediction|earlier\s+prediction|this\s+prediction|the\s+prediction|"
    r"predicted\s+rul|current\s+rul|saved\s+rul|the\s+interval|this\s+interval|"
    r"that\s+fault|this\s+fault|that\s+issue|this\s+issue|above|earlier|previous|"
    r"uploaded\s+pdf|this\s+pdf|that\s+pdf|the\s+pdf|this\s+document|the\s+document|attached\s+file"
    r")\b",
    flags=re.IGNORECASE,
)

# Intent classification patterns
_POST_MAINT_EXACT_RUL_RE = re.compile(
    r"(?:"
    r"how\s+many\s+(?:more\s+|extra\s+|additional\s+)?(?:cycles?|hours?)\s+(?:will|would|can|does)\b|"
    r"(?:exact|new|resulting|post[\s\-]maintenance|after[\s\-]maintenance|after\s+overhaul|after\s+washing|after\s+cleaning|after\s+repair|after\s+inspection)\s+(?:rul|remaining\s+useful\s+life)|"
    r"(?:rul|remaining\s+useful\s+life)\s+(?:be\s+)?after\s+(?:maintenance|overhaul|washing|compressor\s+wash|cleaning|repair|replacing|replacement|bleed|service)|"
    r"(?:increase|gain|add|extend|boost|recover)\s+(?:the\s+|its\s+)?(?:rul|remaining\s+useful\s+life|life)\s+by\s+(?:how\s+many|\d+|exact)|"
    r"if\s+we\s+(?:wash|clean|replace|overhaul|repair|maintain|service).{0,60}(?:how\s+many|what\s+will\s+(?:the\s+|its\s+)?(?:new\s+)?(?:rul|remaining\s+useful\s+life)|increase|add|gain)"
    r")",
    flags=re.IGNORECASE,
)

_IMPROVE_MODEL_ACCURACY_RE = re.compile(
    r"(?:"
    r"(?:improve|increase|boost|enhance|optimize|reduce\s+error\s+in|make\s+more\s+accurate)\s+(?:the\s+|our\s+|this\s+)?(?:tcn|model|prediction|predictions|forecast|prognostic\s+model|rul\s+prediction|rul\s+model|rul\s+estimate|estimator|accuracy|rmse|mae|precision|calibration|uncertainty|confidence\s+interval|prediction\s+interval)|"
    r"(?:narrow|tighten|reduce)\s+(?:the\s+)?(?:prediction\s+interval|conformal\s+interval|uncertainty|error|rmse|mae)|"
    r"(?:better|more\s+accurate)\s+(?:tcn|rul\s+prediction|model|predictions|forecasts)|"
    r"how\s+(?:can\s+we|do\s+we|to)\s+(?:retrain|fine[\s\-]?tune|calibrate|improve)\s+(?:the\s+)?(?:tcn|neural\s+network|model)"
    r")",
    flags=re.IGNORECASE,
)

_IMPROVE_ENGINE_LIFE_RE = re.compile(
    r"(?:"
    r"(?:improve|extend|increase|preserve|prolong|maximize|protect|sustain|maintain|slow\s+down\s+degradation\s+of|lengthen)\s+(?:the\s+|this\s+|its\s+|my\s+|our\s+)?(?:rul|remaining\s+useful\s+life|useful\s+life|service\s+life|engine\s+life|lifespan|longevity|health)|"
    r"(?:slow|reduce|mitigate|prevent|delay)\s+(?:the\s+|this\s+|its\s+)?(?:degradation|wear|deterioration|hpc\s+degradation|compressor\s+degradation)|"
    r"how\s+(?:can\s+we|do\s+we|to)\s+(?:keep|make)\s+(?:this|the|my|our)?\s*(?:aero[\s\-]?|jet\s+|turbofan\s+|turbine\s+)?engine\s+(?:running\s+longer|last\s+longer|healthy)"
    r")",
    flags=re.IGNORECASE,
)

_MAINTENANCE_REC_RE = re.compile(
    r"\b(?:maintenance|inspect|inspection|inspections|borescope|check|checks|action|actions|recommend|recommendations|preventive|predictive|overhaul|schedule|next\s+step|next\s+steps|what\s+should\s+we\s+do|mitigat|condition\s+monitoring|monitoring)\b",
    flags=re.IGNORECASE,
)

_PREDICTION_EXPLAIN_RE = re.compile(
    r"\b(?:predicted\s+rul|rul\s+prediction|prediction\s+interval|conformal|lower\s+bound|upper\s+bound|uncertainty|ood|out[\s\-]of[\s\-]distribution|in[\s\-]distribution|trajectory|slope|degradation\s+rate|previous\s+prediction|last\s+prediction|checkpoint|ensemble|tcn[\s\-]?40|tcn[\s\-]?60|risk\s+tier|risk\s+level|why\s+is\s+(?:the\s+|its\s+)?rul|feature\s+importance|important\s+feature|influential\s+feature|most\s+influential|attribution|shap|integrated\s+gradients)\b",
    flags=re.IGNORECASE,
)


@dataclass
class QueryRewriteResult:
    """Structured output of single-query context-aware rewriting."""
    original_query: str
    normalized_query: str
    rewritten_query: str
    was_rewritten: bool
    intent: str
    typo_resolutions: List[Dict[str, str]] = field(default_factory=list)
    resolved_referents: List[str] = field(default_factory=list)
    mentioned_sensors: List[str] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    guidance_note_for_llm: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _apply_safe_spelling_corrections(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Fix obvious aerospace/prognostics typos while preserving casing/punctuation."""
    resolutions: List[Dict[str, str]] = []

    def _sub_word(m: re.Match) -> str:
        tok = m.group(0)
        low = tok.lower()
        if low in _SAFE_SPELLING_MAP:
            corr = _SAFE_SPELLING_MAP[low]
            resolutions.append({
                "from": tok,
                "to": corr,
                "reason": "Technical spelling normalization",
            })
            if tok.isupper():
                return corr.upper()
            if tok[0].isupper():
                return corr.capitalize()
            return corr
        return tok

    out = re.sub(r"\b[A-Za-z]+\b", _sub_word, text)

    # Also fix unambiguous RUL typos like "ruls", "rull", "r.u.l.", "remaining useful lif"
    def _sub_rul_typo(m: re.Match) -> str:
        tok = m.group(0)
        resolutions.append({
            "from": tok,
            "to": "RUL (Remaining Useful Life)",
            "reason": "Unambiguous RUL spelling typo",
        })
        return "RUL"

    out = _EXPLICIT_RUL_TYPO_RE.sub(_sub_rul_typo, out)
    return out, resolutions


def _has_recent_rul_context(
    active_engine_ctx: Optional[Dict[str, Any]],
    active_prediction: Optional[Dict[str, Any]],
    recent_messages: Optional[List[Dict[str, Any]]],
) -> bool:
    """Return True if an engine prediction is active or recent chat clearly discusses RUL."""
    if active_engine_ctx is not None or active_prediction is not None:
        return True
    if recent_messages:
        recent_blob = " ".join((m.get("content") or "") for m in recent_messages[-4:])
        if re.search(r"\b(rul|remaining\s+useful\s+life|fd001|c-?mapss|tcn|conformal|engine\s+#?\d+)\b", recent_blob, re.I):
            return True
    return False


def _detect_mentioned_sensors(text: str) -> List[Dict[str, str]]:
    """Detect explicit sensor IDs (`sensor_11`, `sensor 11`, `s11`, `Ps30`, `T50`, `EGT`, etc.)."""
    found: List[Dict[str, str]] = []
    seen = set()

    # Match `sensor_11`, `sensor 11`, `s11`
    for m in re.finditer(r"\b(?:sensor[_\s]?|s)(\d{1,2})\b", text, flags=re.IGNORECASE):
        sid = f"sensor_{int(m.group(1))}"
        if sid in SENSOR_ALIAS_MAP and sid not in seen:
            seen.add(sid)
            found.append({"sensor": sid, **SENSOR_ALIAS_MAP[sid]})

    # Match C-MAPSS physical symbols (`Ps30`, `T30`, `T50`, `P30`, `Nc`, `Nf`, `BPR`, `htBleed`, `W31`, `W32`, `phi`)
    for sym_l, sid in _SYMBOL_TO_SENSOR.items():
        if sid in seen:
            continue
        # Require exact word match; for short 2-letter symbols (Nf/Nc) require case match or sensor context
        if len(sym_l) <= 2:
            if re.search(rf"\b{re.escape(SENSOR_ALIAS_MAP[sid]['symbol'])}\b", text):
                seen.add(sid)
                found.append({"sensor": sid, **SENSOR_ALIAS_MAP[sid]})
        else:
            if re.search(rf"\b{re.escape(sym_l)}\b", text, flags=re.IGNORECASE):
                seen.add(sid)
                found.append({"sensor": sid, **SENSOR_ALIAS_MAP[sid]})

    # Special common alias: EGT -> sensor_4 (T50)
    if "sensor_4" not in seen and re.search(r"\begt\b|exhaust\s+gas\s+temperature", text, flags=re.IGNORECASE):
        seen.add("sensor_4")
        found.append({"sensor": "sensor_4", **SENSOR_ALIAS_MAP["sensor_4"]})

    return found


def _check_vague_unanchored_query(
    q: str,
    has_engine: bool,
    recent_messages: Optional[List[Dict[str, Any]]],
    attachments: Optional[List[Dict[str, Any]]],
) -> Optional[str]:
    """
    Detect genuinely unresolvable underspecified follow-ups (e.g., "Why did it drop?"
    or "How can we improve the rules?") when NO active engine context and NO prior
    conversation context exist to disambiguate them.
    """
    has_history = bool(recent_messages and len(recent_messages) > 0)
    has_att = bool(attachments and len(attachments) > 0)
    low = q.lower().strip()

    # Case 1: Ambiguous "rules" with NO active engine / RUL context and NO literal regulatory qualifier
    if re.search(r"\brules?\b", low) and not _LITERAL_RULES_GUARD_RE.search(low):
        if not has_engine and not has_history:
            if re.search(r"\b(improve|extend|increase|check|predict|what\s+are|explain)\s+(?:the\s+|our\s+|my\s+)?rules?\b", low):
                return (
                    "Could you clarify what you mean by **\"rules\"**?\n"
                    "1. **Remaining Useful Life (RUL)** of a specific aero engine (if so, please select an engine or upload its sensor CSV first), or\n"
                    "2. **Improving the TCN RUL prediction model's accuracy**, or\n"
                    "3. **FAA maintenance/inspection rules or rule-based diagnostic methods**?"
                )

    # Case 2: Bare pronoun-only follow-up with zero active engine, zero chat history, zero attachments
    if not has_engine and not has_history and not has_att:
        if len(low.split()) <= 10 and re.search(r"\b(it|its|that\s+engine|this\s+engine|this\s+aero\s+engine|that\s+sensor|this\s+prediction|previous\s+prediction)\b", low):
            if not re.search(r"\b(compressor|turbine|egt|fadec|bearing|chip\s+detector|lubrication|stall|c-?mapss|fd001|tcn|lstm|cnn|faa)\b", low):
                return (
                    "There is no active engine prediction or prior conversation context in this chat yet. "
                    "Please select an engine under **+ → Engine diagnostics**, upload a sensor CSV (**+ → Upload CSV file**), "
                    "or specify which engine, sensor, or turbine subsystem you are asking about."
                )

    return None


def rewrite_query_with_context(
    user_query: str,
    active_engine_ctx: Optional[Dict[str, Any]] = None,
    active_prediction: Optional[Dict[str, Any]] = None,
    recent_messages: Optional[List[Dict[str, Any]]] = None,
    attachments: Optional[List[Dict[str, Any]]] = None,
) -> QueryRewriteResult:
    """
    Context-aware single-query rewriter executed BEFORE frozen Configuration A
    retrieval. Preserves `original_query` and produces ONE focused retrieval
    query alongside intent classification, typo audit trail, and optional
    clarification request.
    """
    orig = (user_query or "").strip()
    if not orig:
        return QueryRewriteResult(
            original_query="",
            normalized_query="",
            rewritten_query="",
            was_rewritten=False,
            intent="general_technical",
        )

    has_engine = active_engine_ctx is not None
    has_rul_ctx = _has_recent_rul_context(active_engine_ctx, active_prediction, recent_messages)

    # Step 1: Safe aerospace/prognostic spelling normalization
    norm_q, typo_resolutions = _apply_safe_spelling_corrections(orig)

    # Step 2: Check for genuinely ambiguous / unanchored queries needing clarification
    clarification_q = _check_vague_unanchored_query(
        norm_q, has_engine=has_engine, recent_messages=recent_messages, attachments=attachments
    )
    if clarification_q is not None:
        return QueryRewriteResult(
            original_query=orig,
            normalized_query=norm_q,
            rewritten_query=norm_q,
            was_rewritten=(norm_q != orig),
            intent="needs_clarification",
            typo_resolutions=typo_resolutions,
            needs_clarification=True,
            clarification_question=clarification_q,
            guidance_note_for_llm="Query is genuinely ambiguous without active engine context; ask the user for clarification.",
        )

    # Step 3: Context-sensitive "rules" -> "RUL (Remaining Useful Life)" disambiguation
    # NEVER rewrite literal regulatory/prognostic/safety rules!
    resolved_rules_as_rul = False
    if re.search(r"\brules?\b", norm_q, flags=re.IGNORECASE) and not _LITERAL_RULES_GUARD_RE.search(norm_q):
        if has_rul_ctx and _CONTEXTUAL_RULES_AS_RUL_RE.search(norm_q):
            def _sub_rules_to_rul(m: re.Match) -> str:
                tok = m.group(0)
                typo_resolutions.append({
                    "from": tok,
                    "to": "RUL (Remaining Useful Life)",
                    "reason": "Active engine/RUL conversation context with engine-life phrasing",
                })
                return "RUL (Remaining Useful Life)"

            norm_q = re.sub(r"\brules?\b", _sub_rules_to_rul, norm_q, count=1, flags=re.IGNORECASE)
            resolved_rules_as_rul = True

    # Step 4: Detect mentioned C-MAPSS sensors and active engine metadata
    mentioned_sensors = _detect_mentioned_sensors(norm_q)
    mentioned_sensor_labels = [f"{s['sensor']} ({s['symbol']})" for s in mentioned_sensors]

    eid = active_engine_ctx.get("engine_id") if active_engine_ctx else None
    cur_cyc = active_engine_ctx.get("selected_cycle") if active_engine_ctx else None
    pred_rul = (
        active_prediction.get("pred_rul_cycles")
        if (active_prediction and active_prediction.get("success"))
        else None
    )
    trends = (active_engine_ctx.get("sensor_trends") or []) if active_engine_ctx else []
    subsystems: List[str] = []
    for t in trends[:4]:
        sub = t.get("subsystem")
        if sub and sub not in subsystems:
            subsystems.append(sub)
    top_sensor_strs = [
        f"{t.get('symbol')} ({t.get('sensor')} {t.get('description', '')})".strip()
        for t in trends[:3]
        if t.get("symbol")
    ]

    # Step 5: Classify user intent accurately (order matters!)
    explicit_engine_ref = bool(_COREF_RE.search(norm_q) or re.search(r"\bengine\s+#?\d+\b", norm_q, re.I))
    is_literal_regulatory = bool(_LITERAL_RULES_GUARD_RE.search(norm_q))

    if _POST_MAINT_EXACT_RUL_RE.search(norm_q):
        intent = "unsupported_post_maintenance_rul"
    elif _IMPROVE_MODEL_ACCURACY_RE.search(norm_q):
        intent = "improve_tcn_model_accuracy"
    elif _IMPROVE_ENGINE_LIFE_RE.search(norm_q):
        intent = "improve_physical_engine_life"
    elif mentioned_sensors:
        intent = "sensor_specific"
    elif _MAINTENANCE_REC_RE.search(norm_q) and explicit_engine_ref and not is_literal_regulatory:
        intent = "maintenance_recommendations"
    elif _PREDICTION_EXPLAIN_RE.search(norm_q) and (has_engine or has_rul_ctx) and not is_literal_regulatory:
        intent = "prediction_explanation"
    else:
        intent = "general_technical"

    # Step 6: Build SINGLE focused retrieval query (NO multi-query decomposition!)
    resolved_referents: List[str] = []
    rewritten_q = norm_q
    was_rewritten = (norm_q != orig)

    if has_engine and _COREF_RE.search(orig):
        ref_desc = f"Engine #{eid}" if eid is not None else "active engine"
        if cur_cyc is not None:
            ref_desc += f", cycle {cur_cyc}"
        if pred_rul is not None:
            ref_desc += f", predicted RUL {pred_rul} cycles"
        resolved_referents.append(f"active engine reference -> {ref_desc}")

    # Task 3: Maintenance / physical life-preservation retrieval alignment
    # Craft ONE targeted query hitting FAA condition monitoring / inspection / compressor performance
    # AND PDM degradation / preventive & predictive maintenance — avoiding fuel-control trim leakage!
    if intent == "improve_physical_engine_life":
        rewritten_q = (
            "turbine engine condition monitoring programs compressor degradation performance "
            "preventive maintenance predictive maintenance engine checks inspection principles "
            "sensor trend monitoring operating conditions remaining useful life"
        )
        was_rewritten = True

    elif intent == "unsupported_post_maintenance_rul":
        sub_hint = "high-pressure compressor (HPC)" if not subsystems else ", ".join(subsystems[:2])
        rewritten_q = (
            f"turbofan engine condition monitoring predictive maintenance preventive maintenance "
            f"remaining useful life RUL uncertainty {sub_hint} degradation run-to-failure C-MAPSS limitations"
        )
        was_rewritten = True

    elif intent == "improve_tcn_model_accuracy":
        rewritten_q = (
            f"{norm_q} deep learning TCN remaining useful life RUL prediction accuracy "
            f"C-MAPSS FD001 uncertainty estimation time window sensor feature selection"
        )
        was_rewritten = True

    elif intent == "maintenance_recommendations" and has_engine:
        sub_hint = "high-pressure compressor (HPC)" if not subsystems else ", ".join(subsystems[:2])
        rewritten_q = (
            f"{norm_q} turbofan {sub_hint} degradation condition monitoring "
            f"turbine engine checks borescope inspection preventive predictive maintenance"
        )
        was_rewritten = True

    elif intent == "sensor_specific":
        sensor_expansions = [
            f"{s['sensor']} {s['symbol']} {s['desc']} {s['subsystem']}"
            for s in mentioned_sensors[:3]
        ]
        ctx_bits = []
        if has_engine and eid is not None:
            ctx_bits.append(f"C-MAPSS FD001 turbofan Engine #{eid}")
        ctx_bits.extend(sensor_expansions)
        rewritten_q = f"{norm_q} ({'; '.join(ctx_bits)})"
        resolved_referents.extend(sensor_expansions)
        was_rewritten = True

    elif _COREF_RE.search(norm_q):
        hints: List[str] = []
        if has_engine:
            if eid is not None:
                hints.append(f"C-MAPSS FD001 turbofan Engine #{eid}")
            if subsystems:
                hints.append("subsystems: " + ", ".join(subsystems[:2]))
            if top_sensor_strs and re.search(r"\b(sensor|trend|drift|unusual|why|cause|degrad|important|feature|explain)\b", norm_q, re.I):
                hints.append("observed sensors: " + ", ".join(top_sensor_strs[:2]))
        if pred_rul is not None:
            hints.append(f"RUL prediction {pred_rul} cycles")
        if attachments and re.search(r"\b(pdf|document|file|uploaded|attached)\b", norm_q, re.I):
            pdfs = [a["original_filename"] for a in attachments if a.get("file_type") == "pdf"]
            if pdfs:
                hints.append(f"uploaded PDF {pdfs[-1]}")
                resolved_referents.append(f"PDF reference -> {pdfs[-1]}")
        if not hints and recent_messages:
            prev_users = [m["content"] for m in recent_messages if m.get("role") == "user"]
            if prev_users:
                prev_q = " ".join(prev_users[-1].split())[:140]
                hints.append(f"prior topic: {prev_q}")
                resolved_referents.append(f"follow-up -> {prev_q[:80]}")
        if hints:
            rewritten_q = f"{norm_q} ({'; '.join(hints)})"
            was_rewritten = True

    # Step 7: Build structured LLM guidance note for engine-specific & epistemically grounded reasoning
    guidance_parts: List[str] = []
    is_followup_turn = bool(recent_messages and len(recent_messages) >= 2)
    wants_full_recap = bool(re.search(r"\b(full\s+report|complete\s+report|recap\s+everything|entire\s+summary|summarize\s+everything)\b", norm_q, re.I))
    if is_followup_turn and not wants_full_recap:
        guidance_parts.append(
            "FOLLOW-UP CONCISENESS: This is a follow-up question in an existing conversation. "
            "Do NOT repeat the entire engine diagnostic report. Anchor briefly to the active engine's relevant "
            "metric(s) in 1-2 lines and focus directly on answering the user's specific follow-up question."
        )

    if resolved_rules_as_rul:
        eng_lbl = f"Engine #{eid}" if eid is not None else "the active engine"
        guidance_parts.append(
            f"CONTEXTUAL TYPO RESOLUTION: The user wrote '{orig}' in an active engine RUL context. "
            f"Start by briefly confirming that you are interpreting 'rules' as Remaining Useful Life (RUL) "
            f"for {eng_lbl}, while noting they can clarify if they instead meant FAA regulatory rules or TCN model rules."
        )
    elif typo_resolutions:
        pairs = ", ".join(f"'{r['from']}'->'{r['to']}'" for r in typo_resolutions[:3])
        guidance_parts.append(f"NORMALIZED TYPOS: {pairs}.")

    if intent == "improve_physical_engine_life":
        guidance_parts.append(
            "INTENT: Improving/preserving the PHYSICAL ENGINE'S REMAINING USEFUL LIFE (NOT neural-network architecture tuning). "
            "Anchor concisely to the active saved engine (ID, cycle, RUL, 95% interval, slope, OOD, FD001 scope). "
            "Provide a clean, scannable Markdown table connecting each important sensor's: (1) name & physical meaning, "
            "(2) observed trend & drift magnitude, (3) real TCN XAI attribution (if available — explicitly NOT fault probability), "
            "(4) relevant component/monitoring area, (5) supporting source [E#] (STRICTLY distinguishing FAA vs PDM — NEVER label PDM-only info as FAA guidance!), "
            "and (6) interpretation limitations. Briefly distinguish preserving physical life from improving TCN accuracy. "
            "NEVER promise additional RUL cycles or prescribe physical hardware adjustments from simulated C-MAPSS data."
        )
    elif intent == "improve_tcn_model_accuracy":
        guidance_parts.append(
            "INTENT: Improving TCN RUL PREDICTION MODEL ACCURACY / UNCERTAINTY (NOT physical engine hardware life). "
            "Prioritize prediction metrics, exact ensemble aggregation (0.3458 * TCN-40 + 0.6542 * TCN-60), conformal interval "
            "calibration, early-cycle windowing limits, OOD assessment, and FD001 training data scope. "
            "Clearly distinguish improving forecast accuracy from extending physical engine life."
        )
    elif intent == "unsupported_post_maintenance_rul":
        guidance_parts.append(
            "INTENT: User is requesting an EXACT POST-MAINTENANCE RUL or exact cycle gain after a maintenance action. "
            "YOU MUST APPROPRIATELY ABSTAIN from giving any numerical post-maintenance RUL or cycle increase: state clearly "
            "that neither the FD001 run-to-failure TCN nor the retrieved FAA/PDM sources provide a validated maintenance-intervention "
            "effect model to quantify post-maintenance cycle gains. Concisely cite the active engine's current saved RUL/intervals "
            "and documented condition-monitoring principles without labeling PDM-only passages as FAA guidance."
        )
    elif intent == "maintenance_recommendations":
        guidance_parts.append(
            "INTENT: Engine-specific maintenance & inspection guidance. Prioritize relevant maintenance/condition-monitoring "
            "principles and provide a clean sensor-level table/breakdown connecting sensor meaning, observed trend & drift, "
            "real TCN XAI attribution (if available — NOT fault probability), monitoring area, supporting source [E#] "
            "(NEVER label PDM-only passages as FAA guidance!), and limitations. Never prescribe physical adjustments or "
            "claim exact RUL cycle gains from simulated C-MAPSS data."
        )
    elif intent == "sensor_specific":
        guidance_parts.append(
            f"INTENT: Sensor-specific interpretation ({', '.join(mentioned_sensor_labels)}). "
            "Focus directly on the requested sensor(s): physical meaning, observed trend & drift magnitude, real TCN XAI "
            "attribution (if available — NOT fault probability), relevant component/monitoring area, supporting source [E#] "
            "(strictly distinguishing FAA vs PDM), and limitations (drift != physical fault proof)."
        )
    elif intent == "prediction_explanation" and has_engine:
        guidance_parts.append(
            "INTENT: Engine-specific prediction, ensemble calculation, or uncertainty explanation. Prioritize prediction metrics, "
            "exact ensemble weights & formula (0.3458 * TCN-40 + 0.6542 * TCN-60), calibrated 90%/95% intervals, RUL slope, "
            "early-cycle windowing policy (cycles < 30 excluded), OOD status, and XAI attribution (only if present; NOT fault probability)."
        )

    return QueryRewriteResult(
        original_query=orig,
        normalized_query=norm_q,
        rewritten_query=rewritten_q,
        was_rewritten=was_rewritten,
        intent=intent,
        typo_resolutions=typo_resolutions,
        resolved_referents=resolved_referents,
        mentioned_sensors=mentioned_sensor_labels,
        needs_clarification=False,
        clarification_question=None,
        guidance_note_for_llm="\n".join(guidance_parts),
    )
