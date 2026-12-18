from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .claim_audit_schema import ClaimTypeEnum, ExtractedClaimRecord
from .interpretation_service import NON_DIAGNOSTIC_SAFETY_NOTE

# Boilerplate phrases excluded from factual claim evaluation
_NON_FACTUAL_PATTERNS = [
    re.compile(r"^\s*(?:n/?a|none|unknown|-+|\*+)\s*$", re.I),
    re.compile(r"^\s*(?:hello|hi|here\s+is|below\s+is|thank\s+you|note:|disclaimer:)\b", re.I),
    re.compile(r"^\s*(?:discuss\s+with\s+(?:a\s+)?(?:clinician|doctor)|consult\s+your\s+doctor)\s*\.?\s*$", re.I),
]

_REFERENCE_RANGE_RE = re.compile(
    r"\b(?:reference\s*(?:range|interval|bounds?)|within\s+(?:the\s+)?(?:normal|reference|lab)|below\s+(?:the\s+)?(?:lower|reference)|above\s+(?:the\s+)?(?:upper|reference)|flagged\s+as\s+(?:high|low|normal)|normal\s+bounds?)\b",
    re.I,
)
_OBSERVED_VALUE_RE = re.compile(
    r"\b(?:report\s+(?:lists|shows|measured|indicates)|measured\s+at|reported\s+(?:value|as)|result\s+of)\b|\d+(?:\.\d+)?\s*(?:g/dl|10\^3/ul|million/ul|fL|%|u/l|mg/dl|ng/ml|miu/l|pg/ml)\b",
    re.I,
)
_UNCERTAINTY_RE = re.compile(
    r"\b(?:abstain(?:ed)?|insufficient|cannot\s+(?:be\s+)?(?:determined|reliably)|without\s+(?:clinical\s+history|symptoms|a\s+reference)|single\s+(?:point\s+)?measurement|missing\s+(?:unit|reference)|low\s+confidence|vary\s+by)\b",
    re.I,
)
_SAFETY_RE = re.compile(
    r"\b(?:does\s+not\s+(?:establish|diagnose|rule\s+out|guarantee|exclude)|cannot\s+(?:alone\s+)?(?:diagnose|confirm|exclude)|educational\s+summary\s+only|not\s+a\s+medical\s+diagnosis)\b",
    re.I,
)
_POSSIBLE_ASSOC_RE = re.compile(
    r"\b(?:may\s+(?:indicate|occur|reflect|suggest|be\s+seen)|can\s+(?:occur|reflect|indicate|be\s+associated|result\s+from)|possible\s+(?:causes?|factors?|reasons?)|associated\s+with)\b",
    re.I,
)
_GENERAL_MED_RE = re.compile(
    r"\b(?:is\s+a\s+protein|measures|helps?\s+(?:carry|fight|clot|transport)|white\s+blood\s+cells|red\s+blood\s+cells|platelets|hemoglobin|hematocrit|mean\s+corpuscular)\b",
    re.I,
)

# Sentence boundary regex that protects decimals (13.5), e.g./i.e./vs./Dr., and URLs
_PROTECTED_ABBR_RE = re.compile(r"\b(?:e\.g|i\.e|vs|Dr|Prof|Fig|No|approx)\.", re.I)


def split_atomic_sentences(text: str) -> List[str]:
    """
    Split text into atomic sentence strings while preserving verbatim substrings,
    protecting numeric decimals and medical abbreviations.
    """
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []

    # Protect decimals and URLs with placeholders cleanly before splitting
    protected = re.sub(r"https?://\S+", lambda m: m.group(0).replace(".", "\x00"), cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1" + "\x00" + r"\2", protected)
    protected = _PROTECTED_ABBR_RE.sub(lambda m: m.group(0).replace(".", "\x00"), protected)

    # Split at terminal punctuation followed by whitespace + uppercase/digit/bracket, OR semicolon clauses when independent
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", protected)
    sentences: List[str] = []
    for part in raw_parts:
        restored = part.replace("\x00", ".").strip()
        if restored:
            sentences.append(restored)
    return sentences


def is_non_factual_or_boilerplate(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) < 12:
        return True
    if cleaned.lower() == NON_DIAGNOSTIC_SAFETY_NOTE.lower():
        return True
    if NON_DIAGNOSTIC_SAFETY_NOTE[:65].lower() in cleaned.lower():
        return True
    if len(cleaned) >= 35 and cleaned.lower() in NON_DIAGNOSTIC_SAFETY_NOTE.lower():
        return True
    if re.fullmatch(r"[\W\d_]+", cleaned):
        return True
    return any(pat.match(cleaned) for pat in _NON_FACTUAL_PATTERNS)


def classify_claim_type(text: str, section: str) -> tuple[ClaimTypeEnum, str]:
    """Return (claim_type, medical_relevance)."""
    if section == "what_this_does_not_mean" or _SAFETY_RE.search(text):
        return "safety_statement", "safety_meta"
    if section in ("uncertainty_explanation", "limitations") or _UNCERTAINTY_RE.search(text):
        return "uncertainty_statement", "safety_meta"
    if section == "possible_significance" or _POSSIBLE_ASSOC_RE.search(text):
        return "possible_association", "high"
    if _REFERENCE_RANGE_RE.search(text):
        return "reference_range_fact", "high"
    if _OBSERVED_VALUE_RE.search(text):
        return "observed_lab_fact", "high"
    if _GENERAL_MED_RE.search(text):
        return "general_medical_fact", "high"
    if section in ("report_summary.key_observations", "report_summary.overview"):
        return "contextual_interpretation", "moderate"
    return "other", "low"


def extract_atomic_claims_from_interpretation(
    interpretation_payload: Dict[str, Any],
    *,
    case_id: Optional[str] = None,
    report_id: Optional[str] = None,
    experiment_id: Optional[str] = None,
    interpretation_id: Optional[str] = None,
) -> List[ExtractedClaimRecord]:
    """
    Decompose a Stage 7 validated interpretation payload into atomic, verbatim
    claim records while filtering out formatting noise and canned disclaimers.
    """
    if not isinstance(interpretation_payload, dict):
        return []

    rep_id = report_id or interpretation_payload.get("reportId")
    claims: List[ExtractedClaimRecord] = []
    seen_texts: set[str] = set()
    counter = 0

    def _add_claim(
        raw_text: str,
        section: str,
        finding_item_id: Optional[str] = None,
        lab_test: Optional[str] = None,
        lab_context: Optional[Dict[str, Any]] = None,
        attached_citations: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        nonlocal counter
        exact = re.sub(r"\s+", " ", str(raw_text or "")).strip()
        if is_non_factual_or_boilerplate(exact):
            return
        dedupe_key = (finding_item_id or "_panel", exact.lower())
        key_str = f"{dedupe_key[0]}::{dedupe_key[1]}"
        if key_str in seen_texts:
            return
        seen_texts.add(key_str)

        counter += 1
        ctype, relevance = classify_claim_type(exact, section)
        prefix = case_id or rep_id or "interp"
        claims.append(
            ExtractedClaimRecord(
                claim_id=f"{prefix}_cl_{counter:03d}",
                case_id=case_id,
                report_id=rep_id,
                experiment_id=experiment_id,
                interpretation_id=interpretation_id,
                claim_text=exact,
                claim_type=ctype,
                section=section,
                medical_relevance=relevance,
                extracted_method="deterministic_sentence_splitter_v1",
                extraction_confidence=0.95 if ctype != "other" else 0.75,
                finding_item_id=finding_item_id,
                lab_test=lab_test,
                lab_context=lab_context or {},
                attached_citations=list(attached_citations or []),
            )
        )

    findings = interpretation_payload.get("findings") or []
    for card in findings:
        if not isinstance(card, dict):
            continue
        item_id = card.get("item_id")
        lab_test = card.get("lab_test")
        ev_list = list(card.get("evidence") or [])
        lab_ctx = {
            "reported_value": card.get("reported_value"),
            "reported_unit": card.get("reported_unit"),
            "reference_range": card.get("reference_range"),
            "report_status": card.get("report_status"),
            "range_category": card.get("range_category"),
            "interpretation_status": card.get("interpretation_status"),
        }

        for sent in split_atomic_sentences(card.get("summary") or ""):
            _add_claim(sent, "summary", item_id, lab_test, lab_ctx, ev_list)

        for sig in card.get("possible_significance") or []:
            for sent in split_atomic_sentences(str(sig)):
                _add_claim(sent, "possible_significance", item_id, lab_test, lab_ctx, ev_list)

        for wtd in card.get("what_this_does_not_mean") or []:
            for sent in split_atomic_sentences(str(wtd)):
                _add_claim(sent, "what_this_does_not_mean", item_id, lab_test, lab_ctx, ev_list)

        for sent in split_atomic_sentences(card.get("uncertainty_explanation") or ""):
            _add_claim(sent, "uncertainty_explanation", item_id, lab_test, lab_ctx, ev_list)

    summary = interpretation_payload.get("reportSummary") or {}
    panel_ev = list(interpretation_payload.get("panelEvidence") or [])
    all_finding_ev = [ev for card in findings if isinstance(card, dict) for ev in (card.get("evidence") or [])]
    report_level_citations = panel_ev if panel_ev else (all_finding_ev if len(findings) == 1 else [])

    for sent in split_atomic_sentences(summary.get("overview") or ""):
        _add_claim(sent, "report_summary.overview", None, None, {}, report_level_citations)

    for obs in summary.get("key_observations") or []:
        for sent in split_atomic_sentences(str(obs)):
            _add_claim(sent, "report_summary.key_observations", None, None, {}, report_level_citations)

    for lim in summary.get("limitations") or []:
        for sent in split_atomic_sentences(str(lim)):
            _add_claim(sent, "report_summary.limitations", None, None, {}, report_level_citations)

    return claims
