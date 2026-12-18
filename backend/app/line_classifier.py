from __future__ import annotations

import re
from typing import Any, Dict, Optional

from .lab_terminology import (
    QUALITATIVE_RESULT_TOKENS,
    find_word_boundary_lab_alias,
    is_flag_word_as_test_name,
    normalize_lab_test_name,
)

DOCUMENT_CATEGORIES = (
    "lab_result",
    "patient_metadata",
    "facility_metadata",
    "date_or_timestamp",
    "contact_information",
    "document_header",
    "document_footer",
    "comment_or_interpretive_text",
    "ambiguous",
    "unknown",
)

# Generalizable structural markers across hospitals, diagnostic centers, and clinics
_ADDRESS_KEYWORDS_RE = re.compile(
    r"\b(?:street|st\.|road|rd\.|avenue|ave\.|boulevard|blvd|lane|ln\.|drive|dr\.|"
    r"nagar|colony|sector|phase|block|floor|ward|suite|apt|apartment|building|plaza|"
    r"pincode|pin\s*code|zip\s*code|postal|district|state|city|town|village|near|opp\.?|opposite)\b",
    re.I,
)
_POSTAL_CODE_RE = re.compile(r"\b(?:\d{5}(?:-\d{4})?|\d{6})\b")
_EMAIL_OR_URL_RE = re.compile(r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|https?://|www\.)", re.I)
_PHONE_RE = re.compile(
    r"(?:\b(?:tel|phone|ph|mob|mobile|fax|helpline|contact)\s*[:.#-]?\s*[+\d(]|\+\d{1,3}[\s\-]?\d{6,12}\b|\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}\b)",
    re.I,
)
_DATE_OR_TIME_RE = re.compile(
    r"(?:\b(?:collected|received|reported|printed|generated|verified|sampled|dob|date\s+of\s+birth|report\s+date|sample\s+date|date)\b|"
    r"^\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}(?:\s+\d{1,2}:\d{2}(?:\s*[ap]m)?)?\s*$|"
    r"^\s*\d{4}[/-]\d{1,2}[/-]\d{1,2}(?:\s+\d{1,2}:\d{2})?\s*$|"
    r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|ist|utc|gmt)\b)",
    re.I,
)
_PATIENT_META_RE = re.compile(
    r"^(?:patient\s*(?:name|id|details|info)|pt\.?\s*name|mrn|uhid|reg(?:istration)?\.?\s*(?:no|id|number)|"
    r"lab\s*(?:no|id)|sample\s*(?:id|no|type)|specimen(?:\s*type)?|accession\s*(?:no|id)?|"
    r"age\s*/?\s*(?:sex|gender)|age|sex|gender|dob|ref(?:erred)?\.?\s*by|consultant|physician|ordered\s*by|dr\.?)\b",
    re.I,
)
_FACILITY_META_RE = re.compile(
    r"(?:\b(?:hospital|clinic|medical\s+cent(?:er|re)|diagnostics?|pathology\s+lab|clinical\s+laboratory|"
    r"healthcare|health\s+care|medical\s+college|institute|trust|nursing\s+home|department\s+of|accreditation|nabl|cap\s+accredited|cin\s*:|gstin)\b|"
    r"^(?:laboratory|facility|branch|center|centre|collected\s+at)\s*[:\-])",
    re.I,
)
_HEADER_RE = re.compile(
    r"^(?:test\s*name|parameter|investigation|analyte|observed\s*value|result|units?|reference\s*(?:range|interval)|biological\s*ref|"
    r"complete\s*blood\s*count\s*(?:report)?|hematology\s*report|laboratory\s*report|final\s*report|clinical\s*report)\b",
    re.I,
)
_FOOTER_RE = re.compile(
    r"(?:^\s*page\s+\d+(?:\s+of\s+\d+)?\s*$|"
    r"\b(?:end\s+of\s+report|authorized\s+signatory|verified\s+by|pathologist|lab\s+director|"
    r"electronically\s+signed|disclaimer|sample\s+tested\s+at|bill\s+no|invoice|receipt|amount\s+paid|total\s+charges)\b)",
    re.I,
)
_COMMENT_RE = re.compile(
    r"^(?:note|notes|comment|comments|interpretation|clinical\s+note|remarks|advice|methodology|method)\s*[:\-]",
    re.I,
)

# Strong lab row indicator: unit token or plausible numeric reference interval (excluding phones/dates)
_UNIT_OR_RANGE_HINT_RE = re.compile(
    r"(?:(?<![+\d/\-])\d{1,6}(?:\.\d+)?\s*[-–—~]\s*\d{1,6}(?:\.\d+)?(?![\d/\-])|"
    r"(?:g/dl|g/l|mg/dl|mg/l|mmol/l|umol/l|µmol/l|meq/l|10\^\d+/[uµm]?l|cells/[uµm]?l|fl|pg|%|iu/l|u/l|miu/l|mm/hr|ng/ml))",
    re.I,
)


def classify_document_line(line: str, has_known_lab_alias: Optional[bool] = None) -> Dict[str, Any]:
    """
    Lightweight, deterministic classifier separating laboratory rows from patient/facility metadata,
    addresses, contact details, dates, headers, footers, interpretive notes, and ambiguous fragments.

    Conservative by design: never deletes source transcript text and avoids false metadata suppression
    when clear laboratory test + unit/range structure is present.
    """
    raw = str(line or "").strip()
    if not raw:
        return {"category": "unknown", "confidence": 0.0, "reason": "Empty line."}

    lower = raw.lower()
    has_unit_or_range = bool(_UNIT_OR_RANGE_HINT_RE.search(raw))
    matched_alias = find_word_boundary_lab_alias(raw) if has_known_lab_alias is None else ("known" if has_known_lab_alias else None)

    # 1. Explicit document headers & footers (even if they contain words like "Blood" or "Count")
    if _FOOTER_RE.search(lower) and not has_unit_or_range:
        return {"category": "document_footer", "confidence": 0.9, "reason": "Matches report footer/signatory/billing text."}
    if _HEADER_RE.match(lower) and not re.search(r"\d", raw):
        return {"category": "document_header", "confidence": 0.9, "reason": "Matches section title or column header."}

    # 2. Comments / interpretive narrative blocks
    if _COMMENT_RE.match(lower):
        return {"category": "comment_or_interpretive_text", "confidence": 0.88, "reason": "Narrative report note or methodology comment."}

    # 3. Contact info (phone, email, URL) — unless line ALSO carries explicit lab unit+range
    if (_EMAIL_OR_URL_RE.search(raw) or _PHONE_RE.search(raw)) and not has_unit_or_range:
        return {"category": "contact_information", "confidence": 0.92, "reason": "Contains phone, email, or web address."}

    # 4. Standalone dates / timestamps / sample metadata timestamps
    if _DATE_OR_TIME_RE.search(raw) and not (matched_alias and has_unit_or_range):
        return {"category": "date_or_timestamp", "confidence": 0.9, "reason": "Contains date/timestamp or sample timing metadata."}

    # 5. Patient demographics & identifiers
    if _PATIENT_META_RE.match(lower) and not (matched_alias and has_unit_or_range):
        return {"category": "patient_metadata", "confidence": 0.9, "reason": "Matches patient demographic or specimen identifier."}

    # 6. Facility & address classification (works across varied clinics/hospitals/locations)
    has_addr_kw = bool(_ADDRESS_KEYWORDS_RE.search(lower))
    has_facility_kw = bool(_FACILITY_META_RE.search(lower))
    has_postal = bool(_POSTAL_CODE_RE.search(raw)) and ("," in raw or has_addr_kw or has_facility_kw)
    if (has_facility_kw or has_addr_kw or has_postal) and not (matched_alias and has_unit_or_range):
        if re.match(r"^(?:patient\s+address|home\s+address|residence|address)\b", lower):
            category = "patient_metadata"
        elif has_facility_kw:
            category = "facility_metadata"
        else:
            category = "patient_metadata" if re.search(r"\bapt\b|\bresidence\b", lower) else "facility_metadata"
        return {
            "category": category,
            "confidence": 0.88,
            "reason": "Detected address, postal code, or healthcare facility metadata.",
        }

    # 7. Flag/status-only shifted columns like "High 40 %" or "Normal" or "Low"
    m_num = re.match(
        r"^([A-Za-z][A-Za-z0-9\s/\-().%]{0,45}?)\s*[:=]?\s+"
        r"([<>≤≥~±]?\s*-?\d+(?:\.\d+)?[*#]?)(?:\s+(.*))?$",
        raw,
    )
    if m_num:
        candidate_label = m_num.group(1).strip()
        if is_flag_word_as_test_name(candidate_label):
            return {
                "category": "ambiguous",
                "confidence": 0.75,
                "reason": f"Flag word '{candidate_label}' appeared in test-name position — possible OCR column misalignment.",
                "reasonCode": "possible_flag_as_test_name",
            }
        # Multi-word narrative or non-lab prefix that still starts like "Plot 45" or "House 12"
        _, is_known_alias, _ = normalize_lab_test_name(candidate_label, has_lab_context=has_unit_or_range)
        if not is_known_alias and len(candidate_label.split()) > 5 and not has_unit_or_range:
            return {
                "category": "comment_or_interpretive_text",
                "confidence": 0.7,
                "reason": "Prose-length text containing numbers without lab unit or range.",
            }
        return {"category": "lab_result", "confidence": 0.85 if (is_known_alias or has_unit_or_range) else 0.65, "reason": "Matches structured test-value pattern."}

    # 8. Qualitative test-value line e.g. "Urine Protein Negative" or "HIV Screening Non-reactive"
    qual_pat = "|".join(re.escape(k) for k in sorted(QUALITATIVE_RESULT_TOKENS.keys(), key=len, reverse=True))
    m_qual = re.match(rf"^([A-Za-z][A-Za-z0-9\s/\-().]{{1,45}}?)\s*[:\-]?\s+\b({qual_pat})\b(?:\s+(.*))?$", raw, re.I)
    if m_qual:
        lbl = m_qual.group(1).strip()
        if not is_flag_word_as_test_name(lbl) and len(lbl.split()) <= 5:
            return {"category": "lab_result", "confidence": 0.75, "reason": "Matches qualitative laboratory test and status result."}

    # 9. Standalone known biomarker name alongside digits that failed regex parsing -> ambiguous row
    if matched_alias and re.search(r"\d", raw):
        return {
            "category": "ambiguous",
            "confidence": 0.6,
            "reason": "Known lab term detected with ambiguous or unparseable numeric layout.",
            "reasonCode": "ambiguous_row",
        }

    # 10. Multi-sentence prose comment without digits/units
    if len(raw.split()) >= 8 and raw.endswith("."):
        return {"category": "comment_or_interpretive_text", "confidence": 0.75, "reason": "Explanatory sentence in document."}

    return {"category": "unknown", "confidence": 0.4, "reason": "Unclassified non-tabular text."}
