from __future__ import annotations

import io
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

from .lab_terminology import (
    LAB_TEST_ALIASES,
    QUALITATIVE_RESULT_TOKENS,
    check_value_unit_plausibility,
    is_flag_word_as_test_name,
    normalize_lab_test_name,
)
from .line_classifier import DOCUMENT_CATEGORIES, classify_document_line

_OCR_ENGINE: Optional[RapidOCR] = None

KNOWN_UNITS_PATTERN = (
    r"(?:10\^\d+\s*/\s*[uµm]?L|x?10\s*\^?\s*\d+\s*/\s*[uµm]?L|10\*\d+\s*/\s*[uµm]?L|10\^\d+/mm3|"
    r"[KMG]/[uµm]?L|cells/mcL|cells/uL|cells/cumm|cells/mm3|lakhs/cumm|thousands/cumm|thou/cumm|"
    r"millions?/uL|mill?/cumm|/mm3|/cumm|mm/hr|"
    r"g/dL|gm/dL|gm%|g/L|mg/dL|mg/L|mmol/L|umol/L|µmol/L|pmol/L|mEq/L|uIU/mL|mIU/mL|mIU/L|IU/L|U/L|"
    r"ng/mL|ng/dL|pg/mL|seconds|sec|fL|fl|pg|%)"
)

FLAG_TOKENS = {
    "h": "High",
    "high": "High",
    "hi": "High",
    "l": "Low",
    "low": "Low",
    "lo": "Low",
    "hh": "Critical High",
    "ll": "Critical Low",
    "critical": "Critical",
    "abnormal": "Abnormal",
    "abn": "Abnormal",
    "*": "*",
}

NON_TEST_PREFIXES = (
    "patient",
    "name",
    "age",
    "sex",
    "gender",
    "dob",
    "date",
    "report",
    "sample",
    "specimen",
    "doctor",
    "physician",
    "referred",
    "lab ",
    "laboratory",
    "hospital",
    "clinic",
    "address",
    "phone",
    "page ",
    "test name",
    "parameter",
    "investigation",
    "result",
    "reference",
    "unit",
    "biological",
    "end of report",
    "note:",
    "comment:",
)


def get_ocr_engine() -> RapidOCR:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _preprocess_image_for_ocr(rgb_img: np.ndarray, mode: str = "clahe") -> np.ndarray:
    """
    Apply selective grayscale contrast enhancement, gentle denoising, or adaptive
    thresholding ONLY when raw OCR yield or confidence is low.
    """
    h, w = rgb_img.shape[:2]
    working = rgb_img
    if max(h, w) < 1000:
        working = cv2.resize(rgb_img, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

    if mode == "upscale":
        return working

    gray = cv2.cvtColor(working, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    if mode == "adaptive":
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 11
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def _score_ocr_lines(lines: List[Dict[str, Any]]) -> float:
    if not lines:
        return 0.0
    total_chars = sum(len(re.findall(r"[A-Za-z0-9]", l["text"])) for l in lines)
    confs = [float(l["ocr_confidence"]) for l in lines if l.get("ocr_confidence") is not None]
    mean_c = sum(confs) / len(confs) if confs else 0.5
    return total_chars * (0.5 + 0.5 * mean_c)


def _run_ocr_on_rgb(rgb_img: np.ndarray) -> List[Dict[str, Any]]:
    engine = get_ocr_engine()
    res, _ = engine(rgb_img)
    best_lines = _group_ocr_boxes_into_lines(res)
    best_score = _score_ocr_lines(best_lines)

    confs = [float(l["ocr_confidence"]) for l in best_lines if l.get("ocr_confidence") is not None]
    low_yield = len(best_lines) < 3 or best_score < 25.0 or (confs and (sum(confs) / len(confs)) < 0.78)
    if low_yield:
        for mode in ("clahe", "adaptive"):
            variant = _preprocess_image_for_ocr(rgb_img, mode=mode)
            res_v, _ = engine(variant)
            cand_lines = _group_ocr_boxes_into_lines(res_v)
            cand_score = _score_ocr_lines(cand_lines)
            if cand_score > best_score:
                best_lines = cand_lines
                best_score = cand_score
    return best_lines


def _extract_pdf_spatial_lines(page: Any, embedded_text: str) -> List[Dict[str, Any]]:
    """
    Reconstruct visual horizontal table rows from PyMuPDF word coordinates so
    tabular cells (Test | Result | Unit | Range) remain on one row cleanly, while
    wide gaps preserve column boundaries. Falls back to splitlines when needed.
    """
    try:
        words = page.get_text("words") or []
    except Exception:
        words = []

    if not words:
        return [{"text": ln.strip(), "ocr_confidence": None} for ln in embedded_text.splitlines() if ln.strip()]

    rows: List[List[Tuple[float, float, float, float, str]]] = []
    # Sort strictly by y0 then x0 for linear sweep binning
    sorted_words = sorted(
        [(float(w[0]), float(w[1]), float(w[2]), float(w[3]), str(w[4])) for w in words if len(w) >= 5 and str(w[4]).strip()],
        key=lambda item: ((item[1] + item[3]) * 0.5, item[0]),
    )
    for w in sorted_words:
        yc = (w[1] + w[3]) * 0.5
        wh = max(w[3] - w[1], 6.0)
        placed = False
        for row in rows:
            ref_y = sum((r[1] + r[3]) * 0.5 for r in row) / len(row)
            ref_h = sum(max(r[3] - r[1], 6.0) for r in row) / len(row)
            if abs(yc - ref_y) <= max(4.0, 0.52 * max(wh, ref_h)):
                row.append(w)
                placed = True
                break
        if not placed:
            rows.append([w])

    reconstructed: List[Dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda r: r[0])
        parts = [row[0][4]]
        for idx in range(1, len(row)):
            gap = row[idx][0] - row[idx - 1][2]
            sep = "  " if gap >= 18.0 else " "
            parts.append(sep + row[idx][4])
        line_text = "".join(parts).strip()
        if line_text:
            reconstructed.append({"text": line_text, "ocr_confidence": None})

    return reconstructed or [{"text": ln.strip(), "ocr_confidence": None} for ln in embedded_text.splitlines() if ln.strip()]


def _stitch_split_table_lines(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Safely stitch consecutive lines where a recognized standalone lab test name is
    immediately followed by a value/unit/range line (common in wrapped or vertical PDF exports).
    """
    if len(lines) <= 1:
        return lines

    stitched: List[Dict[str, Any]] = []
    i = 0
    val_start_re = re.compile(r"^[<>≤≥~±]?\s*-?\d+(?:\.\d+)?(?:\s|$|%|[A-Za-z/])")
    while i < len(lines):
        curr = lines[i]
        curr_text = curr["text"].strip()
        # Check if current line is a label-only line matching a known lab alias or short uppercase analyte label
        if i + 1 < len(lines) and not re.search(r"\d", curr_text):
            _disp, recognized, _canon = normalize_lab_test_name(curr_text.rstrip(":"), has_lab_context=True)
            next_text = lines[i + 1]["text"].strip()
            if recognized and val_start_re.match(next_text):
                combined_pieces = [curr_text.rstrip(":"), next_text]
                confs = [c for c in (curr.get("ocr_confidence"), lines[i + 1].get("ocr_confidence")) if c is not None]
                consumed = 2
                # Optionally absorb a 3rd line if it is purely a unit or reference range (e.g. "13.5 - 17.5")
                if i + 2 < len(lines):
                    third = lines[i + 2]["text"].strip()
                    if re.match(rf"^(?:{KNOWN_UNITS_PATTERN}|\(?\s*-?\d+(?:\.\d+)?\s*[-–—~to]{{1,2}}\s*-?\d+)", third, re.I):
                        combined_pieces.append(third)
                        if lines[i + 2].get("ocr_confidence") is not None:
                            confs.append(lines[i + 2]["ocr_confidence"])
                        consumed = 3
                avg_conf = round(sum(confs) / len(confs), 4) if confs else None
                stitched.append({"text": "  ".join(combined_pieces), "ocr_confidence": avg_conf})
                i += consumed
                continue
        stitched.append(curr)
        i += 1
    return stitched


def _group_ocr_boxes_into_lines(ocr_results: Optional[List[Any]]) -> List[Dict[str, Any]]:
    """
    Group RapidOCR box detections [(box, text, conf), ...] by vertical center into reading-order lines.
    Preserves exact OCR text and computes weighted/mean OCR confidence per line.
    """
    if not ocr_results:
        return []

    items = []
    for entry in ocr_results:
        if len(entry) < 3:
            continue
        box, text, conf = entry[0], str(entry[1]).strip(), entry[2]
        if not text:
            continue
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        y_center = float(sum(ys)) / len(ys)
        height = max(float(max(ys) - min(ys)), 8.0)
        x_left = float(min(xs))
        conf_val = float(conf) if conf is not None else None
        items.append({
            "x": x_left,
            "y": y_center,
            "h": height,
            "text": text,
            "conf": conf_val,
        })

    if not items:
        return []

    items.sort(key=lambda it: (it["y"], it["x"]))
    rows: List[List[Dict[str, Any]]] = []

    for it in items:
        placed = False
        for row in rows:
            ref_y = sum(r["y"] for r in row) / len(row)
            ref_h = sum(r["h"] for r in row) / len(row)
            if abs(it["y"] - ref_y) <= max(10.0, 0.6 * ref_h):
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])

    lines: List[Dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda r: r["x"])
        joined = "  ".join(r["text"] for r in row)
        confs = [r["conf"] for r in row if r["conf"] is not None]
        avg_conf = round(sum(confs) / len(confs), 4) if confs else None
        lines.append({"text": joined, "ocr_confidence": avg_conf})
    return lines


def _is_embedded_pdf_text_sufficient(text: str) -> bool:
    alnum = re.findall(r"[A-Za-z0-9]", text or "")
    return len(alnum) >= 20


def extract_document_text(file_bytes: bytes, mime_type: str) -> Dict[str, Any]:
    """
    Extract text from PDF (digital text first, RapidOCR fallback per page) or PNG/JPEG image.
    Preserves original extracted text per page without modifying values.
    """
    if not file_bytes:
        raise ValueError("Uploaded document is empty (0 bytes).")

    pages_out: List[Dict[str, Any]] = []
    methods_used: set[str] = set()

    if mime_type == "application/pdf":
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable PDF document: {exc}") from exc

        try:
            if doc.page_count == 0:
                raise ValueError("PDF document contains zero pages.")

            for page_idx in range(doc.page_count):
                page = doc.load_page(page_idx)
                page_num = page_idx + 1
                embedded_text = (page.get_text("text") or "").strip()

                if _is_embedded_pdf_text_sufficient(embedded_text):
                    methods_used.add("pdf_text")
                    spatial_lines = _extract_pdf_spatial_lines(page, embedded_text)
                    page_text = "\n".join(l["text"] for l in spatial_lines) or embedded_text
                    pages_out.append({
                        "pageNumber": page_num,
                        "method": "pdf_text",
                        "ocrEngine": "PyMuPDF",
                        "avgOcrConfidence": None,
                        "text": page_text,
                        "lines": spatial_lines,
                    })
                else:
                    # Scanned or image-only PDF page -> render at 220 DPI and run local RapidOCR
                    pix = page.get_pixmap(dpi=220, colorspace=pymupdf.csRGB)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    if pix.n == 4:
                        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)
                    ocr_lines = _run_ocr_on_rgb(rgb)
                    page_text = "\n".join(l["text"] for l in ocr_lines)
                    confs = [l["ocr_confidence"] for l in ocr_lines if l["ocr_confidence"] is not None]
                    avg_c = round(sum(confs) / len(confs), 4) if confs else None
                    methods_used.add("pdf_ocr")
                    pages_out.append({
                        "pageNumber": page_num,
                        "method": "pdf_ocr",
                        "ocrEngine": "RapidOCR (ONNX)",
                        "avgOcrConfidence": avg_c,
                        "text": page_text,
                        "lines": ocr_lines,
                    })
        finally:
            doc.close()

    elif mime_type in ("image/png", "image/jpeg"):
        try:
            pil_img = Image.open(io.BytesIO(file_bytes))
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            rgb = np.array(pil_img)
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable image file: {exc}") from exc

        ocr_lines = _run_ocr_on_rgb(rgb)
        page_text = "\n".join(l["text"] for l in ocr_lines)
        confs = [l["ocr_confidence"] for l in ocr_lines if l["ocr_confidence"] is not None]
        avg_c = round(sum(confs) / len(confs), 4) if confs else None
        methods_used.add("image_ocr")
        pages_out.append({
            "pageNumber": 1,
            "method": "image_ocr",
            "ocrEngine": "RapidOCR (ONNX)",
            "avgOcrConfidence": avg_c,
            "text": page_text,
            "lines": ocr_lines,
        })
    else:
        raise ValueError(f"Unsupported MIME type for extraction: {mime_type}")

    if methods_used == {"pdf_text"}:
        overall_method = "pdf_text"
    elif methods_used == {"pdf_ocr"}:
        overall_method = "pdf_ocr"
    elif methods_used == {"image_ocr"}:
        overall_method = "image_ocr"
    else:
        overall_method = "pdf_hybrid"

    combined_text = "\n\n".join(
        f"--- Page {p['pageNumber']} ({p['method']}) ---\n{p['text']}" if len(pages_out) > 1 else p["text"]
        for p in pages_out
        if p["text"]
    ).strip()

    return {
        "extractionMethod": overall_method,
        "ocrEngine": "RapidOCR (ONNX)" if ("pdf_ocr" in methods_used or "image_ocr" in methods_used) else "PyMuPDF",
        "pageCount": len(pages_out),
        "rawText": combined_text,
        "pages": [
            {
                "pageNumber": p["pageNumber"],
                "method": p["method"],
                "ocrEngine": p["ocrEngine"],
                "avgOcrConfidence": p["avgOcrConfidence"],
                "text": p["text"],
            }
            for p in pages_out
        ],
        "_pagesWithLines": pages_out,
    }


def _normalize_test_name(raw_name: str, has_lab_context: bool = True) -> Tuple[str, bool]:
    display, recognized, _canon = normalize_lab_test_name(raw_name, has_lab_context=has_lab_context)
    return display, recognized


REVIEW_REASON_CATALOG: Dict[str, Tuple[str, str]] = {
    "missing_test_name": ("Test name missing", "Laboratory test name is blank or could not be isolated."),
    "unknown_test_name": ("Unrecognized test name", "Label did not match curated laboratory terminology; verify spelling."),
    "missing_result": ("Result missing", "Numeric result value could not be parsed cleanly."),
    "missing_unit": ("Unit missing", "Unit was not detected on report."),
    "missing_reference_range": ("Reference range missing", "Reference range was not detected on report."),
    "ambiguous_row": ("Ambiguous row", "Row text or structure requires manual inspection."),
    "possible_flag_as_test_name": ("Possible flag in test name", "Flag token appeared where test name is expected; verify column alignment."),
    "possible_metadata": ("Possible metadata", "Fragment resembles report metadata rather than a lab value."),
    "possible_column_misalignment": ("Possible column misalignment", "Additional unparsed tokens or shifted columns detected on line."),
    "invalid_reference_range": ("Invalid reference range", "Detected reference bounds appear inverted (low > high)."),
    "suspicious_value_unit_pair": ("Suspicious value/unit pair", "Extracted value and unit pairing looks unusual for this test."),
    "low_ocr_confidence": ("Low extraction confidence", "Document reading clarity was below verification threshold."),
    "symbolic_result_requires_review": ("Symbolic / qualitative result", "Value contains symbol (<, >, *) or qualitative text requiring review."),
    "duplicate_row": ("Duplicate row", "Duplicate test name detected in document."),
    "manual_entry": ("Manual entry", "Row entered or edited manually by user."),
}


def make_review_reason(code: str, custom_explanation: Optional[str] = None) -> Dict[str, str]:
    default_label, default_expl = REVIEW_REASON_CATALOG.get(
        code, ("Needs review", "Manual inspection recommended.")
    )
    return {
        "code": code,
        "label": default_label,
        "explanation": custom_explanation or default_expl,
    }


def _split_multi_test_line(line: str) -> List[str]:
    """Split lines containing multiple tests separated by '|', ';', or two distinct label+number pairs."""
    if "|" in line or ";" in line:
        parts = [p.strip() for p in re.split(r"[|;]", line) if p.strip()]
        if len(parts) > 1:
            return parts

    # Check for two tests on a single line separated by wide spaces:
    # e.g., "Hemoglobin 13.2 g/dL 12.0-16.0    WBC 7.4 10^3/uL 4.0-11.0"
    # Never split right before a unit token (e.g. "FBS   112   mg/dL   70 - 99").
    wide_split = re.split(r"\s{3,}(?=[A-Za-z][A-Za-z0-9\s/\-()]{1,25}\s+[<>~±]?\d)", line.strip())
    if len(wide_split) > 1:
        cleaned = [w.strip() for w in wide_split if w.strip()]
        unit_prefix_re = re.compile(rf"^(?:{KNOWN_UNITS_PATTERN})(?:\s|$)", re.I)
        if len(cleaned) > 1 and not any(unit_prefix_re.match(w) for w in cleaned[1:]):
            # Also ensure at least two resulting segments genuinely contain a letter+number candidate
            if all(re.search(r"[A-Za-z].*\d", w) for w in cleaned):
                return cleaned
    return [line.strip()]


def _extract_reference_range(tail: str) -> Tuple[Optional[str], Optional[float], Optional[float], bool, str]:
    """
    Extract reference range strictly if present in tail. Never invents missing bounds.
    Returns: (ref_text, ref_low, ref_high, range_malformed, remaining_tail)
    """
    # Standard interval: "12.0 - 16.0" or "12.0–16.0" or "(12.0-16.0)"
    range_match = re.search(
        r"\(?\s*(-?\d+(?:\.\d+)?)\s*[-–—~to]{1,2}\s*(-?\d+(?:\.\d+)?)\s*\)?",
        tail,
        flags=re.IGNORECASE,
    )
    if range_match:
        raw_text = range_match.group(0).strip().strip("()")
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        malformed = low > high
        rem = (tail[: range_match.start()] + " " + tail[range_match.end() :]).strip()
        return raw_text, low, high, malformed, rem

    # Single-sided threshold: "< 200" or "<= 150" or "> 40"
    one_side = re.search(r"(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)", tail)
    if one_side:
        op, num_str = one_side.group(1), one_side.group(2)
        num = float(num_str)
        rem = (tail[: one_side.start()] + " " + tail[one_side.end() :]).strip()
        if op in ("<", "<="):
            return f"{op}{num_str}", None, num, False, rem
        return f"{op}{num_str}", num, None, False, rem

    return None, None, None, False, tail


def _extract_flag(text: str) -> Tuple[Optional[str], str]:
    tokens = text.split()
    kept: List[str] = []
    found_flag: Optional[str] = None
    for tok in tokens:
        norm = tok.strip("()[].,:").lower()
        if found_flag is None and norm in FLAG_TOKENS:
            found_flag = FLAG_TOKENS[norm]
        else:
            kept.append(tok)
    return found_flag, " ".join(kept).strip()


def _extract_unit(text: str) -> Tuple[Optional[str], str]:
    match = re.search(rf"(?<![A-Za-z0-9]){KNOWN_UNITS_PATTERN}(?![A-Za-z0-9])", text)
    if not match:
        return None, text
    unit = match.group(0).strip()
    rem = (text[: match.start()] + " " + text[match.end() :]).strip()
    return unit, rem


def compute_extraction_confidence(
    method: str,
    ocr_line_conf: Optional[float],
    test_recognized: bool,
    value_parsed: bool,
    unit_present: bool,
    ref_present: bool,
    ref_malformed: bool,
    is_duplicate: bool,
    has_symbol_modifier: bool,
    suspicious_pair: bool = False,
    possible_misalignment: bool = False,
    is_qualitative: bool = False,
) -> Tuple[Optional[float], str, Dict[str, Any]]:
    """
    Documented heuristic extraction-clarity score in [0, 1].
    Measures OCR/parsing structural clarity ONLY — NOT clinical accuracy or calibrated probability.
    """
    if method in ("pdf_ocr", "image_ocr") and ocr_line_conf is None:
        return None, "unknown", {
            "textFidelity": None,
            "reason": "OCR engine confidence was unavailable for this line.",
            "heuristicNote": "Heuristic document reading score only; not clinical confidence.",
        }

    text_fidelity = 1.0 if method == "pdf_text" else float(ocr_line_conf or 0.0)
    comp_test = 1.0 if test_recognized else 0.50
    comp_val = (
        1.0
        if (value_parsed and not has_symbol_modifier)
        else (0.45 if (has_symbol_modifier or is_qualitative) else 0.0)
    )
    comp_unit = 1.0 if (unit_present or is_qualitative) else 0.45
    comp_ref = 0.0 if ref_malformed else (1.0 if ref_present else 0.5)
    comp_consistency = 1.0
    if is_duplicate:
        comp_consistency -= 0.35
    if suspicious_pair:
        comp_consistency -= 0.35
    if possible_misalignment:
        comp_consistency -= 0.40
    comp_consistency = max(0.1, comp_consistency)

    structural_score = (
        0.28 * comp_test
        + 0.28 * comp_val
        + 0.14 * comp_unit
        + 0.14 * comp_ref
        + 0.16 * comp_consistency
    )
    score = round(float(text_fidelity * structural_score), 4)
    level = "high" if score >= 0.85 else ("medium" if score >= 0.65 else "low")

    basis = {
        "textFidelity": round(text_fidelity, 4),
        "testRecognized": test_recognized,
        "valueParsed": value_parsed,
        "unitPresent": unit_present,
        "referenceRangePresent": ref_present,
        "referenceRangeMalformed": ref_malformed,
        "duplicateTestName": is_duplicate,
        "symbolModifierPresent": has_symbol_modifier,
        "qualitativeResult": is_qualitative,
        "suspiciousValueUnitPair": suspicious_pair,
        "possibleColumnMisalignment": possible_misalignment,
        "structuralScore": round(structural_score, 4),
        "heuristicNote": "Heuristic document reading/parsing clarity score; not calibrated clinical accuracy.",
    }
    return score, level, basis


def parse_laboratory_values(extraction_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse structured laboratory values from extracted PDF/OCR pages with deterministic
    non-lab classification, conservative alias normalization, and structured review reasons.
    Never modifies original extracted text or invents missing values/units/ranges.
    """
    pages = extraction_result.get("_pagesWithLines", [])
    items: List[Dict[str, Any]] = []
    ambiguous_lines: List[Dict[str, Any]] = []
    seen_test_names: Dict[str, int] = {}
    seen_test_pages: Dict[str, List[int]] = {}
    seen_exact_sigs: Dict[Tuple[str, Any, Optional[str], Optional[str]], int] = {}
    classification_counts: Dict[str, int] = {cat: 0 for cat in DOCUMENT_CATEGORIES}

    qual_pat = "|".join(re.escape(k) for k in sorted(QUALITATIVE_RESULT_TOKENS.keys(), key=len, reverse=True))

    for page in pages:
        page_num = page["pageNumber"]
        page_method = page["method"]

        for line_obj in _stitch_split_table_lines(page.get("lines", [])):
            raw_line = line_obj["text"].strip()
            line_conf = line_obj.get("ocr_confidence")
            if not raw_line:
                continue

            # Whole-line classification BEFORE multi-test splitting so multi-part addresses stay filtered
            line_cls = classify_document_line(raw_line)
            cat = line_cls["category"]
            if cat not in ("lab_result", "ambiguous"):
                classification_counts[cat] = classification_counts.get(cat, 0) + 1
                continue

            segments = _split_multi_test_line(raw_line)
            for seg in segments:
                seg_cls = line_cls if len(segments) == 1 else classify_document_line(seg)
                seg_cat = seg_cls["category"]
                classification_counts[seg_cat] = classification_counts.get(seg_cat, 0) + 1

                if seg_cat not in ("lab_result", "ambiguous"):
                    continue

                if seg_cat == "ambiguous":
                    # Check if flag-as-test-name fragment carries salvageable result/unit suggestion for one-click manual add
                    suggested = None
                    if seg_cls.get("reasonCode") == "possible_flag_as_test_name":
                        fm = re.match(
                            r"^([A-Za-z\-]+)\s*[:=]?\s+([<>≤≥~±]?\s*-?\d+(?:\.\d+)?)\s*(.*)$",
                            seg,
                        )
                        if fm:
                            flag_tok = FLAG_TOKENS.get(fm.group(1).strip().lower(), fm.group(1).strip())
                            sug_ref, sug_low, sug_high, _, rem_f = _extract_reference_range(fm.group(3))
                            sug_unit, _ = _extract_unit(rem_f)
                            try:
                                sug_val = float(fm.group(2).strip())
                            except ValueError:
                                sug_val = None
                            suggested = {
                                "testName": "",
                                "originalTestName": fm.group(1).strip(),
                                "value": sug_val,
                                "originalValueText": fm.group(2).strip(),
                                "unit": sug_unit or "",
                                "referenceRange": sug_ref or "",
                                "reportedFlag": flag_tok,
                                "pageNumber": page_num,
                            }
                    ambiguous_lines.append({
                        "pageNumber": page_num,
                        "text": seg,
                        "classification": "ambiguous",
                        "reasonCode": seg_cls.get("reasonCode", "ambiguous_row"),
                        "reason": seg_cls["reason"],
                        "ocrConfidence": line_conf,
                        "suggestedRow": suggested,
                    })
                    continue

                # Try numeric lab pattern first (supports decimals, scientific notation, attached units like 42.5% or 14.2g/dL)
                m = re.match(
                    r"^([A-Za-z][A-Za-z0-9\s/\-().%]{0,45}?)\s*[:=]?\s+"
                    r"([<>≤≥~±]?\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[*#]?)(?:(?=\s|%|[A-Za-z/])(.*))?$",
                    seg,
                )

                is_qualitative = False
                qual_token = None
                if m:
                    raw_test_name = m.group(1).strip()
                    raw_val_token = m.group(2).strip()
                    tail = (m.group(3) or "").strip()
                else:
                    mq = re.match(
                        rf"^([A-Za-z][A-Za-z0-9\s/\-().]{{1,45}}?)\s*[:\-]?\s+\b({qual_pat})\b(?:\s+(.*))?$",
                        seg,
                        re.I,
                    )
                    if not mq:
                        continue
                    is_qualitative = True
                    raw_test_name = mq.group(1).strip()
                    raw_val_token = mq.group(2).strip()
                    qual_token = QUALITATIVE_RESULT_TOKENS.get(raw_val_token.lower(), raw_val_token)
                    tail = (mq.group(3) or "").strip()

                # Defensive guard: never allow flag/date tokens through as test names
                if is_flag_word_as_test_name(raw_test_name):
                    ambiguous_lines.append({
                        "pageNumber": page_num,
                        "text": seg,
                        "classification": "ambiguous",
                        "reasonCode": "possible_flag_as_test_name",
                        "reason": f"Flag token '{raw_test_name}' appeared in test-name column — possible OCR column misalignment.",
                        "ocrConfidence": line_conf,
                        "suggestedRow": None,
                    })
                    continue

                if re.match(r"^(page|total|date|id|tel|fax|ref|zip|pin)\b", raw_test_name, re.I):
                    continue
                if re.match(r"^\d{4}[-/]\d{1,2}", raw_val_token):
                    continue

                has_symbol_modifier = bool(re.search(r"[<>≤≥~±*#]", raw_val_token))
                numeric_val: Optional[float] = None
                if not is_qualitative and not has_symbol_modifier:
                    try:
                        numeric_val = float(raw_val_token)
                    except ValueError:
                        numeric_val = None

                ref_text, ref_low, ref_high, ref_malformed, rem_after_ref = _extract_reference_range(tail)
                reported_flag, rem_after_flag = _extract_flag(rem_after_ref)
                if reported_flag is None and raw_val_token.endswith("*"):
                    reported_flag = "*"
                unit, leftover = _extract_unit(rem_after_flag)

                has_context = bool(unit or ref_text or reported_flag)
                norm_name, test_recognized = _normalize_test_name(raw_test_name, has_lab_context=has_context)
                if not test_recognized and len(raw_test_name.split()) > 5:
                    continue

                # Extra unparsed numeric token suggests shifted columns / leftover fragment
                extra_number = bool(re.search(r"\b\d+(?:\.\d+)?\b", leftover))
                suspicious_pair_msg = check_value_unit_plausibility(
                    norm_name if test_recognized else None, numeric_val, unit
                )

                seen_test_names[norm_name] = seen_test_names.get(norm_name, 0) + 1
                seen_test_pages.setdefault(norm_name, []).append(page_num)
                sig = (norm_name, numeric_val if numeric_val is not None else raw_val_token, unit, ref_text)
                seen_exact_sigs[sig] = seen_exact_sigs.get(sig, 0) + 1

                items.append({
                    "itemId": f"lab_{uuid.uuid4().hex[:12]}",
                    "testName": norm_name,
                    "normalizedTestName": norm_name if test_recognized else None,
                    "originalTestName": raw_test_name,
                    "value": numeric_val,
                    "originalValueText": qual_token if is_qualitative else raw_val_token,
                    "unit": unit,
                    "originalUnit": unit,
                    "referenceRange": ref_text,
                    "originalReferenceRange": ref_text,
                    "referenceLow": ref_low,
                    "referenceHigh": ref_high,
                    "reportedFlag": reported_flag,
                    "pageNumber": page_num,
                    "extractionMethod": page_method,
                    "classification": "lab_result",
                    "sourceSnippet": seg,
                    "userEdited": False,
                    "_meta": {
                        "line_conf": line_conf,
                        "test_recognized": test_recognized,
                        "value_parsed": numeric_val is not None,
                        "unit_present": unit is not None,
                        "ref_present": ref_text is not None,
                        "ref_malformed": ref_malformed,
                        "has_symbol_modifier": has_symbol_modifier,
                        "is_qualitative": is_qualitative,
                        "extra_number": extra_number,
                        "suspicious_pair_msg": suspicious_pair_msg,
                        "sig": sig,
                    },
                })

    # Second pass: duplicate flagging (preserving all source rows!), confidence & structured reasons
    final_items: List[Dict[str, Any]] = []
    for it in items:
        meta = it.pop("_meta")
        is_dup = seen_test_names.get(it["testName"], 0) > 1
        exact_dup = seen_exact_sigs.get(meta["sig"], 0) > 1
        pages_for_test = sorted(set(seen_test_pages.get(it["testName"], [])))

        conf, conf_level, basis = compute_extraction_confidence(
            method=it["extractionMethod"],
            ocr_line_conf=meta["line_conf"],
            test_recognized=meta["test_recognized"],
            value_parsed=meta["value_parsed"],
            unit_present=meta["unit_present"],
            ref_present=meta["ref_present"],
            ref_malformed=meta["ref_malformed"],
            is_duplicate=is_dup,
            has_symbol_modifier=meta["has_symbol_modifier"],
            suspicious_pair=bool(meta["suspicious_pair_msg"]),
            possible_misalignment=meta["extra_number"],
            is_qualitative=meta["is_qualitative"],
        )

        reason_details: List[Dict[str, str]] = []
        if meta["is_qualitative"]:
            reason_details.append(
                make_review_reason(
                    "symbolic_result_requires_review",
                    f"Qualitative result ('{it['originalValueText']}') requires manual confirmation.",
                )
            )
        elif meta["has_symbol_modifier"]:
            reason_details.append(
                make_review_reason(
                    "symbolic_result_requires_review",
                    f"Value contains modifier/symbol ('{it['originalValueText']}'); confirm interpretation.",
                )
            )
        elif it["value"] is None:
            reason_details.append(make_review_reason("missing_result"))

        if not meta["test_recognized"]:
            reason_details.append(make_review_reason("unknown_test_name"))
        if it["unit"] is None and not meta["is_qualitative"]:
            reason_details.append(make_review_reason("missing_unit"))
        if it["referenceRange"] is None and not meta["is_qualitative"]:
            reason_details.append(make_review_reason("missing_reference_range"))
        if meta["ref_malformed"]:
            reason_details.append(make_review_reason("invalid_reference_range"))
        if meta["suspicious_pair_msg"]:
            reason_details.append(
                make_review_reason("suspicious_value_unit_pair", meta["suspicious_pair_msg"])
            )
        if is_dup:
            if exact_dup and len(pages_for_test) == 1:
                dup_msg = "Duplicate test and identical values detected on the same page; verify intended row."
            elif len(pages_for_test) > 1:
                dup_msg = f"Duplicate test name appears across pages {pages_for_test}; confirm separate timepoints or duplicate."
            else:
                dup_msg = "Duplicate test name detected in document."
            reason_details.append(make_review_reason("duplicate_row", dup_msg))
        if meta["extra_number"]:
            mis_msg = "Additional unparsed numeric token or column misalignment detected; verify values."
            reason_details.append(make_review_reason("possible_column_misalignment", mis_msg))
            ambiguous_lines.append({
                "pageNumber": it["pageNumber"],
                "text": it["sourceSnippet"],
                "classification": "ambiguous",
                "reasonCode": "possible_column_misalignment",
                "reason": mis_msg,
                "ocrConfidence": meta["line_conf"],
                "suggestedRow": None,
            })
        if conf is None or conf < 0.80:
            reason_details.append(make_review_reason("low_ocr_confidence"))

        reasons = [d["explanation"] for d in reason_details]
        review_status = "needs_review" if reason_details else "extracted"

        final_items.append({
            **it,
            "confidence": conf,
            "confidenceLevel": conf_level,
            "confidenceBasis": basis,
            "reviewStatus": review_status,
            "reviewReasons": reasons,
            "reviewReasonDetails": reason_details,
        })

    return {
        "structuredValues": final_items,
        "ambiguousLines": ambiguous_lines,
        "classificationSummary": classification_counts,
        "summary": {
            "totalExtracted": len(final_items),
            "needsReviewCount": sum(1 for x in final_items if x["reviewStatus"] == "needs_review"),
            "extractedCleanCount": sum(1 for x in final_items if x["reviewStatus"] == "extracted"),
            "ambiguousLinesCount": len(ambiguous_lines),
            "filteredNonLabCount": sum(
                v for k, v in classification_counts.items() if k not in ("lab_result", "ambiguous")
            ),
        },
    }


def extract_and_parse_report(file_bytes: bytes, mime_type: str) -> Dict[str, Any]:
    """Full Stage 5 extraction + structured parsing pipeline (no clinical interpretation)."""
    doc_res = extract_document_text(file_bytes, mime_type)
    parsed = parse_laboratory_values(doc_res)
    doc_res.pop("_pagesWithLines", None)

    return {
        **doc_res,
        **parsed,
        "extractedAt": datetime.now(timezone.utc).isoformat(),
        "disclaimer": (
            "Extraction confidence reflects document reading and parsing clarity only. "
            "It does NOT validate clinical correctness or represent medical interpretation."
        ),
    }
