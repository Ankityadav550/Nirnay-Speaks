from __future__ import annotations

import io
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.main import app
from app.ocr_extraction import (
    compute_extraction_confidence,
    extract_and_parse_report,
    extract_document_text,
    parse_laboratory_values,
)


def _make_text_pdf_bytes(lines: list[str]) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    y = 72
    for ln in lines:
        page.insert_text((50, y), ln, fontsize=12)
        y += 20
    data = doc.tobytes()
    doc.close()
    return data


def _make_lab_image_bytes(lines: list[str], fmt: str = "PNG", low_contrast: bool = False) -> bytes:
    w, h = 950, max(240, 60 + len(lines) * 44)
    bg = (210, 210, 210) if low_contrast else (255, 255, 255)
    fg = (120, 120, 120) if low_contrast else (0, 0, 0)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    y = 30
    for ln in lines:
        draw.text((30, y), ln, fill=fg, font=font)
        y += 42
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_scanned_pdf_bytes(lines: list[str]) -> bytes:
    png_bytes = _make_lab_image_bytes(lines, fmt="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=700, height=500)
    page.insert_image(pymupdf.Rect(20, 20, 680, 420), stream=png_bytes)
    data = doc.tobytes()
    doc.close()
    return data


def test_text_pdf_extraction_and_parsing():
    pdf_bytes = _make_text_pdf_bytes([
        "Complete Blood Count Report",
        "Hemoglobin 13.2 g/dL 12.0-16.0",
        "WBC 14.5 10^3/uL 4.0-11.0 High",
        "Platelet Count 250 10^3/uL 150-450",
        "MCV 88 fL",                      # missing reference range
        "MCH 29.5 27.0-33.0",             # missing unit
        "CRP <0.5 mg/L 0.0-5.0",          # value with symbol modifier
        "Glucose 95 mg/dL 70-100 | BUN 14 mg/dL 7-20",  # multiple tests on one line
        "Hemoglobin 13.4 g/dL 12.0-16.0", # duplicate test entry
    ])
    res = extract_and_parse_report(pdf_bytes, "application/pdf")
    assert res["extractionMethod"] == "pdf_text"
    assert res["pageCount"] == 1
    assert "Hemoglobin 13.2 g/dL 12.0-16.0" in res["rawText"]

    vals = res["structuredValues"]
    assert len(vals) == 9

    hgb1 = vals[0]
    assert hgb1["testName"] == "Hemoglobin"
    assert hgb1["value"] == 13.2
    assert hgb1["originalValueText"] == "13.2"
    assert hgb1["unit"] == "g/dL"
    assert hgb1["referenceRange"] == "12.0-16.0"
    assert hgb1["referenceLow"] == 12.0
    assert hgb1["referenceHigh"] == 16.0
    # Duplicate Hemoglobin must be flagged for review!
    assert hgb1["reviewStatus"] == "needs_review"
    assert any("Duplicate" in r for r in hgb1["reviewReasons"])

    wbc = vals[1]
    assert wbc["testName"] == "White Blood Cell Count"
    assert wbc["reportedFlag"] == "High"
    assert wbc["reviewStatus"] == "extracted"

    plt = vals[2]
    assert plt["value"] == 250.0  # integer parsed cleanly
    assert plt["originalValueText"] == "250"

    mcv = vals[3]
    assert mcv["referenceRange"] is None
    assert mcv["referenceLow"] is None
    assert mcv["referenceHigh"] is None
    assert mcv["reviewStatus"] == "needs_review"

    mch = vals[4]
    assert mch["unit"] is None
    assert mch["reviewStatus"] == "needs_review"

    crp = vals[5]
    assert crp["originalValueText"] == "<0.5"
    assert crp["value"] is None  # never silently strips '<' into 0.5
    assert crp["reviewStatus"] == "needs_review"

    # Multiple tests on one line parsed into two separate records
    assert vals[6]["testName"] == "Glucose"
    assert vals[7]["testName"] == "Blood Urea Nitrogen"


def test_scanned_pdf_triggers_ocr_fallback():
    scanned_bytes = _make_scanned_pdf_bytes([
        "Hemoglobin 11.4 g/dL 12.0-16.0 Low",
        "WBC 8.1 10^3/uL 4.0-11.0",
    ])
    res = extract_and_parse_report(scanned_bytes, "application/pdf")
    assert res["extractionMethod"] == "pdf_ocr"
    assert res["ocrEngine"] == "RapidOCR (ONNX)"
    assert res["summary"]["totalExtracted"] >= 1
    assert any("Hemoglobin" in v["testName"] or "White Blood" in v["testName"] for v in res["structuredValues"])


def test_clear_and_low_contrast_image_ocr():
    clear_png = _make_lab_image_bytes([
        "Hemoglobin 13.8 g/dL 12.0-16.0",
        "Platelet Count 220 10^3/uL 150-450",
    ], fmt="PNG")
    res_clear = extract_and_parse_report(clear_png, "image/png")
    assert res_clear["extractionMethod"] == "image_ocr"
    assert res_clear["summary"]["totalExtracted"] >= 1
    for item in res_clear["structuredValues"]:
        assert item["confidence"] is not None
        assert 0.0 <= item["confidence"] <= 1.0

    low_jpg = _make_lab_image_bytes(["Hemoglobin 12.1 g/dL 12.0-16.0"], fmt="JPEG", low_contrast=True)
    res_low = extract_and_parse_report(low_jpg, "image/jpeg")
    assert res_low["extractionMethod"] == "image_ocr"
    assert len(res_low["rawText"]) > 0


def test_ambiguous_lines_and_confidence_unknown_when_unavailable():
    stub_doc = {
        "_pagesWithLines": [
            {
                "pageNumber": 1,
                "method": "image_ocr",
                "lines": [
                    {"text": "Hemoglobin 13.2 / 14.1 pending repeat", "ocr_confidence": None},
                    {"text": "WBC 6.5 10^3/uL 4.0-11.0", "ocr_confidence": None},
                ],
            }
        ]
    }
    parsed = parse_laboratory_values(stub_doc)
    assert len(parsed["ambiguousLines"]) == 1
    wbc = parsed["structuredValues"][0]
    assert wbc["confidence"] is None
    assert wbc["confidenceLevel"] == "unknown"
    assert wbc["reviewStatus"] == "needs_review"

    score, level, _ = compute_extraction_confidence(
        method="pdf_ocr",
        ocr_line_conf=None,
        test_recognized=True,
        value_parsed=True,
        unit_present=True,
        ref_present=True,
        ref_malformed=False,
        is_duplicate=False,
        has_symbol_modifier=False,
    )
    assert score is None
    assert level == "unknown"


def test_error_handling_empty_corrupted_and_unsupported():
    with pytest.raises(ValueError):
        extract_document_text(b"", "application/pdf")
    with pytest.raises(ValueError):
        extract_document_text(b"NOT_A_PDF", "application/pdf")
    with pytest.raises(ValueError):
        extract_document_text(b"NOT_AN_IMAGE", "image/png")
    with pytest.raises(ValueError):
        extract_document_text(b"abc", "text/plain")


def test_fastapi_ocr_extract_endpoint():
    client = TestClient(app)
    pdf_bytes = _make_text_pdf_bytes(["Hemoglobin 14.0 g/dL 12.0-16.0"])
    resp = client.post(
        "/ocr/extract",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        data={"mime_type": "application/pdf"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["extractionMethod"] == "pdf_text"
    assert body["structuredValues"][0]["testName"] == "Hemoglobin"

    bad = client.post(
        "/ocr/extract",
        files={"file": ("bad.txt", b"hello", "text/plain")},
        data={"mime_type": "text/plain"},
    )
    assert bad.status_code == 400
