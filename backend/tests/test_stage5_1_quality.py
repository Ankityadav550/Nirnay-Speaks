from __future__ import annotations

import pymupdf

from app.lab_terminology import (
    check_value_unit_plausibility,
    is_flag_word_as_test_name,
    normalize_lab_test_name,
)
from app.line_classifier import classify_document_line
from app.ocr_extraction import compute_extraction_confidence, extract_and_parse_report, parse_laboratory_values


def _make_pdf(pages_lines: list[list[str]]) -> bytes:
    doc = pymupdf.open()
    for lines in pages_lines:
        page = doc.new_page()
        y = 72
        for ln in lines:
            page.insert_text((50, y), ln, fontsize=11)
            y += 18
    raw = doc.tobytes()
    doc.close()
    return raw


def test_deterministic_non_lab_line_classification():
    # Patient & hospital addresses across varied formats (no hardcoding to one hospital)
    assert classify_document_line("Patient Address: 42 Elmwood Street, Apt 4B, Chicago 60601")["category"] == "patient_metadata"
    assert classify_document_line("St. Jude Diagnostic & Clinical Laboratory, Sector 14, Pin 560001")["category"] == "facility_metadata"
    assert classify_document_line("Eastside Health Plaza, 210 MG Road, Bengaluru 560001")["category"] == "facility_metadata"

    # Contact info, dates, demographics, headers, footers, interpretive notes
    assert classify_document_line("Tel: +91-9876543210 | Email: lab@hospital.org")["category"] == "contact_information"
    assert classify_document_line("2026-11-29 14:30 IST")["category"] == "date_or_timestamp"
    assert classify_document_line("Patient Name: John Doe")["category"] == "patient_metadata"
    assert classify_document_line("Test Name    Result    Unit    Reference Range")["category"] == "document_header"
    assert classify_document_line("Page 1 of 2")["category"] == "document_footer"
    assert classify_document_line("Note: Fasting sample recommended for lipid testing.")["category"] == "comment_or_interpretive_text"

    # Lab row & flag-as-test-name ambiguous row
    assert classify_document_line("HGB 13.1 g/dL 12.0-16.0")["category"] == "lab_result"
    flag_cls = classify_document_line("High 40 %")
    assert flag_cls["category"] == "ambiguous"
    assert flag_cls["reasonCode"] == "possible_flag_as_test_name"


def test_terminology_aliases_and_unknown_name_preservation():
    cases = [
        ("Hb", "Hemoglobin", True),
        ("HGB", "Hemoglobin", True),
        ("PCV", "Hematocrit", True),
        ("Packed Cell Volume", "Hematocrit", True),
        ("MCV", "Mean Corpuscular Volume", True),
        ("MCH", "Mean Corpuscular Hemoglobin", True),
        ("MCHC", "Mean Corpuscular Hemoglobin Concentration", True),
        ("RDW", "Red Cell Distribution Width", True),
        ("Red Blood Cells", "Red Blood Cell Count", True),
        ("TLC", "White Blood Cell Count", True),
        ("PLT", "Platelet Count", True),
    ]
    for raw, expected, ok in cases:
        disp, recognized, _ = normalize_lab_test_name(raw, has_lab_context=True)
        assert disp == expected
        assert recognized is ok

    # Short token without lab context is not blindly normalized
    disp_no_ctx, rec_no_ctx, _ = normalize_lab_test_name("Hb", has_lab_context=False)
    assert rec_no_ctx is False
    assert disp_no_ctx == "Hb"

    # Flag tokens must never normalize into lab names
    for tok in ("High", "Low", "Normal", "Abnormal", "H", "L", "Positive", "Negative", "Reactive"):
        assert is_flag_word_as_test_name(tok) is True
        _, rec_flag, _ = normalize_lab_test_name(tok, has_lab_context=True)
        assert rec_flag is False

    # Unknown tests stay editable without reinterpretation
    disp_unk, rec_unk, _ = normalize_lab_test_name("Custom Biomarker X", has_lab_context=True)
    assert rec_unk is False
    assert disp_unk == "Custom Biomarker X"


def test_stage5_1_high_flag_contamination_metadata_ranges_qualitative_and_duplicates():
    pdf_bytes = _make_pdf([
        [
            "Metro Care Clinical Laboratory, 88 Oak Avenue, Suite 300, Boston 02110",
            "Patient Name: Jane Sample | UHID: REG-4491",
            "Patient Address: 19 Birch Lane, Ward 2, Pin 400001",
            "Contact: +1-555-234-5678 | reports@metrocare.org",
            "Reported: 29/11/2026 09:15 AM",
            "Test Name   Result   Unit   Reference Range   Flag",
            "HGB 13.1 g/dL 12.0-16.0",
            "High 40 %",                                  # Flag-as-test-name bug!
            "Hemoglobin 13.1 % 12.0-16.0",                # Suspicious value-unit pair (%) + duplicate HGB
            "Novel Marker Y 5.2 20.0-10.0",               # Unknown name + missing unit + inverted bounds!
            "Urine Glucose Negative",                     # Qualitative result
            "LDL Cholesterol 95 mg/dL <100",              # Symbolic threshold reference range
            "WBC 6.5 10^3/uL 4.0-11.0 99",                # Extra unparsed token -> misalignment
            "Page 1 of 2",
        ],
        [
            "HGB 12.9 g/dL 12.0-16.0",                    # Page 2 repeat measurement preserved
            "Page 2 of 2",
        ],
    ])

    res = extract_and_parse_report(pdf_bytes, "application/pdf")

    # 1. Original raw transcript still preserves addresses, dates, phone numbers untouched!
    assert "Metro Care Clinical Laboratory" in res["rawText"]
    assert "19 Birch Lane" in res["rawText"]
    assert "+1-555-234-5678" in res["rawText"]

    vals = res["structuredValues"]
    names = [v["testName"] for v in vals]

    # 2. Metadata & 'High' NEVER appear as laboratory test names in structuredValues
    assert "High" not in names
    assert all("Birch" not in n and "Oak" not in n and "Jane" not in n and "Metro" not in n for n in names)

    # 3. Addresses/headers/contact do NOT pollute ambiguousLines
    amb_texts = [a["text"] for a in res["ambiguousLines"]]
    assert not any("Oak Avenue" in t or "Birch Lane" in t or "555-234-5678" in t for t in amb_texts)

    # 4. 'High 40 %' IS preserved safely inside ambiguousLines with reasonCode + pre-filled suggestedRow
    flag_amb = [a for a in res["ambiguousLines"] if a.get("reasonCode") == "possible_flag_as_test_name"]
    assert len(flag_amb) == 1
    assert flag_amb[0]["suggestedRow"]["value"] == 40.0
    assert flag_amb[0]["suggestedRow"]["unit"] == "%"
    assert flag_amb[0]["suggestedRow"]["reportedFlag"] == "High"

    # 5. Suspicious value/unit pair + duplicate preserved across pages with explicit reviewReasonDetails codes
    hgb_rows = [v for v in vals if v["testName"] == "Hemoglobin"]
    assert len(hgb_rows) == 3  # Page 1 HGB + Page 1 Hemoglobin (%) + Page 2 HGB all preserved
    pct_hgb = hgb_rows[1]
    pct_codes = {d["code"] for d in pct_hgb["reviewReasonDetails"]}
    assert "suspicious_value_unit_pair" in pct_codes
    assert "duplicate_row" in pct_codes

    # 6. Unknown test + inverted range + missing unit structured reason codes
    novel = next(v for v in vals if v["testName"] == "Novel Marker Y")
    novel_codes = {d["code"] for d in novel["reviewReasonDetails"]}
    assert {"unknown_test_name", "missing_unit", "invalid_reference_range"}.issubset(novel_codes)
    assert novel["reviewStatus"] == "needs_review"

    # 7. Qualitative result preserved as Negative without fabricating number
    qual = next(v for v in vals if v["testName"] == "Urine Glucose")
    assert qual["value"] is None
    assert qual["originalValueText"] == "Negative"
    assert any(d["code"] == "symbolic_result_requires_review" for d in qual["reviewReasonDetails"])

    # 8. Symbolic threshold '<100' parsed cleanly
    ldl = next(v for v in vals if v["testName"] == "LDL Cholesterol")
    assert ldl["referenceRange"] == "<100"
    assert ldl["referenceHigh"] == 100.0

    # 9. Misaligned extra token on WBC flagged with possible_column_misalignment
    wbc = next(v for v in vals if v["testName"] == "White Blood Cell Count")
    wbc_codes = {d["code"] for d in wbc["reviewReasonDetails"]}
    assert "possible_column_misalignment" in wbc_codes

    # 10. Heuristic confidence lower for misaligned/suspicious rows than clean rows
    clean_score, _, clean_basis = compute_extraction_confidence(
        method="pdf_text",
        ocr_line_conf=None,
        test_recognized=True,
        value_parsed=True,
        unit_present=True,
        ref_present=True,
        ref_malformed=False,
        is_duplicate=False,
        has_symbol_modifier=False,
    )
    bad_score, _, _ = compute_extraction_confidence(
        method="pdf_text",
        ocr_line_conf=None,
        test_recognized=True,
        value_parsed=True,
        unit_present=True,
        ref_present=True,
        ref_malformed=False,
        is_duplicate=False,
        has_symbol_modifier=False,
        suspicious_pair=True,
        possible_misalignment=True,
    )
    assert clean_score > bad_score
    assert "not calibrated" in clean_basis["heuristicNote"].lower()
    assert check_value_unit_plausibility("Hemoglobin", 13.0, "%") is not None
