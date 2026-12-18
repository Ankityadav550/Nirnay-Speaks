from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

# Maintainable laboratory test alias dictionary (lowercase normalized key -> canonical display name).
# Used ONLY for display normalization and conservative recognition; NEVER fabricates missing values/units/ranges.
LAB_TEST_ALIASES: Dict[str, str] = {
    # Hemoglobin
    "hemoglobin": "Hemoglobin",
    "haemoglobin": "Hemoglobin",
    "hgb": "Hemoglobin",
    "hb": "Hemoglobin",
    # White Blood Cell Count
    "wbc": "White Blood Cell Count",
    "wbc count": "White Blood Cell Count",
    "white blood cell": "White Blood Cell Count",
    "white blood cells": "White Blood Cell Count",
    "white blood cell count": "White Blood Cell Count",
    "total leucocyte count": "White Blood Cell Count",
    "total leukocyte count": "White Blood Cell Count",
    "total wbc": "White Blood Cell Count",
    "tlc": "White Blood Cell Count",
    # Red Blood Cell Count
    "rbc": "Red Blood Cell Count",
    "rbc count": "Red Blood Cell Count",
    "red blood cell": "Red Blood Cell Count",
    "red blood cells": "Red Blood Cell Count",
    "red blood cell count": "Red Blood Cell Count",
    "total rbc": "Red Blood Cell Count",
    # Hematocrit / PCV
    "hematocrit": "Hematocrit",
    "haematocrit": "Hematocrit",
    "hct": "Hematocrit",
    "pcv": "Hematocrit",
    "packed cell volume": "Hematocrit",
    # Red Cell Indices
    "mcv": "Mean Corpuscular Volume",
    "mean corpuscular volume": "Mean Corpuscular Volume",
    "mch": "Mean Corpuscular Hemoglobin",
    "mean corpuscular hemoglobin": "Mean Corpuscular Hemoglobin",
    "mean cell hemoglobin": "Mean Corpuscular Hemoglobin",
    "mchc": "Mean Corpuscular Hemoglobin Concentration",
    "mean corpuscular hemoglobin concentration": "Mean Corpuscular Hemoglobin Concentration",
    "mean cell hemoglobin concentration": "Mean Corpuscular Hemoglobin Concentration",
    "rdw": "Red Cell Distribution Width",
    "rdw-cv": "Red Cell Distribution Width",
    "rdw cv": "Red Cell Distribution Width",
    "rdw-sd": "Red Cell Distribution Width (SD)",
    "red cell distribution width": "Red Cell Distribution Width",
    # Platelets & Indices
    "platelet": "Platelet Count",
    "platelets": "Platelet Count",
    "platelet count": "Platelet Count",
    "plt": "Platelet Count",
    "pdw": "Platelet Distribution Width",
    "platelet distribution width": "Platelet Distribution Width",
    "pct": "Plateletcrit",
    "plateletcrit": "Plateletcrit",
    "mpv": "Mean Platelet Volume",
    "mean platelet volume": "Mean Platelet Volume",
    # Differential Leukocytes
    "lymphocyte": "Lymphocytes",
    "lymphocytes": "Lymphocytes",
    "lymphocytes %": "Lymphocyte Percentage",
    "lymphocyte %": "Lymphocyte Percentage",
    "lymp": "Lymphocyte Percentage",
    "lym%": "Lymphocyte Percentage",
    "lymn": "Lymphocyte Absolute Count",
    "absolute lymphocyte count": "Lymphocyte Absolute Count",
    "neutrophil": "Neutrophils",
    "neutrophils": "Neutrophils",
    "neutrophils %": "Neutrophil Percentage",
    "neutrophil %": "Neutrophil Percentage",
    "neutp": "Neutrophil Percentage",
    "neut%": "Neutrophil Percentage",
    "neutn": "Neutrophil Absolute Count",
    "absolute neutrophil count": "Neutrophil Absolute Count",
    "anc": "Neutrophil Absolute Count",
    "monocytes": "Monocytes",
    "monocyte %": "Monocyte Percentage",
    "eosinophils": "Eosinophils",
    "eosinophil %": "Eosinophil Percentage",
    "basophils": "Basophils",
    "basophil %": "Basophil Percentage",
    "esr": "Erythrocyte Sedimentation Rate",
    "erythrocyte sedimentation rate": "Erythrocyte Sedimentation Rate",
    # Common Chemistry / Metabolic / Renal / Thyroid Panels
    "glucose": "Glucose",
    "blood glucose": "Glucose",
    "random blood sugar": "Random Blood Sugar",
    "rbs": "Random Blood Sugar",
    "random plasma glucose": "Random Blood Sugar",
    "fasting blood sugar": "Fasting Blood Sugar",
    "fasting glucose": "Fasting Blood Sugar",
    "fasting plasma glucose": "Fasting Blood Sugar",
    "fpg": "Fasting Blood Sugar",
    "fbs": "Fasting Blood Sugar",
    "ppbs": "Postprandial Blood Sugar",
    "postprandial blood sugar": "Postprandial Blood Sugar",
    "hba1c": "HbA1c",
    "glycated hemoglobin": "HbA1c",
    "glycosylated hemoglobin": "HbA1c",
    "creatinine": "Creatinine",
    "serum creatinine": "Creatinine",
    "s. creatinine": "Creatinine",
    "bun": "Blood Urea Nitrogen",
    "blood urea nitrogen": "Blood Urea Nitrogen",
    "urea": "Urea",
    "blood urea": "Urea",
    "uric acid": "Uric Acid",
    "serum uric acid": "Uric Acid",
    "sodium": "Sodium",
    "serum sodium": "Sodium",
    "potassium": "Potassium",
    "serum potassium": "Potassium",
    "chloride": "Chloride",
    "calcium": "Calcium",
    "cholesterol": "Total Cholesterol",
    "total cholesterol": "Total Cholesterol",
    "ldl": "LDL Cholesterol",
    "ldl cholesterol": "LDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "hdl cholesterol": "HDL Cholesterol",
    "triglycerides": "Triglycerides",
    "vldl": "VLDL Cholesterol",
    "vldl cholesterol": "VLDL Cholesterol",
    "tsh": "TSH",
    "thyroid stimulating hormone": "TSH",
    "t3": "T3",
    "total t3": "T3",
    "triiodothyronine": "T3",
    "t4": "T4",
    "total t4": "T4",
    "thyroxine": "T4",
    "ft3": "FT3",
    "free t3": "FT3",
    "ft4": "FT4",
    "free t4": "FT4",
    "alt": "ALT",
    "sgpt": "ALT",
    "alt (sgpt)": "ALT",
    "sgpt (alt)": "ALT",
    "ast": "AST",
    "sgot": "AST",
    "ast (sgot)": "AST",
    "sgot (ast)": "AST",
    "alp": "Alkaline Phosphatase",
    "alkaline phosphatase": "Alkaline Phosphatase",
    "alk phos": "Alkaline Phosphatase",
    "bilirubin": "Bilirubin",
    "total bilirubin": "Total Bilirubin",
    "direct bilirubin": "Direct Bilirubin",
    "indirect bilirubin": "Indirect Bilirubin",
    "albumin": "Albumin",
    "serum albumin": "Albumin",
    "total protein": "Total Protein",
    "crp": "C-Reactive Protein",
    "c-reactive protein": "C-Reactive Protein",
    "ferritin": "Ferritin",
    "serum ferritin": "Ferritin",
}

# Tokens that denote report status flags or qualitative descriptors rather than laboratory test names.
FLAG_WORDS_SET: Set[str] = {
    "h",
    "l",
    "hh",
    "ll",
    "hi",
    "lo",
    "high",
    "low",
    "normal",
    "abnormal",
    "abn",
    "critical",
    "critical high",
    "critical low",
    "borderline",
    "elevated",
    "decreased",
    "reduced",
    "positive",
    "negative",
    "reactive",
    "non-reactive",
    "nonreactive",
    "trace",
    "present",
    "absent",
}

QUALITATIVE_RESULT_TOKENS: Dict[str, str] = {
    "negative": "Negative",
    "neg": "Negative",
    "positive": "Positive",
    "pos": "Positive",
    "reactive": "Reactive",
    "non-reactive": "Non-reactive",
    "nonreactive": "Non-reactive",
    "trace": "Trace",
    "detected": "Detected",
    "not detected": "Not Detected",
    "normal": "Normal",
    "abnormal": "Abnormal",
    "present": "Present",
    "absent": "Absent",
}

# Precompile word-boundary regexes only for whole-word lab term matching in ambiguous-line detection
_SHORT_ALIAS_MAX_LEN = 3
_BOUNDARY_PATTERNS: Dict[str, re.Pattern] = {
    alias: re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.I)
    for alias in LAB_TEST_ALIASES
}

# Plausibility bounds strictly for flagging suspicious OCR unit/value pairs (`suspicious_value_unit_pair`) for human review.
# NEVER alters reported values or units.
PLAUSIBLE_TEST_UNITS: Dict[str, Set[str]] = {
    "Hemoglobin": {"g/dl", "g/l", "mmol/l", "gm/dl", "gm%"},
    "Hematocrit": {"%", "l/l"},
    "Mean Corpuscular Volume": {"fl"},
    "Mean Corpuscular Hemoglobin": {"pg"},
    "Mean Corpuscular Hemoglobin Concentration": {"g/dl", "g/l", "%", "gm/dl"},
    "Platelet Count": {"10^3/ul", "10^9/l", "k/ul", "cells/ul", "cells/mm3", "/mm3", "/cumm", "lakhs/cumm", "10*3/ul", "thousands/cumm", "thou/cumm", "10^3/mm3"},
    "White Blood Cell Count": {"10^3/ul", "10^9/l", "k/ul", "cells/ul", "cells/mm3", "/mm3", "/cumm", "10*3/ul", "10^3/mm3"},
    "Red Blood Cell Count": {"10^6/ul", "10^12/l", "m/ul", "10*6/ul", "mill/cumm", "million/ul", "millions/ul", "million/cumm"},
    "Erythrocyte Sedimentation Rate": {"mm/hr"},
}

PLAUSIBLE_PCT_TESTS: Set[str] = {
    "Hematocrit",
    "Red Cell Distribution Width",
    "Lymphocyte Percentage",
    "Neutrophil Percentage",
    "Monocyte Percentage",
    "Eosinophil Percentage",
    "Basophil Percentage",
    "HbA1c",
    "Plateletcrit",
}


def is_flag_word_as_test_name(raw_name: str) -> bool:
    cleaned = re.sub(r"[:\-–—*#()\[\].,]+", " ", str(raw_name or "")).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned in FLAG_WORDS_SET


def normalize_lab_test_name(raw_name: str, has_lab_context: bool = True) -> Tuple[str, bool, Optional[str]]:
    """
    Normalize a raw laboratory label using maintainable terminology aliases.

    Returns (display_name, recognized_bool, canonical_name_or_none).
    Never invents or reinterprets unrecognized names.
    Short <=3 char aliases require contextual support (e.g. a unit/range/lab line structure).
    """
    cleaned = re.sub(r"[:\-–—]+$", "", str(raw_name or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return "", False, None

    if is_flag_word_as_test_name(cleaned):
        return cleaned, False, None

    lookup = cleaned.lower()
    if lookup in LAB_TEST_ALIASES:
        if len(lookup) <= _SHORT_ALIAS_MAX_LEN and not has_lab_context:
            return cleaned, False, None
        canon = LAB_TEST_ALIASES[lookup]
        return canon, True, canon

    # Parenthetical labels such as "Hemoglobin (Hb)" or "Hematocrit (PCV)"
    paren_match = re.match(r"^([A-Za-z0-9\s\-/%]+?)\s*\(([^)]+)\)$", cleaned)
    if paren_match:
        outer = paren_match.group(1).strip().lower()
        inner = paren_match.group(2).strip().lower()
        if outer in LAB_TEST_ALIASES:
            canon = LAB_TEST_ALIASES[outer]
            return canon, True, canon
        if inner in LAB_TEST_ALIASES and (len(inner) > _SHORT_ALIAS_MAX_LEN or has_lab_context):
            canon = LAB_TEST_ALIASES[inner]
            return canon, True, canon

    return cleaned, False, None


def find_word_boundary_lab_alias(text: str) -> Optional[str]:
    """Match known aliases only on whole-word boundaries to prevent substring false positives in prose/addresses."""
    lower = str(text or "").lower()
    for alias, pat in _BOUNDARY_PATTERNS.items():
        # Skip overly short ambiguous 2-char abbreviations unless followed by lab delimiter/unit context
        if len(alias) <= 2:
            continue
        if pat.search(lower):
            return LAB_TEST_ALIASES[alias]
    return None


def check_value_unit_plausibility(
    canonical_name: Optional[str],
    numeric_value: Optional[float],
    unit: Optional[str],
) -> Optional[str]:
    """
    Conservative consistency check for suspicious value-to-unit pairs.
    Returns an explanatory warning string or None. Never alters data.
    """
    if unit is None and numeric_value is None:
        return None
    u_norm = re.sub(r"\s+", "", str(unit or "").lower()).replace("μ", "u").replace("µ", "u")

    if canonical_name and unit:
        allowed = PLAUSIBLE_TEST_UNITS.get(canonical_name)
        if allowed and u_norm not in allowed:
            return (
                f"Unit '{unit}' is unusual for {canonical_name}; verify against source report columns."
            )

    if u_norm == "%" and numeric_value is not None:
        if numeric_value < 0 or numeric_value > 100:
            return f"Percentage value {numeric_value}% falls outside 0–100%; verify decimal or unit."
        if canonical_name and canonical_name not in PLAUSIBLE_PCT_TESTS and canonical_name in PLAUSIBLE_TEST_UNITS:
            return f"Percentage unit '%' may reflect column misalignment for {canonical_name}."

    if numeric_value is not None and numeric_value < 0:
        return f"Negative numeric value ({numeric_value}) is unusual for standard blood counts; verify OCR sign."

    return None


# Concise educational everyday descriptions for lay-friendly report rendering (non-diagnostic)
PLAIN_LANGUAGE_TEST_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "Hemoglobin": {
        "technical": "Iron-containing metalloprotein in erythrocytes that transports oxygen from the lungs to tissues.",
        "plain": "Measures the oxygen-carrying protein inside your red blood cells.",
    },
    "White Blood Cell Count": {
        "technical": "Total circulating leukocyte concentration reflecting immune system activity and bone marrow output.",
        "plain": "Counts the immune cells in your blood that help fight infection and inflammation.",
    },
    "Red Blood Cell Count": {
        "technical": "Concentration of circulating erythrocytes responsible for oxygen delivery and carbon dioxide removal.",
        "plain": "Counts the total number of oxygen-carrying red cells in a sample of your blood.",
    },
    "Hematocrit": {
        "technical": "Volumetric percentage of whole blood occupied by packed red blood cells.",
        "plain": "Shows what percentage of your blood volume is made up of red blood cells.",
    },
    "Mean Corpuscular Volume": {
        "technical": "Average volume of an individual red blood cell (fL), used to classify red cell size patterns.",
        "plain": "Measures the average size of your red blood cells (whether they run smaller or larger than usual).",
    },
    "Platelet Count": {
        "technical": "Concentration of thrombocytes (platelets) responsible for primary hemostasis and clot formation.",
        "plain": "Counts the tiny cell fragments that help your blood clot to stop bleeding.",
    },
    "Neutrophils": {
        "technical": "Granulocytic white blood cells primarily involved in acute inflammatory and bacterial defense.",
        "plain": "A type of white blood cell that acts as a first responder against infections.",
    },
    "Lymphocytes": {
        "technical": "Mononuclear immune cells (T, B, NK cells) coordinating adaptive and viral immune responses.",
        "plain": "A major group of immune cells that helps protect against viruses and regulate immunity.",
    },
    "HbA1c": {
        "technical": "Glycated hemoglobin percentage reflecting average blood glucose exposure over ~2-3 months.",
        "plain": "Shows your average blood sugar level over the past 2 to 3 months rather than a single moment.",
    },
    "Glucose": {
        "technical": "Circulating blood glucose concentration at the time of blood draw.",
        "plain": "Measures the amount of sugar in your blood when the sample was taken.",
    },
    "Fasting Blood Sugar": {
        "technical": "Plasma glucose concentration measured after at least 8 hours of fasting.",
        "plain": "Measures your baseline blood sugar level before eating.",
    },
    "Creatinine": {
        "technical": "Muscle breakdown byproduct cleared by renal glomerular filtration.",
        "plain": "A waste product filtered by your kidneys; doctors look at it to check kidney filtering.",
    },
    "TSH": {
        "technical": "Pituitary thyroid-stimulating hormone regulating thyroid gland hormone production.",
        "plain": "A signal hormone from the brain that tells how hard your thyroid gland is working.",
    },
    "ALT": {
        "technical": "Alanine aminotransferase enzyme concentrated primarily in hepatocellular tissue.",
        "plain": "An enzyme found mainly inside liver cells that doctors check when looking at liver health.",
    },
    "AST": {
        "technical": "Aspartate aminotransferase enzyme present in liver, heart, and skeletal muscle cells.",
        "plain": "An enzyme found in the liver and muscles that helps evaluate tissue stress or liver health.",
    },
    "Total Cholesterol": {
        "technical": "Combined cholesterol carried across HDL, LDL, and VLDL lipoprotein particles.",
        "plain": "Measures the overall amount of cholesterol circulating in your blood.",
    },
    "LDL Cholesterol": {
        "technical": "Low-density lipoprotein cholesterol that can deposit in arterial walls when elevated.",
        "plain": "Often called 'LDL' or the type of cholesterol that doctors watch carefully for heart and vessel risk.",
    },
    "HDL Cholesterol": {
        "technical": "High-density lipoprotein cholesterol involved in reverse cholesterol transport.",
        "plain": "Often called 'HDL' or protective cholesterol because it helps clear extra cholesterol from blood vessels.",
    },
    "Triglycerides": {
        "technical": "Circulating neutral lipid esters serving as energy transport molecules.",
        "plain": "A type of fat in the blood that reflects how your body stores and uses extra energy from food.",
    },
}


RELATED_MARKER_CLUSTERS: List[Dict[str, Any]] = [
    {
        "cluster_id": "cbc_red_cell",
        "label": "Red blood cell / oxygen-carrying pattern",
        "analytes": {"Hemoglobin", "Red Blood Cell Count", "Hematocrit", "Mean Corpuscular Volume", "Mean Corpuscular Hemoglobin", "Mean Corpuscular Hemoglobin Concentration", "Red Cell Distribution Width"},
        "tentative_note": "Multiple red blood cell measurements appear together; clinicians interpret red cell count, hemoglobin, and cell size (MCV) alongside iron studies or clinical history rather than one number alone.",
    },
    {
        "cluster_id": "cbc_immune_clot",
        "label": "White blood cell & platelet pattern",
        "analytes": {"White Blood Cell Count", "Platelet Count", "Neutrophils", "Neutrophil Percentage", "Lymphocytes", "Lymphocyte Percentage"},
        "tentative_note": "White blood cell and differential/platelet values are evaluated together with recent infections, inflammation, or medications.",
    },
    {
        "cluster_id": "glycemic",
        "label": "Blood sugar (glycemic) markers",
        "analytes": {"Glucose", "Fasting Blood Sugar", "Random Blood Sugar", "Postprandial Blood Sugar", "HbA1c"},
        "tentative_note": "Point-in-time glucose and longer-term HbA1c offer complementary views of blood sugar control when fasting timing and diet are known.",
    },
    {
        "cluster_id": "lipid_panel",
        "label": "Lipid panel markers",
        "analytes": {"Total Cholesterol", "LDL Cholesterol", "HDL Cholesterol", "Triglycerides", "VLDL Cholesterol"},
        "tentative_note": "Cholesterol subfractions and triglycerides are interpreted together as part of overall cardiovascular risk assessment.",
    },
    {
        "cluster_id": "renal_panel",
        "label": "Kidney-related markers",
        "analytes": {"Creatinine", "Blood Urea Nitrogen", "Urea", "Uric Acid"},
        "tentative_note": "Creatinine, BUN, and urea are assessed alongside hydration status, age, sex, and repeat trends when checking kidney filtering.",
    },
    {
        "cluster_id": "liver_panel",
        "label": "Liver-related enzymes & proteins",
        "analytes": {"ALT", "AST", "Alkaline Phosphatase", "Total Bilirubin", "Bilirubin", "Direct Bilirubin", "Albumin"},
        "tentative_note": "Liver enzymes, bilirubin, and albumin are interpreted as a group with medication history and physical findings.",
    },
    {
        "cluster_id": "thyroid_panel",
        "label": "Thyroid function markers",
        "analytes": {"TSH", "T3", "T4", "FT3", "FT4"},
        "tentative_note": "TSH and thyroid hormone levels (T3/T4/free fractions) reflect feedback balance rather than a single standalone number.",
    },
]
