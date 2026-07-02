import re

def extract_parameters(text):
    """
    Parse OCR/extracted text using regex patterns to find heart disease risk parameters.
    Returns a dictionary of mapped values (or None if not found).
    """
    extracted = {}
    text_lower = text.lower()

    # Helper helper to convert matches to floats or ints
    def safe_parse_numeric(val, to_type=int):
        try:
            # Strip non-numeric except dot for float
            sanitized = re.sub(r'[^\d.]', '', val)
            if not sanitized:
                return None
            return to_type(float(sanitized))
        except (ValueError, TypeError):
            return None

    # Universal separator pattern to match colons, spaces, equals, and hyphens (with optional parens)
    sep = r'[():\s=-]*'
    # Restrict value capture to same-line characters (space, tab, letters, digits, dots, parens, hyphens)
    val_capture = r'([a-z0-9 \t().-]+)'

    # 1. Age
    age_match = re.search(rf'\bage\b{sep}(\d+)', text_lower)
    if not age_match:
        age_match = re.search(r'(\d+)\s*(?:years|yrs)\s*(?:old)?\b', text_lower)
    if age_match:
        extracted['age'] = safe_parse_numeric(age_match.group(1))

    # 2. Sex (1=Male, 0=Female)
    sex_match = re.search(rf'\b(?:sex|gender)\b{sep}([a-z0-9]+)', text_lower)
    if sex_match:
        val = sex_match.group(1).strip()
        if val.startswith('m') or val == '1' or val == 'male':
            extracted['sex'] = 1
        elif val.startswith('f') or val == '0' or val == 'female':
            extracted['sex'] = 0
    else:
        if 'female' in text_lower:
            extracted['sex'] = 0
        elif 'male' in text_lower:
            extracted['sex'] = 1

    # 3. Chest Pain Type (cp) (0-3)
    cp_match = re.search(rf'\b(?:cp|chest\s*pain(?:\s*type)?)\b{sep}{val_capture}', text_lower)
    if cp_match:
        val = cp_match.group(1).strip()
        num_val = safe_parse_numeric(val)
        if num_val is not None and 0 <= num_val <= 3:
            extracted['cp'] = num_val
        elif 'atypical' in val:
            extracted['cp'] = 1
        elif 'typical' in val:
            extracted['cp'] = 0
        elif 'non-anginal' in val or 'non anginal' in val:
            extracted['cp'] = 2
        elif 'asymptomatic' in val:
            extracted['cp'] = 3

    # 4. Resting Blood Pressure (trestbps) (mmHg)
    bp_match = re.search(rf'\b(?:trestbps|bp|blood\s*pressure|resting\s*bp|resting\s*blood\s*pressure)\b{sep}(\d+)', text_lower)
    if bp_match:
        extracted['trestbps'] = safe_parse_numeric(bp_match.group(1))

    # 5. Cholesterol (chol) (mg/dl)
    chol_match = re.search(rf'\b(?:chol|cholesterol|total\s*cholesterol)\b{sep}(\d+)', text_lower)
    if chol_match:
        extracted['chol'] = safe_parse_numeric(chol_match.group(1))

    # 6. Fasting Blood Sugar (fbs) (1 if >120 mg/dl, 0 if <=120 mg/dl)
    fbs_match = re.search(rf'\b(?:fbs|fasting\s*bs|fasting\s*blood\s*sugar|fasting\s*sugar|fasting\s*glucose)\b{sep}{val_capture}', text_lower)
    if fbs_match:
        val = fbs_match.group(1).strip()
        num_val = safe_parse_numeric(val)
        if num_val is not None:
            if num_val in [0, 1] and len(val) == 1:
                extracted['fbs'] = int(num_val)
            else:
                extracted['fbs'] = 1 if num_val > 120 else 0
        elif 'normal' in val or 'low' in val:
            extracted['fbs'] = 0
        elif 'high' in val or 'elevated' in val:
            extracted['fbs'] = 1

    # 7. Resting Electrocardiographic Results (restecg) (0-2)
    ecg_match = re.search(rf'\b(?:restecg|rest\s*ecg|ecg|electrocardiographic)\b{sep}{val_capture}', text_lower)
    if ecg_match:
        val = ecg_match.group(1).strip()
        num_val = safe_parse_numeric(val)
        if num_val is not None and 0 <= num_val <= 2:
            extracted['restecg'] = num_val
        elif 'normal' in val:
            extracted['restecg'] = 0
        elif 'st-t' in val or 'abnormality' in val:
            extracted['restecg'] = 1
        elif 'hypertrophy' in val or 'lvh' in val:
            extracted['restecg'] = 2

    # 8. Maximum Heart Rate Achieved (thalach)
    hr_match = re.search(rf'\b(?:thalach|max\s*hr|max\s*heart\s*rate|maximum\s*heart\s*rate)\b{sep}(\d+)', text_lower)
    if hr_match:
        extracted['thalach'] = safe_parse_numeric(hr_match.group(1))

    # 9. Exercise-Induced Angina (exang) (1 = yes; 0 = no)
    exang_match = re.search(rf'\b(?:exang|ex\s*angina|exercise\s*angina|exercise\s*induced\s*angina|angina\s*(?:on|with|induced\s*by)?\s*exercise)\b{sep}([a-z0-9]+)', text_lower)
    if exang_match:
        val = exang_match.group(1).strip()
        if val in ['yes', 'y', '1', 'positive', 'present', 'true']:
            extracted['exang'] = 1
        elif val in ['no', 'n', '0', 'negative', 'absent', 'nil', 'none', 'false']:
            extracted['exang'] = 0

    # 10. ST Depression (oldpeak) (float)
    op_match = re.search(rf'\b(?:oldpeak|st\s*depression|depression)\b{sep}(\d+(?:\.\d+)?)', text_lower)
    if op_match:
        extracted['oldpeak'] = safe_parse_numeric(op_match.group(1), to_type=float)

    # 11. Slope (slope) (0-2)
    slope_match = re.search(rf'\b(?:slope|st\s*slope)\b{sep}{val_capture}', text_lower)
    if slope_match:
        val = slope_match.group(1).strip()
        num_val = safe_parse_numeric(val)
        if num_val is not None and 0 <= num_val <= 2:
            extracted['slope'] = num_val
        elif 'up' in val or 'upsloping' in val:
            extracted['slope'] = 0
        elif 'flat' in val:
            extracted['slope'] = 1
        elif 'down' in val or 'downsloping' in val:
            extracted['slope'] = 2

    # 12. Number of Major Vessels (ca) (0-3)
    ca_match = re.search(rf'\b(?:ca|vessels|major\s*vessels|number\s*of\s*vessels)\b{sep}(\d+)', text_lower)
    if ca_match:
        num_val = safe_parse_numeric(ca_match.group(1))
        if num_val is not None and 0 <= num_val <= 4:
            extracted['ca'] = num_val

    # 13. Thalassemia (thal) (0-3)
    thal_match = re.search(r'\b(?:thal|thalassemia)\b[a-z\s()]*[-::\s=]+([a-z0-9 \t().-]+)', text_lower)
    if thal_match:
        val = thal_match.group(1).strip()
        num_val = safe_parse_numeric(val)
        if num_val is not None and 0 <= num_val <= 3:
            extracted['thal'] = num_val
        elif 'normal' in val:
            extracted['thal'] = 2
        elif 'fixed' in val:
            extracted['thal'] = 1
        elif 'reversible' in val:
            extracted['thal'] = 3

    return extracted
