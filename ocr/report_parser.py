import os
from ocr.ocr_reader import extract_text_from_pdf, extract_text_from_image
from ocr.parameter_extractor import extract_parameters

def parse_report_file(file_path):
    """
    Coordinator function:
    1. Determines file type (PDF vs Image)
    2. Runs text extraction
    3. Extracts target heart disease prediction parameters
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    _, ext = os.path.splitext(file_path.lower())
    
    if ext == '.pdf':
        raw_text = extract_text_from_pdf(file_path)
    elif ext in ['.jpg', '.jpeg', '.png']:
        raw_text = extract_text_from_image(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Allowed types: PDF, JPG, JPEG, PNG.")

    if not raw_text.strip():
        raise RuntimeError("No text could be extracted from the document. Please check the scan/photo quality.")

    parameters = extract_parameters(raw_text)
    
    return {
        "success": True,
        "raw_text": raw_text,
        "parameters": parameters
    }
