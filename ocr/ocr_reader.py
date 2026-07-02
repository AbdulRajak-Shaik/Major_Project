import os
import cv2
import pdfplumber
from PIL import Image
import pytesseract

# Try to configure Tesseract path on Windows
TESSERACT_COMMON_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\Dell\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"
]

for path in TESSERACT_COMMON_PATHS:
    if os.path.exists(path):
        pytesseract.pytesseract.tesseract_cmd = path
        break

def preprocess_image_for_ocr(image_path):
    """
    Load image and apply OpenCV preprocessing to optimize OCR text extraction.
    - Convert to grayscale
    - Apply Otsu's thresholding/binarization
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not open or read the image: {image_path}")
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply thresholding to get a clean black/white image
    processed_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    
    # Save a temporary preprocessed image to run OCR on
    temp_processed_path = image_path + ".preprocessed.png"
    cv2.imwrite(temp_processed_path, processed_img)
    return temp_processed_path

def extract_text_from_image(image_path):
    """
    Extract text from JPG/PNG/JPEG images.
    """
    preprocessed_path = None
    try:
        preprocessed_path = preprocess_image_for_ocr(image_path)
        text = pytesseract.image_to_string(Image.open(preprocessed_path))
        return text
    except pytesseract.TesseractNotFoundError:
        raise RuntimeError("Tesseract OCR engine is not installed or not in system PATH.")
    except Exception as e:
        # Fallback to direct OCR if preprocessing fails
        try:
            return pytesseract.image_to_string(Image.open(image_path))
        except Exception as inner_e:
            raise RuntimeError(f"OCR Image extraction failed: {str(inner_e)}")
    finally:
        if preprocessed_path and os.path.exists(preprocessed_path):
            try:
                os.remove(preprocessed_path)
            except OSError:
                pass

def extract_text_from_pdf(pdf_path):
    """
    Extract text from PDF reports.
    First tries digital text extraction via pdfplumber.
    Falls back to OCR if digital text is empty (scanned PDF).
    """
    extracted_text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    extracted_text += text + "\n"
                    
        # If no digital text found, try OCR on the PDF pages
        if not extracted_text.strip():
            print("No digital text found in PDF. Attempting OCR on PDF pages...")
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    try:
                        # Render the page to a PIL Image (pdfplumber renders page)
                        img = page.to_image(resolution=150).original
                        page_text = pytesseract.image_to_string(img)
                        extracted_text += page_text + "\n"
                    except Exception as ocr_err:
                        print(f"Failed to OCR page {i+1}: {ocr_err}")
                        
        return extracted_text
    except pytesseract.TesseractNotFoundError:
        raise RuntimeError("Tesseract OCR engine is not installed or not in system PATH.")
    except Exception as e:
        raise RuntimeError(f"PDF extraction failed: {str(e)}")
