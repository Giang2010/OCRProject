#import pytesseract
#import cv2
import easyocr
import cv2

# Khởi tạo EasyOCR chỉ 1 lần (tối ưu hiệu năng)
reader = easyocr.Reader(['vi', 'en'])  # hỗ trợ tiếng Việt + tiếng Anh


def recognize_text(image):
    """
    Nhận dạng text sử dụng EasyOCR
    Hỗ trợ tiếng Anh và Tiếng Việt
    """
    # Đảm bảo ảnh là grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Resize nếu ảnh quá nhỏ
    height, width = gray.shape
    if width < 400:
        scale = 400 / width
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Threshold (giúp đọc tốt hơn với chữ in)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # OCR bằng EasyOCR
    results = reader.readtext(thresh)

    # gom text thành 1 chuỗi giống tesseract
    text_output = "\n".join([res[1] for res in results])

    return text_output

def extract_text_from_boxes(image, boxes):
    """
    Nhận dạng text từ danh sách boxes bằng hàm recognize_text().
    boxes: list[(x1, y1, x2, y2)]
    Trả về: list các chuỗi OCR
    """

    extracted_texts = []

    for (x1, y1, x2, y2) in boxes:
        # Cắt vùng ảnh tương ứng với box
        crop = image[y1:y2, x1:x2]

        # OCR vùng crop
        text = recognize_text(crop)

        extracted_texts.append(text)
        print(text)
    return extracted_texts
def recognize_text_box(image):
    """
    OCR từng box nhỏ
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Resize cho OCR chính xác hơn
    h, w = gray.shape
    if w < 100:
        scale = 200 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Binarize
    _, thresh = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # OCR EasyOCR
    results = reader.readtext(thresh)

    # Trả kết quả
    text_output = " ".join([res[1] for res in results])
    return text_output

'''
def recognize_text(image):
    """
    Nhận dạng text sử dụng Tesseract OCR
    Hỗ trợ tiếng Anh và Tiếng Việt
    """
    # Đảm bảo ảnh là grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Tối ưu hóa cho OCR
    # Tăng kích thước ảnh nếu quá nhỏ
    height, width = gray.shape
    if width < 400:
        scale = 400 / width
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    
    # Thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # OCR với Tesseract
    config = "--oem 3 --psm 6 -l eng+vie"
    text = pytesseract.image_to_string(thresh, config=config)
    
    return text

'''