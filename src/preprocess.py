import cv2
import numpy as np
from sklearn.decomposition import PCA
from PIL import Image, ExifTags

def load_image_exif(path):
    img = Image.open(path)

    try:
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break

        exif = img._getexif()

        if exif is not None and orientation in exif:
            o = exif[orientation]

            if o == 3:
                img = img.rotate(180, expand=True)
            elif o == 6:
                img = img.rotate(270, expand=True)
            elif o == 8:
                img = img.rotate(90, expand=True)

    except:
        pass

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ============================================================
# 2. TÍNH GÓC NGHIÊNG BẰNG PCA
# ============================================================
def estimate_angle_pca(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Threshold đảo: text = trắng
    _, bw = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    coords = np.column_stack(np.where(bw > 0))
    if len(coords) == 0:
        return 0

    pca = PCA(n_components=1)
    pca.fit(coords)

    angle = np.arctan2(pca.components_[0, 1],
                       pca.components_[0, 0]) * 180 / np.pi

    # Chuẩn hóa về [-45, 45]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90

    return angle


# ============================================================
# 3. XOAY ẢNH KHÔNG MẤT DỮ LIỆU
# ============================================================
def rotate_image_full(img, angle):
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Kích thước ảnh mới
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    # Cập nhật tọa độ tâm mới
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    return cv2.warpAffine(
        img, M, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )


# ============================================================
# 4. TỰ PHÁT HIỆN XOAY 90°
# ============================================================
def auto_fix_90(img):
    h, w = img.shape[:2]

    if h > w * 1.3:
        print("[INFO] Auto rotate 90°")
        return rotate_image_full(img, 90)

    return img


# ============================================================
# 5. DESKEW CHÍNH – ĐÃ FIX XOAY SAI
# ============================================================
def deskew_image(img):
    img = auto_fix_90(img)

    angle = estimate_angle_pca(img)
    print(f"[INFO] PCA detected angle: {angle:.2f}°")

    # Bỏ góc quá lớn (PCA sai)
    if abs(angle) > 5:
        print("[WARN] Angle too large → probably wrong → skip deskew.")
        return img

    # Góc quá nhỏ → không xoay
    if abs(angle) < 1.5:
        print("[INFO] Angle tiny → no rotation applied.")
        return img

    corrected = rotate_image_full(img, -angle)
    return corrected

def preprocess_image(img):
    """
    Tiền xử lý ảnh để chuẩn bị cho text detection
    Sử dụng ảnh gốc hoặc ảnh grayscale tùy theo điều kiện
    """
    img = deskew_image(img)
    # Chuyển sang grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Giảm nhiễu nhẹ
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Tăng cường độ tương phản
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Không thresholding vì nó làm mất thông tin cho model EAST
    # Model EAST cần ảnh xám/màu để phát hiện text tốt hơn

    return enhanced

