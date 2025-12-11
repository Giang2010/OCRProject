import cv2
import numpy as np

def load_east_model(model_path="models/frozen_east_text_detection.pb"):
    return cv2.dnn.readNet(model_path)

def non_max_suppression(boxes, probs=None, overlapThresh=0.4):
    """
    Áp dụng Non-Maximum Suppression để loại bỏ các box trùng lặp
    """
    if len(boxes) == 0:
        return []

    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    pick = []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = np.argsort(y2)

    if probs is not None:
        idxs = np.argsort(probs)

    while len(idxs) > 0:
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        overlap = (w * h) / area[idxs[:last]]

        idxs = np.delete(idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0])))

    return boxes[pick].astype("int")

def detect_text_regions(net, image, conf_threshold=0.2):
    orig = image.copy()

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    H, W = image.shape[:2]

    newW = (W // 32) * 32
    newH = (H // 32) * 32

    rW = W / float(newW)
    rH = H / float(newH)

    resized = cv2.resize(image, (newW, newH))
    blob = cv2.dnn.blobFromImage(
        resized, 1.0, (newW, newH),
        (123.68, 116.78, 103.94), swapRB=True, crop=False
    )

    net.setInput(blob)
    scores, geometry = net.forward([
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3"
    ])

    rects = []
    confidences = []

    numRows, numCols = scores.shape[2:4]

    for y in range(numRows):
        scoresData = scores[0, 0, y]
        xData0 = geometry[0, 0, y]
        xData1 = geometry[0, 1, y]
        xData2 = geometry[0, 2, y]
        xData3 = geometry[0, 3, y]
        anglesData = geometry[0, 4, y]

        for x in range(numCols):
            if scoresData[x] < conf_threshold:
                continue

            offsetX, offsetY = (x * 4.0, y * 4.0)

            angle = anglesData[x]
            cos = np.cos(angle)
            sin = np.sin(angle)

            h = xData0[x] + xData2[x]
            w = xData1[x] + xData3[x]

            endX = int(offsetX + (cos * xData1[x]) + (sin * xData2[x]))
            endY = int(offsetY - (sin * xData1[x]) + (cos * xData2[x]))

            startX = int(endX - w)
            startY = int(endY - h)

            rects.append((startX, startY, endX, endY))
            confidences.append(scoresData[x])

    boxes = []
    for (startX, startY, endX, endY) in rects:
        startX = int(startX * rW)
        startY = int(startY * rH)
        endX = int(endX * rW)
        endY = int(endY * rH)
        boxes.append([startX, startY, endX, endY])

    boxes = np.array(boxes)
    confidences = np.array(confidences)

    if len(boxes) > 0:
        boxes = non_max_suppression(boxes, probs=confidences, overlapThresh=0.2)

        # Gộp các box nhỏ thành cụm text tự nhiên
        boxes = merge_boxes_by_row(boxes)
        #boxes = group_text_boxes_auto(boxes, image.shape)


        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        return [tuple(b) for b in boxes]

    return []

def group_text_boxes_auto(boxes, image_shape):
    """
    Gộp các box nhỏ từ EAST thành box lớn cho mỗi cụm text
    """
    if len(boxes) == 0:
        return []

    # Tạo mask rỗng
    mask = np.zeros(image_shape[:2], dtype=np.uint8)

    # Vẽ tất cả các box nhỏ lên mask
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    # Dilation nhỏ để nối các chữ gần nhau (kernel nhỏ, không cố định)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    dilated = cv2.dilate(mask, kernel, iterations=1)

    # Tìm contours, mỗi contour = 1 cụm text
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grouped_boxes = [cv2.boundingRect(c) for c in contours]  # x, y, w, h
    grouped_boxes = [(x, y, x+w, y+h) for (x, y, w, h) in grouped_boxes]

    return grouped_boxes

def merge_boxes_by_row(boxes, y_threshold=15):
    """
    Gộp các box có y gần nhau (cùng 1 dòng text)
    """

    # boxes có thể là numpy array → không dùng "if not boxes"
    if boxes is None or len(boxes) == 0:
        return []

    # Nếu là numpy array → chuyển sang list để tránh lỗi so sánh
    boxes = np.array(boxes).tolist()

    # Sắp xếp box theo y_min
    boxes = sorted(boxes, key=lambda b: b[1])

    lines = []
    current_line = [boxes[0]]

    def y_center(b):
        return (b[1] + b[3]) / 2

    for b in boxes[1:]:
        prev_center = y_center(current_line[-1])
        curr_center = y_center(b)

        if abs(curr_center - prev_center) <= y_threshold:
            current_line.append(b)
        else:
            lines.append(current_line)
            current_line = [b]

    lines.append(current_line)

    merged_boxes = []
    for line in lines:
        xs = [b[0] for b in line]
        ys = [b[1] for b in line]
        xe = [b[2] for b in line]
        ye = [b[3] for b in line]
        merged_boxes.append((min(xs), min(ys), max(xe), max(ye)))

    return merged_boxes

def draw_boxes(image, boxes):
    """
    Vẽ các hình chữ nhật phát hiện được lên ảnh
    """
    out = image.copy()

    # Convert to 3-channel if grayscale
    if len(out.shape) == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)

    for (x1, y1, x2, y2) in boxes:
        # Đảm bảo tọa độ hợp lệ
        x1, y1 = max(0, min(x1, x2)), max(0, min(y1, y2))
        x2, y2 = min(out.shape[1], max(x1, x2)), min(out.shape[0], max(y1, y2))

        if x2 > x1 and y2 > y1:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return out

