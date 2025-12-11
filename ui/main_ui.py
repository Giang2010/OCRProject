import cv2
import fitz
import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QLabel, QPushButton, QTextEdit, QFileDialog,
    QVBoxLayout, QHBoxLayout, QTabWidget, QScrollArea, QSpinBox, QMessageBox
)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from src.text_recognition import recognize_text, extract_text_from_boxes, recognize_text_box
from src.text_detection import load_east_model, detect_text_regions, draw_boxes
from src.preprocess import preprocess_image

class ProcessThread(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, image):
        super().__init__()
        self.image = image

    def run(self):
        try:
            self.progress.emit("Đang tiền xử lý ảnh...")
            preprocessed = preprocess_image(self.image)

            self.progress.emit("Đang phát hiện text...")
            net = load_east_model()
            boxes = detect_text_regions(net, preprocessed)

            self.progress.emit("Đang vẽ vùng text...")
            detected = draw_boxes(preprocessed, boxes)

            self.progress.emit("Đang nhận dạng text...")

            #text = recognize_text(preprocessed)
            #text = recognize_text_from_east_boxes(preprocessed, boxes, progress_callback=self.progress.emit)
            all_texts = []

            for i, (x_min, y_min, x_max, y_max) in enumerate(boxes):
                # Lấy từng ROI
                roi = preprocessed[y_min:y_max, x_min:x_max]

                # OCR từng box
                text_item = recognize_text_box(roi)
                print(text_item)
                all_texts.append(text_item)

            # Gộp toàn bộ text
            text = "\n".join(all_texts)
            self.finished.emit({
                'original': self.image,
                'preprocessed': preprocessed,
                'detected': detected,
                'text': text,
                'boxes': boxes
            })
        except Exception as e:
            self.error.emit(f"Lỗi: {str(e)}")

class MainOCRUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OCR - Text Detection & Recognition")
        self.setGeometry(100, 100, 1600, 900)
        self.current_images = []
        self.current_page = 0
        self.processing_thread = None

        # Main layout
        main_layout = QHBoxLayout()

        # Left panel - Image displays
        left_panel = QVBoxLayout()

        # Tab for different views
        self.tab_widget = QTabWidget()

        # Original image tab
        scroll1 = QScrollArea()
        scroll1.setWidgetResizable(True)
        self.label_original = QLabel("Ảnh gốc")
        self.label_original.setStyleSheet("background-color: #f9f9f9;")
        self.label_original.setAlignment(Qt.AlignCenter)
        self.label_original.setScaledContents(False)
        scroll1.setWidget(self.label_original)
        self.tab_widget.addTab(scroll1, "Ảnh gốc")

        # Preprocessed image tab
        scroll2 = QScrollArea()
        scroll2.setWidgetResizable(True)
        self.label_preprocessed = QLabel("Ảnh tiền xử lý")
        self.label_preprocessed.setStyleSheet("background-color: #f9f9f9;")
        self.label_preprocessed.setAlignment(Qt.AlignCenter)
        self.label_preprocessed.setScaledContents(False)
        scroll2.setWidget(self.label_preprocessed)
        self.tab_widget.addTab(scroll2, "Tiền xử lý")

        # Detected text regions tab
        scroll3 = QScrollArea()
        scroll3.setWidgetResizable(True)
        self.label_detected = QLabel("Vùng text phát hiện")
        self.label_detected.setStyleSheet("background-color: #f9f9f9;")
        self.label_detected.setAlignment(Qt.AlignCenter)
        self.label_detected.setScaledContents(False)
        scroll3.setWidget(self.label_detected)
        self.tab_widget.addTab(scroll3, "Text phát hiện")

        left_panel.addWidget(self.tab_widget)

        # Page navigation for PDF
        nav_layout = QHBoxLayout()
        self.label_page_info = QLabel("Trang: 1")
        self.btn_prev_page = QPushButton("◀ Trang trước")
        self.btn_next_page = QPushButton("Trang sau ▶")
        self.btn_prev_page.clicked.connect(self.prev_page)
        self.btn_next_page.clicked.connect(self.next_page)
        nav_layout.addWidget(self.btn_prev_page)
        nav_layout.addWidget(self.label_page_info)
        nav_layout.addWidget(self.btn_next_page)
        left_panel.addLayout(nav_layout)

        # Right panel - Controls and text
        right_panel = QVBoxLayout()

        # File selection
        file_layout = QHBoxLayout()
        self.btn_load_image = QPushButton("📷 Chọn ảnh")
        self.btn_load_pdf = QPushButton("📄 Chọn PDF")
        self.btn_load_image.clicked.connect(self.load_image)
        self.btn_load_pdf.clicked.connect(self.load_pdf)
        file_layout.addWidget(self.btn_load_image)
        file_layout.addWidget(self.btn_load_pdf)
        right_panel.addLayout(file_layout)

        # Processing button
        self.btn_process = QPushButton("⚙️ Xử lý")
        self.btn_process.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        self.btn_process.clicked.connect(self.process_image)
        right_panel.addWidget(self.btn_process)

        # Status label
        self.label_status = QLabel("Sẵn sàng")
        self.label_status.setStyleSheet("color: #666; font-style: italic;")
        right_panel.addWidget(self.label_status)

        # Text result
        right_panel.addWidget(QLabel("📝 Kết quả nhận dạng:"))
        self.text_box = QTextEdit()
        self.text_box.setMinimumHeight(300)
        self.text_box.setReadOnly(False)
        right_panel.addWidget(self.text_box)

        # Export button
        self.btn_export = QPushButton("💾 Xuất kết quả")
        self.btn_export.setStyleSheet("background-color: #2196F3; color: white; padding: 10px;")
        self.btn_export.clicked.connect(self.export_text)
        right_panel.addWidget(self.btn_export)

        # Add panels to main layout
        main_layout.addLayout(left_panel, 3)
        main_layout.addLayout(right_panel, 1)

        self.setLayout(main_layout)

    def show_image(self, img, label):
        if img is None:
            return
        
        try:
            if len(img.shape) == 2:  # Grayscale
                qimg = QImage(img.data, img.shape[1], img.shape[0], img.shape[1], QImage.Format_Grayscale8)
            else:  # Color
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
            
            pix = QPixmap.fromImage(qimg)
            
            # Hiển thị ảnh với kích thước gốc hoặc scaled tùy theo kích thước label
            max_width = label.parentWidget().width() if label.parentWidget() else 800
            max_height = label.parentWidget().height() if label.parentWidget() else 600
            
            # Scale ảnh để fit vào khung nhưng giữ aspect ratio
            if pix.width() > max_width or pix.height() > max_height:
                scaled_pix = pix.scaledToWidth(max_width - 20, Qt.SmoothTransformation)
                if scaled_pix.height() > max_height:
                    scaled_pix = pix.scaledToHeight(max_height - 20, Qt.SmoothTransformation)
                label.setPixmap(scaled_pix)
            else:
                label.setPixmap(pix)
        except Exception as e:
            print(f"Error displaying image: {e}")

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn ảnh", "",
            "Image files (*.jpg *.jpeg *.png *.bmp *.tiff);;All files (*)"
        )
        if file_path:
            img = cv2.imread(file_path)
            if img is not None:
                self.current_images = [img]
                self.current_page = 0
                self.update_display()
                self.label_status.setText(f"Đã tải: {file_path}")
            else:
                QMessageBox.warning(self, "Lỗi", "Không thể đọc file ảnh")

    def load_pdf(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Chọn PDF", "",
            "PDF files (*.pdf);;All files (*)"
        )
        if file_path:
            try:
                self.label_status.setText("Đang chuyển đổi PDF...")
                self.repaint()
                
                pdf_document = fitz.open(file_path)
                self.current_images = []
                
                for page_num in range(len(pdf_document)):
                    page = pdf_document[page_num]
                    # Render page to image at 150 DPI
                    pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))
                    # Convert to numpy array
                    img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    # Convert RGB to BGR for OpenCV
                    if pix.n == 4:  # RGBA
                        img_bgr = cv2.cvtColor(img_data[:, :, :3], cv2.COLOR_RGB2BGR)
                    else:  # RGB
                        img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
                    self.current_images.append(img_bgr)
                
                pdf_document.close()
                self.current_page = 0
                self.update_display()
                self.label_status.setText(f"Đã tải PDF: {len(self.current_images)} trang")
            except Exception as e:
                QMessageBox.critical(self, "Lỗi", f"Không thể đọc PDF: {str(e)}")

    def update_display(self):
        if not self.current_images:
            return
        
        img = self.current_images[self.current_page]
        self.show_image(img, self.label_original)
        self.label_page_info.setText(f"Trang: {self.current_page + 1}/{len(self.current_images)}")
        
        self.btn_prev_page.setEnabled(self.current_page > 0)
        self.btn_next_page.setEnabled(self.current_page < len(self.current_images) - 1)

    def prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self.update_display()
            self.text_box.clear()

    def next_page(self):
        if self.current_page < len(self.current_images) - 1:
            self.current_page += 1
            self.update_display()
            self.text_box.clear()

    def process_image(self):
        if not self.current_images:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng chọn ảnh hoặc PDF trước")
            return
        
        self.btn_process.setEnabled(False)
        self.processing_thread = ProcessThread(self.current_images[self.current_page])
        self.processing_thread.progress.connect(self.update_status)
        self.processing_thread.finished.connect(self.on_processing_finished)
        self.processing_thread.error.connect(self.on_processing_error)
        self.processing_thread.start()

    def update_status(self, message):
        self.label_status.setText(message)
        self.repaint()

    def on_processing_finished(self, results):
        self.show_image(results['original'], self.label_original)
        self.show_image(results['preprocessed'], self.label_preprocessed)
        self.show_image(results['detected'], self.label_detected)
        self.text_box.setText(results['text'])
        self.label_status.setText("Hoàn thành xử lý")
        self.btn_process.setEnabled(True)

    def on_processing_error(self, error_msg):
        QMessageBox.critical(self, "Lỗi xử lý", error_msg)
        self.label_status.setText("Lỗi trong xử lý")
        self.btn_process.setEnabled(True)

    def export_text(self):
        if not self.text_box.toPlainText():
            QMessageBox.warning(self, "Cảnh báo", "Không có text để xuất")
            return
        
        path, _ = QFileDialog.getSaveFileName(
            self, "Lưu text", "",
            "Text files (*.txt);;All files (*)"
        )
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(self.text_box.toPlainText())
                QMessageBox.information(self, "Thành công", f"Đã lưu: {path}")
            except Exception as e:
                QMessageBox.critical(self, "Lỗi", f"Không thể lưu file: {str(e)}")
