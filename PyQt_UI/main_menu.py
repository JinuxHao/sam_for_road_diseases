import sys
import os
import torch
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox, QGroupBox,
    QListWidget, QSplitter, QSizePolicy, QProgressDialog
)
from PyQt6.QtGui import (
    QPixmap, QImage, QPainter, QPen, QColor, QFont, QBrush)
from PyQt6.QtCore import (
    Qt, QRect, QPoint, QSize)

# =============================================================================
# 路径与参数设置
SAM_PATH = "segment_anything_main"
CHECKPOINTS_PATH = "segment_anything_main\\runs\\sam_b1\\checkpoints\\best_model.pth"
MODEL_TYPE = "vit_b"
# =============================================================================

# 添加项目根目录到 sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# 集成本地训练好的SAM模型
class DiseaseDetectionModel:
    def __init__(self, sam_checkpoint, model_type):
        #导入SAM相关模块
        sys.path.append(SAM_PATH)
        from segment_anything_main.segment_anything import sam_model_registry, SamPredictor
        
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # 加载权重并映射到CPU
        self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint) 
        self.sam.to(self.device)
        self.predictor = SamPredictor(self.sam)

    # 图像检测操作
    def detect(self, image_path, box=None):
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("无法读取图片")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(image_rgb)
        if box is not None:
            input_box = np.array([box])
            masks, scores, _ = self.predictor.predict(box=input_box)
        else:
            masks, scores, _ = self.predictor.predict()
        mask = masks[np.argmax(scores)]
        return mask.astype(np.uint8)  # 0/1


# 图像显示与标注控件
class ImageLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(600, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image_path = ""
        self.original_pixmap = QPixmap()
        self.seg_mask = None  # 二值掩码
        self.current_rect = None
        self.start_point = QPoint()
        self.end_point = QPoint()
        self.drawing = False
        self.prompt_box = None  # 当前提示框
        self.enable_draw_once = False  # 控制只允许绘制一次

    def load_image(self, image_path):

        self.image_path = image_path
        self.original_pixmap = QPixmap(image_path)
        self.seg_mask = None
        self.prompt_box = None
        self.update()

    def set_mask(self, mask):
        self.seg_mask = mask
        self.update()

    def clear_mask_and_box(self):
        self.seg_mask = None
        self.prompt_box = None
        self.enable_draw_once = False
        self.update()

    def paintEvent(self, a0):
        super().paintEvent(a0)
        if self.original_pixmap.isNull():
            return
        
        painter = QPainter(self)
        # 缩放图像适应label
        label_w, label_h = self.width(), self.height()
        pixmap = self.original_pixmap.scaled(label_w, label_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        painter.drawPixmap((label_w - pixmap.width()) // 2, (label_h - pixmap.height()) // 2, pixmap)
        # 叠加掩码
        if self.seg_mask is not None:
            mask = cv2.resize(self.seg_mask, (pixmap.width(), pixmap.height()), interpolation=cv2.INTER_NEAREST)
            mask_img = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
            mask_img[mask == 1] = [255, 0, 0, 100]  # 半透明红色
            qimg = QImage(mask_img.data, mask_img.shape[1], mask_img.shape[0], QImage.Format.Format_RGBA8888)
            painter.drawImage((label_w - pixmap.width()) // 2, (label_h - pixmap.height()) // 2, qimg)
        # 绘制提示框
        if self.prompt_box is not None:
            x1, y1, x2, y2 = self.prompt_box
            scale_x = pixmap.width() / self.original_pixmap.width()
            scale_y = pixmap.height() / self.original_pixmap.height()
            offset_x = (label_w - pixmap.width()) // 2
            offset_y = (label_h - pixmap.height()) // 2
            rect = QRect(
                int(x1 * scale_x) + offset_x, int(y1 * scale_y) + offset_y,
                int((x2 - x1) * scale_x), int((y2 - y1) * scale_y)
            )
            pen = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(rect)
        # 绘制正在绘制的矩形
        if self.drawing and not self.start_point.isNull() and not self.end_point.isNull():
            pen = QPen(QColor(255, 255, 0), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawRect(QRect(self.start_point, self.end_point))

    # 鼠标事件处理用于绘制提示框
    def mousePressEvent(self, ev):
        if self.enable_draw_once and ev.button() == Qt.MouseButton.LeftButton and not self.original_pixmap.isNull():
            self.drawing = True
            self.start_point = ev.pos()
            self.end_point = ev.pos()
            self.update()
        if self.enable_draw_once == False and ev.button() == Qt.MouseButton.LeftButton and not self.original_pixmap.isNull():
            self.prompt_box = None
            self.update()

    def mouseMoveEvent(self, ev):
        if self.drawing:
            self.end_point = ev.pos()
            self.update()

    def mouseReleaseEvent(self, ev):
        if self.drawing:
            self.drawing = False
            self.end_point = ev.pos()
            # 计算在原图上的坐标
            label_w, label_h = self.width(), self.height()
            pixmap = self.original_pixmap.scaled(label_w, label_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            scale_x = self.original_pixmap.width() / pixmap.width()
            scale_y = self.original_pixmap.height() / pixmap.height()
            offset_x = (label_w - pixmap.width()) // 2
            offset_y = (label_h - pixmap.height()) // 2
            x1 = int((min(self.start_point.x(), self.end_point.x()) - offset_x) * scale_x)
            y1 = int((min(self.start_point.y(), self.end_point.y()) - offset_y) * scale_y)
            x2 = int((max(self.start_point.x(), self.end_point.x()) - offset_x) * scale_x)
            y2 = int((max(self.start_point.y(), self.end_point.y()) - offset_y) * scale_y)
            # 限制在图像范围内
            x1 = max(0, min(self.original_pixmap.width() - 1, x1))
            x2 = max(0, min(self.original_pixmap.width() - 1, x2))
            y1 = max(0, min(self.original_pixmap.height() - 1, y1))
            y2 = max(0, min(self.original_pixmap.height() - 1, y2))
            if x2 > x1 and y2 > y1:
                self.prompt_box = [x1, y1, x2, y2]
            else:
                self.prompt_box = None
            self.enable_draw_once = False  # 只允许绘制一次，绘制后关闭
            self.update()

    def enable_draw_box_once(self):
        self.enable_draw_once = True
        self.prompt_box = None
        self.update()

# 主窗口
class RoadDiseaseDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("道路病害分割识别系统")
        self.resize(1000, 600)
        sam_checkpoint = CHECKPOINTS_PATH
        model_type = MODEL_TYPE
        self.detection_model = DiseaseDetectionModel(sam_checkpoint, model_type)
        self.image_label = ImageLabel()
        # ===== 模型路径和图片路径显示 =====
        self.model_path_label = QLabel(f"模型路径: {os.path.abspath(sam_checkpoint)}")
        self.model_path_label.setStyleSheet("color: #555; font-size: 13px; padding: 4px 0;")
        self.image_path_label = QLabel("当前图片路径: ")
        self.image_path_label.setStyleSheet("color: #555; font-size: 13px; padding: 4px 0;")
        # ===== 按钮区 =====
        self.btn_import = QPushButton("导入图片")
        self.btn_run_no_prompt = QPushButton("无提示分割")
        self.btn_draw_box = QPushButton("绘制提示框")
        self.btn_run_with_box = QPushButton("有提示分割")
        self.btn_export = QPushButton("导出分割结果")
        self.btn_select_model = QPushButton("选择模型")
        self.btn_select_model.setMinimumHeight(40)
        self.btn_select_model.clicked.connect(self.select_model)
        # ===== 按钮美化 =====
        btns = [self.btn_import, self.btn_run_no_prompt, self.btn_draw_box, self.btn_run_with_box, self.btn_export, self.btn_select_model]
        for btn in btns:
            btn.setMinimumHeight(40)
        self.btn_run_no_prompt.setEnabled(False)
        self.btn_draw_box.setEnabled(False)
        self.btn_run_with_box.setEnabled(False)
        self.btn_export.setEnabled(False)
        # 左侧按钮布局
        btn_layout = QVBoxLayout()
        btn_layout.addWidget(self.btn_select_model)
        btn_layout.addWidget(self.btn_import)
        btn_layout.addWidget(self.btn_run_no_prompt)
        btn_layout.addWidget(self.btn_draw_box)
        btn_layout.addWidget(self.btn_run_with_box)
        btn_layout.addWidget(self.btn_export)
        btn_layout.addStretch(1)
        btn_widget = QWidget()
        btn_widget.setLayout(btn_layout)
        btn_widget.setMaximumWidth(200)
        btn_widget.setStyleSheet('''
            background-color: #f5f7fa;
            border-right: 2px solid #e0e0e0;
        ''')
        # 右侧图像显示区
        img_layout = QVBoxLayout()
        img_layout.addWidget(self.model_path_label)
        img_layout.addWidget(self.image_path_label)
        img_layout.addWidget(self.image_label)
        img_widget = QWidget()
        img_widget.setLayout(img_layout)
        img_widget.setStyleSheet('''
            background-color: #ffffff;
        ''')
        # 主体水平布局
        main_layout = QHBoxLayout()
        main_layout.addWidget(btn_widget)
        main_layout.addWidget(img_widget, stretch=1)
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        # 信号绑定
        self.btn_import.clicked.connect(self.import_image)
        self.btn_run_no_prompt.clicked.connect(self.run_detection_no_prompt)
        self.btn_draw_box.clicked.connect(self.enable_draw_box)
        self.btn_run_with_box.clicked.connect(self.run_detection_with_box)
        self.btn_export.clicked.connect(self.export_results)

    def import_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            self.image_label.load_image(file_path)
            self.btn_run_no_prompt.setEnabled(True)
            self.btn_draw_box.setEnabled(True)
            self.btn_export.setEnabled(False)
            self.btn_run_with_box.setEnabled(False)
            self.image_label.clear_mask_and_box()
            # ===== 显示当前图片路径 =====
            self.image_path_label.setText(f"当前图片路径: {os.path.abspath(file_path)}")

    def run_detection_no_prompt(self):
        if not self.image_label.image_path:
            QMessageBox.warning(self, "提示", "请先导入图片！")
            return
        progress = QProgressDialog("正在分割，请稍候...", "取消", 0, 0, self)
        progress.setWindowTitle("分割中")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()
        try:
            mask = self.detection_model.detect(self.image_label.image_path, box=None)
            self.image_label.set_mask(mask)
            self.btn_export.setEnabled(True)
            self.btn_run_with_box.setEnabled(False)
        except Exception as e:
            QMessageBox.critical(self, "分割失败", str(e))
        finally:
            progress.close()

    def enable_draw_box(self):
        if not self.image_label.image_path:
            QMessageBox.warning(self, "提示", "请先导入图片！")
            return
        self.image_label.clear_mask_and_box()
        self.btn_run_with_box.setEnabled(True)
        self.btn_export.setEnabled(False)
        self.image_label.enable_draw_box_once()

    def run_detection_with_box(self):
        if not self.image_label.image_path:
            QMessageBox.warning(self, "提示", "请先导入图片！")
            return
        if self.image_label.prompt_box is None:
            QMessageBox.warning(self, "提示", "请先在图片上绘制提示框！")
            return
        progress = QProgressDialog("正在分割，请稍候...", "取消", 0, 0, self)
        progress.setWindowTitle("分割中")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()
        try:
            mask = self.detection_model.detect(self.image_label.image_path, box=self.image_label.prompt_box)
            self.image_label.set_mask(mask)
            self.btn_export.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "分割失败", str(e))
        finally:
            progress.close()

    def export_results(self):
        if self.image_label.seg_mask is None:
            QMessageBox.warning(self, "提示", "请先进行分割！")
            return
        save_path, _ = QFileDialog.getSaveFileName(self, "保存分割结果", "", "PNG Image (*.png)")
        if save_path:
            mask = self.image_label.seg_mask
            mask_img = (mask * 255).astype(np.uint8)
            cv2.imwrite(save_path, mask_img)
            QMessageBox.information(self, "导出成功", f"分割结果已保存到：{save_path}")

    def select_model(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择SAM模型权重", "", "PyTorch Model (*.pth)")
        if file_path:
            # 重新加载模型
            try:
                self.detection_model = DiseaseDetectionModel(file_path, MODEL_TYPE)
                self.model_path_label.setText(f"模型路径: {os.path.abspath(file_path)}")
                QMessageBox.information(self, "模型切换", f"已切换到新模型:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "模型加载失败", str(e))

# 主函数
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RoadDiseaseDetector()
    window.show()
    sys.exit(app.exec())