import sys
import os
import json
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox, QGroupBox,
    QListWidget, QSplitter, QSizePolicy, QInputDialog, QColorDialog
)
from PyQt6.QtGui import (
    QPixmap, QImage, QPainter, QPen, QColor, QFont, QBrush,
    QIcon, QPalette
)
from PyQt6.QtCore import (
    Qt, QRect, QPoint, QSize, pyqtSignal, QThread
)
import cv2
import numpy as np

# 模拟检测模型（你可以替换为真实的训练模型）
class DiseaseDetectionModel:
    def __init__(self):
        # 初始化你的模型
        self.model_loaded = True
        
    def detect(self, image_path):
        """模拟病害检测，返回检测框和类别"""
        # 实际使用时替换为你的模型推理代码
        img = cv2.imread(image_path)
        if img is None:
            print("读取图像文件失败")
            return []
        height, width = img.shape[:2]
        
        # 模拟检测结果，格式：[x1, y1, x2, y2, 类别, 置信度]
        detections = [
            [int(width*0.2), int(height*0.3), int(width*0.4), int(height*0.5), "裂缝", 0.92],
            [int(width*0.5), int(height*0.2), int(width*0.7), int(height*0.4), "坑槽", 0.88],
            [int(width*0.1), int(height*0.6), int(width*0.3), int(height*0.8), "剥落", 0.90]
        ]
        return detections

# 图像显示与标注控件
class ImageLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(600, 400)
        
        # 标注相关变量
        self.image_path = ""
        self.original_pixmap = QPixmap()
        self.detections = []  # 存储检测框 [x1,y1,x2,y2,label,score]
        self.current_rect = None  # 当前正在绘制的矩形
        self.start_point = QPoint()
        self.drawing = False
        
        # 颜色配置
        self.label_colors = {
            "裂缝": QColor(255, 0, 0),    # 红色
            "坑槽": QColor(0, 255, 0),    # 绿色
            "剥落": QColor(0, 0, 255),    # 蓝色
            "其他": QColor(255, 255, 0)   # 黄色
        }

    def load_image(self, image_path):
        """加载图像"""
        self.image_path = image_path
        self.original_pixmap = QPixmap(image_path)
        if not self.original_pixmap.isNull():
            # 缩放图像以适应显示区域
            scaled_pixmap = self.original_pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            self.setPixmap(scaled_pixmap)
        self.detections = []
        self.update()

    def paintEvent(self, a0):
        """重写绘制事件，绘制标注框"""
        super().paintEvent(a0) # 先绘制图像
        
        if self.pixmap() is None:
            return
            
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # 计算缩放比例
        if not self.original_pixmap.isNull():
            scale_x = self.pixmap().width() / self.original_pixmap.width()
            scale_y = self.pixmap().height() / self.original_pixmap.height()
            
            # 绘制检测框
            for det in self.detections:
                x1, y1, x2, y2, label, score = det
                # 缩放坐标
                sx1, sy1 = int(x1 * scale_x), int(y1 * scale_y)
                sx2, sy2 = int(x2 * scale_x), int(y2 * scale_y)
                
                # 设置画笔
                color = self.label_colors.get(label, QColor(255, 255, 255))
                pen = QPen(color, 2, Qt.PenStyle.SolidLine)
                painter.setPen(pen)
                
                # 绘制矩形框
                rect = QRect(sx1, sy1, sx2 - sx1, sy2 - sy1)
                painter.drawRect(rect)
                
                # 绘制标签文本
                font = QFont("Arial", 10, QFont.Weight.Bold)
                painter.setFont(font)
                painter.setBrush(QBrush(color))
                text = f"{label} ({score:.2f})"
                text_rect = QRect(sx1, sy1 - 20, painter.fontMetrics().horizontalAdvance(text) + 10, 20)
                painter.drawRect(text_rect)
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)
            
            # 绘制当前正在绘制的矩形
            if self.current_rect is not None and self.drawing:
                pen = QPen(QColor(255, 165, 0), 2, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(self.current_rect)

    def mousePressEvent(self, ev):
        """鼠标按下事件，开始绘制矩形"""
        if ev.button() == Qt.MouseButton.LeftButton and self.pixmap() is not None:
            self.drawing = True
            self.start_point = ev.pos()
            self.current_rect = QRect(self.start_point, self.start_point)

    def mouseMoveEvent(self, ev):
        """鼠标移动事件，更新矩形"""
        if self.drawing and self.pixmap() is not None:
            self.current_rect = QRect(self.start_point, ev.pos()).normalized()
            self.update()

    def mouseReleaseEvent(self, ev):
        """鼠标释放事件，完成矩形绘制"""
        if ev.button() == Qt.MouseButton.LeftButton and self.drawing:
            self.drawing = False

            if self.current_rect is not None:
                # 转换为原始图像坐标
                scale_x = self.original_pixmap.width() / self.pixmap().width()
                scale_y = self.original_pixmap.height() / self.pixmap().height()

                x1 = int(self.current_rect.x() / scale_x)
                y1 = int(self.current_rect.y() / scale_y)
                x2 = int((self.current_rect.x() + self.current_rect.width()) / scale_x)
                y2 = int((self.current_rect.y() + self.current_rect.height()) / scale_y)

                # 弹出对话框选择病害类型
                items = ["裂缝", "坑槽", "剥落", "其他"]
                label, ok = QInputDialog.getItem(
                    self, "选择病害类型", "请选择病害类型：", items, 0, False
                )

                if ok and label:
                    # 添加到检测列表
                    self.detections.append([x1, y1, x2, y2, label, 1.0])
                    self.current_rect = None
                    self.update()

    def clear_annotations(self):
        """清除所有标注"""
        self.detections = []
        self.update()

    def run_detection(self, model):
        """运行病害检测模型"""
        if not self.image_path:
            QMessageBox.warning(self, "警告", "请先导入图像文件！")
            return
            
        # 调用模型检测
        self.detections = model.detect(self.image_path)
        self.update()

# 主窗口
class RoadDiseaseDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("道路病害检测系统")
        self.setMinimumSize(1200, 800)
        
        # 初始化模型
        self.detection_model = DiseaseDetectionModel()
        
        # 设置样式表
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f2f5;
            }
            QPushButton {
                background-color: #409eff;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #66b1ff;
            }
            QPushButton:pressed {
                background-color: #337ecc;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 14px;
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 8px 0 8px;
            }
            QLabel#imageLabel {
                border: 1px solid #dcdfe6;
                border-radius: 6px;
                background-color: white;
            }
            QListWidget {
                border: 1px solid #dcdfe6;
                border-radius: 4px;
                padding: 5px;
            }
        """)
        
        # 创建中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 创建主布局
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # ========== 左侧控制面板 ==========
        left_widget = QWidget()
        left_widget.setMaximumWidth(300)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(15)
        
        # 1. 文件操作组
        file_group = QGroupBox("文件操作")
        file_layout = QVBoxLayout(file_group)
        file_layout.setSpacing(10)
        
        self.btn_import = QPushButton("导入图像")
        self.btn_import.clicked.connect(self.import_image)
        file_layout.addWidget(self.btn_import)
        
        self.btn_export = QPushButton("导出结果")
        self.btn_export.clicked.connect(self.export_results)
        self.btn_export.setEnabled(False)
        file_layout.addWidget(self.btn_export)
        
        left_layout.addWidget(file_group)
        
        # 2. 检测操作组
        detect_group = QGroupBox("检测操作")
        detect_layout = QVBoxLayout(detect_group)
        detect_layout.setSpacing(10)
        
        self.btn_detect = QPushButton("模型检测")
        self.btn_detect.clicked.connect(self.run_detection)
        self.btn_detect.setEnabled(False)
        detect_layout.addWidget(self.btn_detect)

        self.btn_draw_box = QPushButton("绘制标注框")
        self.btn_draw_box.clicked.connect(self.draw_bounding_box)
        
        self.btn_clear = QPushButton("清除标注")
        self.btn_clear.clicked.connect(self.clear_annotations)
        detect_layout.addWidget(self.btn_clear)
        
        left_layout.addWidget(detect_group)
        
        # 3. 标注列表
        label_group = QGroupBox("标注列表")
        label_layout = QVBoxLayout(label_group)
        
        self.annotation_list = QListWidget()
        label_layout.addWidget(self.annotation_list)
        
        left_layout.addWidget(label_group)
        
        # 填充剩余空间
        left_layout.addStretch()
        
        # ========== 右侧图像显示区 ==========
        self.image_label = ImageLabel()
        self.image_label.setObjectName("imageLabel")
        
        # ========== 添加到主布局 ==========
        main_layout.addWidget(left_widget)
        main_layout.addWidget(self.image_label, stretch=1)

    def import_image(self):
        """导入图像文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图像文件", "", 
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        
        if file_path:
            self.image_label.load_image(file_path)
            self.btn_detect.setEnabled(True)
            self.btn_export.setEnabled(True)
            self.annotation_list.clear()
            QMessageBox.information(self, "成功", "图像导入成功！")

    def run_detection(self):
        """运行病害检测"""
        self.image_label.run_detection(self.detection_model)
        # 更新标注列表
        self.update_annotation_list()
        QMessageBox.information(self, "完成", "病害检测完成！")

    def draw_bounding_box(self):
        """绘制标注框"""
        

    def clear_annotations(self):
        """清除标注"""
        self.image_label.clear_annotations()
        self.annotation_list.clear()

    def update_annotation_list(self):
        """更新标注列表"""
        self.annotation_list.clear()
        for i, det in enumerate(self.image_label.detections):
            x1, y1, x2, y2, label, score = det
            item_text = f"{i+1}. {label} - 位置: ({x1},{y1})-({x2},{y2}) 置信度: {score:.2f}"
            self.annotation_list.addItem(item_text)

    def export_results(self):
        """导出检测结果"""
        if not self.image_label.image_path:
            QMessageBox.warning(self, "警告", "没有可导出的图像！")
            return
            
        # 选择保存目录
        save_dir = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if not save_dir:
            return
            
        # 获取文件名
        file_name = os.path.splitext(os.path.basename(self.image_label.image_path))[0]
        
        # 1. 保存标注信息为JSON
        results = {
            "image_path": self.image_label.image_path,
            "detections": self.image_label.detections,
            "total_detections": len(self.image_label.detections)
        }
        
        json_path = os.path.join(save_dir, f"{file_name}_detections.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        
        # 2. 保存标注后的图像
        img = cv2.imread(self.image_label.image_path)
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图像文件，导出失败！")
            return
        color_map = {
            "裂缝": (0, 0, 255),
            "坑槽": (0, 255, 0),
            "剥落": (255, 0, 0),
            "其他": (0, 255, 255)
        }
        
        for det in self.image_label.detections:
            x1, y1, x2, y2, label, score = det
            color = color_map.get(label, (255, 255, 255))
            # 绘制矩形框
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            # 添加标签文本
            cv2.putText(img, f"{label} ({score:.2f})", (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        img_path = os.path.join(save_dir, f"{file_name}_annotated.jpg")
        cv2.imwrite(img_path, img)
        
        QMessageBox.information(self, "成功", 
                               f"结果导出成功！\n1. 标注信息: {json_path}\n2. 标注图像: {img_path}")

# 主函数
if __name__ == "__main__":
    # 解决高清屏显示问题
    # QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling)
    # QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps)
    
    app = QApplication(sys.argv)
    window = RoadDiseaseDetector()
    window.show()
    sys.exit(app.exec())