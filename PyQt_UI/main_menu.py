import sys
import os
from sympy import true
import torch
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox, QGroupBox,
    QListWidget, QSplitter, QSizePolicy, QProgressDialog
)
from PyQt6.QtGui import (
    QPixmap, QImage, QPainter, QPen, QColor, QFont, QBrush, QIcon)
from PyQt6.QtCore import (
    Qt, QRect, QPoint, QSize)

# =============================================================================
# 路径与参数设置
SAM_PATH = "segment_anything"
CHECKPOINTS_PATH = "finetune/runs/best_model.pth" # 默认不加载预训练权重，用户可通过“选择模型”按钮加载
MODEL_TYPE = "vit_b"
# =============================================================================

# 添加项目根目录到 sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UI_ROOT = os.path.abspath(os.path.dirname(__file__))
ICONS_ROOT = os.path.join(UI_ROOT, "assets", "icons")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

#导入SAM相关模块
sys.path.append(SAM_PATH)
from segment_anything import sam_model_registry, SamPredictor #type: ignore
from finetune.crack_hq_decoder import (
    get_use_hq_decoder,
    load_sam_state_dict_with_optional_hq,
    state_dict_has_hq_decoder,
)

def load_model(config):
    """根据配置加载 SAM 模型，并升级为 CrackHQ decoder 版本。"""
    model_config = config['model']

    model_type = model_config.get('model_type', 'vit_b')
    ckpt_path = model_config['checkpoint']
    use_hq_decoder = get_use_hq_decoder(config,true)

    payload = torch.load(ckpt_path, map_location='cuda' if torch.cuda.is_available() else 'cpu')
    if 'model_state_dict' in payload:
        state_dict = payload['model_state_dict']
    else:
        state_dict = payload
        
    has_hq = state_dict_has_hq_decoder(state_dict)

    sam_model = sam_model_registry[model_type](checkpoint=None)

    sam_model, load_info, dropped_hq_keys = load_sam_state_dict_with_optional_hq(
        sam_model,
        state_dict,
        use_hq_decoder=use_hq_decoder,
        strict=False,
    )
    ckpt_kind = 'HQ-decoder' if has_hq else 'SAM'
    print(f'Loaded {ckpt_kind} weights from: {ckpt_path}')
    if dropped_hq_keys:
        print(f'Ignored {dropped_hq_keys} HQ decoder keys because use_hq_decoder=False')

    if load_info.missing_keys or load_info.unexpected_keys:
        print(
            'Checkpoint load info - '
            f'missing: {len(load_info.missing_keys)}, '
            f'unexpected: {len(load_info.unexpected_keys)}'
        )

    print(f"Using {'CrackHQMaskDecoder' if use_hq_decoder else 'SAM MaskDecoder'} (use_hq_decoder={use_hq_decoder})")

    return sam_model


# 集成本地训练好的SAM模型
class DiseaseDetectionModel:
    def __init__(self, sam_checkpoint, model_type, use_hq_decoder=True):
        
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        original_sam = sam_model_registry[model_type](checkpoint=None) # 先不加载权重，获取原始模型结构

        if sam_checkpoint:
            ckpt_path = sam_checkpoint if os.path.isabs(sam_checkpoint) else os.path.join(PROJECT_ROOT, sam_checkpoint)
            payload = torch.load(ckpt_path, map_location=self.device)
            state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
            has_hq = state_dict_has_hq_decoder(state_dict)
            sam_model, load_info, dropped_hq_keys = load_sam_state_dict_with_optional_hq(
                original_sam,
                state_dict,
                use_hq_decoder=use_hq_decoder,
                strict=False,
            )
            ckpt_kind = 'HQ-decoder' if has_hq else 'SAM'
            print(f'Loaded {ckpt_kind} weights from: {ckpt_path}')
            if dropped_hq_keys:
                print(f'Ignored {dropped_hq_keys} HQ decoder keys because use_hq_decoder=False')

            if load_info.missing_keys or load_info.unexpected_keys:
                print(
                    'Checkpoint load info - '
                    f'missing: {len(load_info.missing_keys)}, '
                    f'unexpected: {len(load_info.unexpected_keys)}'
                )

            print(f"Using {'CrackHQMaskDecoder' if use_hq_decoder else 'SAM MaskDecoder'} (use_hq_decoder={use_hq_decoder})")

            self.sam = sam_model

            self.sam.to(self.device)
            self.predictor = SamPredictor(self.sam)
        else:
            print("No checkpoint path provided, using uninitialized SAM model.")



    # 图像检测操作
    def detect(self, image_path, box=None, points=None):
        """执行分割。

        Args:
            image_path: 图片路径
            box: [x1,y1,x2,y2] 或 None
            points: (coords, labels) 或 None。
                coords: np.ndarray shape (N,2) (x,y) 像素坐标
                labels: np.ndarray shape (N,)  1前景/0背景
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("无法读取图片")
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(image_rgb)

        input_box = None
        if box is not None:
            input_box = np.array(box, dtype=np.float32)

        point_coords, point_labels = None, None
        if points is not None:
            point_coords, point_labels = points
            if point_coords is not None and len(point_coords) > 0:
                point_coords = np.asarray(point_coords, dtype=np.float32)
                point_labels = np.asarray(point_labels, dtype=np.int32)
            else:
                point_coords, point_labels = None, None

        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=input_box,
            multimask_output=False,
        )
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

        # ===== 点提示相关 =====
        self.point_prompts = []  # 已确认的点提示: [(x,y), ...]
        self.temp_point_prompts = []  # 本次绘制会话的临时点
        self.point_mode = False  # 是否处于点绘制模式

        # ===== 缩放相关 =====
        self.zoom_factor = 1.0
        self.min_zoom = 0.2
        self.max_zoom = 5.0
        # 缩放平移偏移（用于围绕鼠标缩放）
        self.pan_offset = QPoint(0, 0)
        # 拖拽平移
        self.dragging_view = False
        self.drag_last_pos = QPoint()

    def load_image(self, image_path):

        self.image_path = image_path
        self.original_pixmap = QPixmap(image_path)
        self.seg_mask = None
        self.prompt_box = None
        self.point_prompts = []
        self.temp_point_prompts = []
        self.point_mode = False
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.update()

    def set_mask(self, mask):
        self.seg_mask = mask
        self.update()

    def clear_mask_and_box(self):
        self.seg_mask = None
        self.prompt_box = None
        self.enable_draw_once = False
        # 注意：不清除已确认点提示，满足“框提示不会覆盖点提示”需求
        self.update()

    def clear_all_prompts(self):
        """清空框与点（可用于导入新图或用户手动取消全部）。"""
        self.prompt_box = None
        self.enable_draw_once = False
        self.point_prompts = []
        self.temp_point_prompts = []
        self.point_mode = False
        self.pan_offset = QPoint(0, 0)
        self.update()

    def start_point_prompt_session(self):
        """进入点提示绘制会话。"""
        self.point_mode = True
        self.temp_point_prompts = []
        self.update()

    def cancel_point_prompt_session(self):
        """取消本次点提示会话，不影响已确认点。"""
        self.point_mode = False
        self.temp_point_prompts = []
        self.update()

    def confirm_point_prompt_session(self):
        """确认本次点提示会话，将临时点合并到已确认点。"""
        if len(self.temp_point_prompts) > 0:
            self.point_prompts.extend(self.temp_point_prompts)
        self.point_mode = False
        self.temp_point_prompts = []
        self.update()

    def undo_temp_point(self):
        """撤回本次会话最后一个点。"""
        if len(self.temp_point_prompts) > 0:
            self.temp_point_prompts.pop()
            self.update()

    def _get_scaled_pixmap_and_offsets(self):
        """根据当前zoom_factor计算pixmap显示尺寸与偏移。"""
        label_w, label_h = self.width(), self.height()
        base = self.original_pixmap.scaled(
            label_w,
            label_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        w = max(1, int(base.width() * self.zoom_factor))
        h = max(1, int(base.height() * self.zoom_factor))
        pixmap = self.original_pixmap.scaled(
            w,
            h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        # 允许平移偏移
        offset_x = (label_w - pixmap.width()) // 2 + self.pan_offset.x()
        offset_y = (label_h - pixmap.height()) // 2 + self.pan_offset.y()
        return pixmap, offset_x, offset_y

    def _pos_to_image_xy(self, pos: QPoint):
        """将QLabel坐标转换为原图像素坐标，若不在图像区域内则返回None。"""
        if self.original_pixmap.isNull():
            return None
        pixmap, offset_x, offset_y = self._get_scaled_pixmap_and_offsets()
        x = pos.x() - offset_x
        y = pos.y() - offset_y
        if x < 0 or y < 0 or x >= pixmap.width() or y >= pixmap.height():
            return None
        scale_x = self.original_pixmap.width() / pixmap.width()
        scale_y = self.original_pixmap.height() / pixmap.height()
        img_x = int(x * scale_x)
        img_y = int(y * scale_y)
        img_x = max(0, min(self.original_pixmap.width() - 1, img_x))
        img_y = max(0, min(self.original_pixmap.height() - 1, img_y))
        return (img_x, img_y)

    def paintEvent(self, a0):
        super().paintEvent(a0)
        if self.original_pixmap.isNull():
            return

        painter = QPainter(self)
        pixmap, offset_x, offset_y = self._get_scaled_pixmap_and_offsets()
        painter.drawPixmap(offset_x, offset_y, pixmap)

        # 叠加掩码
        if self.seg_mask is not None:
            mask = cv2.resize(self.seg_mask, (pixmap.width(), pixmap.height()), interpolation=cv2.INTER_NEAREST)
            mask_img = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
            mask_img[mask == 1] = [255, 0, 0, 100]
            qimg = QImage(mask_img.data, mask_img.shape[1], mask_img.shape[0], QImage.Format.Format_RGBA8888)
            painter.drawImage(offset_x, offset_y, qimg)

        # 绘制提示框
        if self.prompt_box is not None:
            x1, y1, x2, y2 = self.prompt_box
            scale_x = pixmap.width() / self.original_pixmap.width()
            scale_y = pixmap.height() / self.original_pixmap.height()
            rect = QRect(
                int(x1 * scale_x) + offset_x,
                int(y1 * scale_y) + offset_y,
                int((x2 - x1) * scale_x),
                int((y2 - y1) * scale_y),
            )
            pen = QPen(QColor(0, 255, 0), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(rect)

        # 绘制已确认点提示 (绿色实心)
        if len(self.point_prompts) > 0:
            pen = QPen(QColor(0, 200, 0), 2)
            brush = QBrush(QColor(0, 200, 0))
            painter.setPen(pen)
            painter.setBrush(brush)
            scale_x = pixmap.width() / self.original_pixmap.width()
            scale_y = pixmap.height() / self.original_pixmap.height()
            for (x, y) in self.point_prompts:
                px = int(x * scale_x) + offset_x
                py = int(y * scale_y) + offset_y
                painter.drawEllipse(QPoint(px, py), 5, 5)

        # 绘制临时点提示 (黄色空心)
        if len(self.temp_point_prompts) > 0:
            pen = QPen(QColor(255, 215, 0), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            scale_x = pixmap.width() / self.original_pixmap.width()
            scale_y = pixmap.height() / self.original_pixmap.height()
            for (x, y) in self.temp_point_prompts:
                px = int(x * scale_x) + offset_x
                py = int(y * scale_y) + offset_y
                painter.drawEllipse(QPoint(px, py), 6, 6)

        # 绘制正在绘制的矩形（框提示会话）
        if self.drawing and not self.start_point.isNull() and not self.end_point.isNull():
            pen = QPen(QColor(255, 255, 0), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRect(self.start_point, self.end_point))

    def wheelEvent(self, a0):
        """Ctrl+滚轮缩放（围绕鼠标所在位置缩放，仅当鼠标在图像范围内时生效）。"""
        if self.original_pixmap.isNull():
            return
        modifiers = QApplication.keyboardModifiers()
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            mouse_pos = a0.position().toPoint()
            before_xy = self._pos_to_image_xy(mouse_pos)
            if before_xy is None:
                return

            old_zoom = self.zoom_factor
            delta = a0.angleDelta().y()
            step = 1.1
            if delta > 0:
                new_zoom = min(self.max_zoom, old_zoom * step)
            else:
                new_zoom = max(self.min_zoom, old_zoom / step)
            if abs(new_zoom - old_zoom) < 1e-9:
                return
            self.zoom_factor = new_zoom

            # 调整pan_offset，使得缩放前后的同一图像点仍位于鼠标位置
            pixmap_new, offset_x_new, offset_y_new = self._get_scaled_pixmap_and_offsets()
            # 计算该图像点在新缩放下应该落在label中的位置
            scale_x_new = pixmap_new.width() / self.original_pixmap.width()
            scale_y_new = pixmap_new.height() / self.original_pixmap.height()
            target_px = int(before_xy[0] * scale_x_new) + offset_x_new
            target_py = int(before_xy[1] * scale_y_new) + offset_y_new
            dx = mouse_pos.x() - target_px
            dy = mouse_pos.y() - target_py
            self.pan_offset = QPoint(self.pan_offset.x() + dx, self.pan_offset.y() + dy)

            self.update()
            a0.accept()
            return
        super().wheelEvent(a0)

    def mousePressEvent(self, ev):
        if self.original_pixmap.isNull():
            return

        # 点提示模式：点击添加前景点（实时显示）
        if self.point_mode and ev.button() == Qt.MouseButton.LeftButton:
            img_xy = self._pos_to_image_xy(ev.pos())
            if img_xy is not None:
                self.temp_point_prompts.append(img_xy)
                self.update()
            return

        # 框提示模式
        if self.enable_draw_once and ev.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            self.start_point = ev.pos()
            self.end_point = ev.pos()
            self.update()
            return

        # 非绘制状态：点击图像区域空白处清除提示（框+点）
        if (not self.enable_draw_once) and (not self.point_mode) and ev.button() == Qt.MouseButton.LeftButton:
            img_xy = self._pos_to_image_xy(ev.pos())
            if img_xy is None:
                return
            # 如果当前存在任意提示，则点击清除
            if (self.prompt_box is not None) or (len(self.point_prompts) > 0) or (len(self.temp_point_prompts) > 0):
                self.prompt_box = None
                self.point_prompts = []
                self.temp_point_prompts = []
                self.update()
                return
            # 否则进入拖动
            self.dragging_view = True
            self.drag_last_pos = ev.pos()
            return

    def mouseMoveEvent(self, ev):
        if self.drawing:
            self.end_point = ev.pos()
            self.update()
            return

        if self.dragging_view:
            dx = ev.pos().x() - self.drag_last_pos.x()
            dy = ev.pos().y() - self.drag_last_pos.y()
            self.drag_last_pos = ev.pos()
            self.pan_offset = QPoint(self.pan_offset.x() + dx, self.pan_offset.y() + dy)
            self.update()
            return

    def mouseReleaseEvent(self, ev):
        if self.dragging_view:
            self.dragging_view = False
            return

        if self.drawing:
            self.drawing = False
            self.end_point = ev.pos()

            pixmap, offset_x, offset_y = self._get_scaled_pixmap_and_offsets()
            scale_x = self.original_pixmap.width() / pixmap.width()
            scale_y = self.original_pixmap.height() / pixmap.height()

            x1 = int((min(self.start_point.x(), self.end_point.x()) - offset_x) * scale_x)
            y1 = int((min(self.start_point.y(), self.end_point.y()) - offset_y) * scale_y)
            x2 = int((max(self.start_point.x(), self.end_point.x()) - offset_x) * scale_x)
            y2 = int((max(self.start_point.y(), self.end_point.y()) - offset_y) * scale_y)

            x1 = max(0, min(self.original_pixmap.width() - 1, x1))
            x2 = max(0, min(self.original_pixmap.width() - 1, x2))
            y1 = max(0, min(self.original_pixmap.height() - 1, y1))
            y2 = max(0, min(self.original_pixmap.height() - 1, y2))

            if x2 > x1 and y2 > y1:
                self.prompt_box = [x1, y1, x2, y2]
            else:
                self.prompt_box = None
            self.enable_draw_once = False
            self.update()

    def enable_draw_box_once(self):
        self.enable_draw_once = True
        # 不清空已存在的点提示
        self.prompt_box = None
        self.update()

    def reset_view(self):
        """重置显示视图到初始状态（等同于刚导入图片时）。"""
        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.update()


# 主窗口
class RoadDiseaseDetector(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("道路病害分割识别系统")
        self.resize(1180, 720)
        self.setMinimumSize(980, 620)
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
        self.btn_draw_points = QPushButton("绘制点提示")
        # 点提示会话按钮（右下角出现）
        self.btn_points_ok = QPushButton("确定")
        self.btn_points_cancel = QPushButton("取消")
        self.btn_points_undo = QPushButton("撤回")
        for b in [self.btn_points_ok, self.btn_points_cancel, self.btn_points_undo]:
            b.setMinimumHeight(36)
        self.btn_points_ok.hide()
        self.btn_points_cancel.hide()
        self.btn_points_undo.hide()
        self.btn_draw_points.setEnabled(False)
        self.btn_run_with_box = QPushButton("有提示分割")
        self.btn_export = QPushButton("导出分割结果")
        self.btn_select_model = QPushButton("选择模型")
        self.btn_select_model.setMinimumHeight(40)
        self.btn_select_model.clicked.connect(self.select_model)
        # ===== 按钮美化 =====
        btns = [self.btn_import, self.btn_run_no_prompt, self.btn_draw_box, self.btn_draw_points, self.btn_run_with_box, self.btn_export, self.btn_select_model]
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
        btn_layout.addWidget(self.btn_draw_points)
        btn_layout.addWidget(self.btn_run_with_box)
        btn_layout.addWidget(self.btn_export)
        btn_layout.addStretch(1)
        btn_widget = QWidget()
        btn_widget.setLayout(btn_layout)
        btn_widget.setMaximumWidth(260)
        btn_widget.setMinimumWidth(220)
        btn_widget.setStyleSheet('''
            background-color: #f0edff;
            border-right: 1px solid #d8d1ff;
            border-top-right-radius: 12px;
            border-bottom-right-radius: 12px;
        ''')
        # 右侧图像区域：重置位置按钮（放在右上角）
        self.btn_reset_view = QPushButton("重置视图")
        self.btn_reset_view.setMinimumHeight(32)
        self.btn_reset_view.setStyleSheet("padding: 6px 12px; background-color: #f0edff; border: 1px solid #d8d1ff;")
        self._apply_icons()
        # 右侧图像显示区
        img_layout = QVBoxLayout()
        img_layout.addWidget(self.model_path_label)
        img_layout.addWidget(self.image_path_label)

        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        reset_row.addWidget(self.btn_reset_view)
        img_layout.addLayout(reset_row)

        img_layout.addWidget(self.image_label)

        # 右下角点提示会话按钮区域
        points_action_row = QHBoxLayout()
        points_action_row.addStretch(1)
        points_action_row.addWidget(self.btn_points_undo)
        points_action_row.addWidget(self.btn_points_cancel)
        points_action_row.addWidget(self.btn_points_ok)
        img_layout.addLayout(points_action_row)

        img_widget = QWidget()
        img_widget.setLayout(img_layout)
        img_widget.setStyleSheet('''
            background-color: #f7f6ff;
            border-radius: 10px;
        ''')
        # 主体水平布局
        main_layout = QHBoxLayout()
        main_layout.addWidget(btn_widget)
        main_layout.addWidget(img_widget, stretch=1)
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        self._apply_styles()
        # 信号绑定
        self.btn_import.clicked.connect(self.import_image)
        self.btn_run_no_prompt.clicked.connect(self.run_detection_no_prompt)
        self.btn_draw_box.clicked.connect(self.enable_draw_box)
        self.btn_draw_points.clicked.connect(self.enable_draw_points)
        self.btn_run_with_box.clicked.connect(self.run_detection_with_prompts)
        self.btn_export.clicked.connect(self.export_results)

        self.btn_points_ok.clicked.connect(self.confirm_points)
        self.btn_points_cancel.clicked.connect(self.cancel_points)
        self.btn_points_undo.clicked.connect(self.undo_point)
        self.btn_reset_view.clicked.connect(self.image_label.reset_view)

    def _icon_path(self, name: str) -> str:
        return os.path.join(ICONS_ROOT, name)

    def _apply_icons(self):
        app_icon = self._icon_path("app.svg")
        if os.path.exists(app_icon):
            self.setWindowIcon(QIcon(app_icon))

        icon_map = {
            self.btn_select_model: "model.svg",
            self.btn_import: "import.svg",
            self.btn_run_no_prompt: "run.svg",
            self.btn_draw_box: "box.svg",
            self.btn_draw_points: "points.svg",
            self.btn_run_with_box: "run.svg",
            self.btn_export: "export.svg",
            self.btn_reset_view: "reset.svg",
        }
        for btn, icon_name in icon_map.items():
            icon_path = self._icon_path(icon_name)
            if os.path.exists(icon_path):
                btn.setIcon(QIcon(icon_path))
                btn.setIconSize(QSize(18, 18))

    def _apply_styles(self):
        """
        QMainWindow:整体背景
        QPushiButton:按钮默认样式，hover/pressed/disabled状态，保持风格统一
        btn_widget.setStyleSheet:左侧按钮区背景和边框
        img_widget.setStyleSheet:右侧图像区背景和圆角
        model_path_label/image_path_label: 模型路径和图片路径显示的样式，区分于按钮且突出显示
        """
        self.setStyleSheet(
            '''
            QMainWindow {
                background: qlineargradient(
                    x1:0, y1:0, x2:1, y2:1,
                    stop:0 #f8f7ff,
                    stop:0.5 #f0ecff,
                    stop:1 #e9ecff
                );
            }
            QWidget {
                font-family: "Microsoft YaHei";
                font-size: 13px;
            }
            QLabel {
                color: #0f172a;
            }
            QPushButton {
                background-color: #e7e3ff;
                color: #000000;
                border: 1px solid #c8bfff;
                border-radius: 10px;
                padding: 8px 12px;
                text-align: left;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #ddd7ff;
            }
            QPushButton:pressed {
                background-color: #d2cbff;
            }
            QPushButton:disabled {
                background-color: #ececf2;
                border: 1px solid #d4d4dd;
                color: #8a8a8a;
            }
            QProgressDialog {
                background: #f8f7ff;
            }
            '''
        )
        self.model_path_label.setStyleSheet(
            "color: #111827; font-size: 13px; padding: 6px 10px; background:#f0edff; border:1px solid #d8d1ff; border-radius:8px;"
        )
        self.image_path_label.setStyleSheet(
            "color: #111827; font-size: 13px; padding: 6px 10px; background:#f0edff; border:1px solid #d8d1ff; border-radius:8px;"
        )

    def import_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            self.image_label.load_image(file_path)
            self.image_label.reset_view()
            # ...existing code...
            self.btn_run_no_prompt.setEnabled(True)
            self.btn_draw_box.setEnabled(True)
            self.btn_draw_points.setEnabled(True)
            self.btn_export.setEnabled(False)
            self.btn_run_with_box.setEnabled(False)
            self.image_label.clear_all_prompts()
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
        # 不清除已确认点提示；也不清空mask（保留原逻辑：进入绘制提示时清除当前mask）
        self.image_label.set_mask(None)
        self.btn_run_with_box.setEnabled(True)
        self.btn_export.setEnabled(False)
        self.image_label.enable_draw_box_once()

    def enable_draw_points(self):
        if not self.image_label.image_path:
            QMessageBox.warning(self, "提示", "请先导入图片！")
            return
        # 进入点会话，显示右下角按钮
        self.image_label.set_mask(None)
        self.image_label.start_point_prompt_session()
        self.btn_points_ok.show()
        self.btn_points_cancel.show()
        self.btn_points_undo.show()
        # 绘制点不强制要求"有提示分割"，但允许后续一键分割
        self.btn_run_with_box.setEnabled(True)
        self.btn_export.setEnabled(False)

    def confirm_points(self):
        self.image_label.confirm_point_prompt_session()
        self.btn_points_ok.hide()
        self.btn_points_cancel.hide()
        self.btn_points_undo.hide()

    def cancel_points(self):
        self.image_label.cancel_point_prompt_session()
        self.btn_points_ok.hide()
        self.btn_points_cancel.hide()
        self.btn_points_undo.hide()

    def undo_point(self):
        self.image_label.undo_temp_point()

    def run_detection_with_prompts(self):
        if not self.image_label.image_path:
            QMessageBox.warning(self, "提示", "请先导入图片！")
            return

        # 将“已确认点 + 临时点(若仍在会话中)”一起用于分割，避免用户忘点确定
        all_points = list(self.image_label.point_prompts)
        if len(self.image_label.temp_point_prompts) > 0:
            all_points.extend(self.image_label.temp_point_prompts)

        box = self.image_label.prompt_box

        if box is None and len(all_points) == 0:
            QMessageBox.warning(self, "提示", "请先绘制提示框或点提示（至少一种）！")
            return

        progress = QProgressDialog("正在分割，请稍候...", "取消", 0, 0, self)
        progress.setWindowTitle("分割中")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()
        try:
            points = None
            if len(all_points) > 0:
                coords = np.array(all_points, dtype=np.float32)
                labels = np.ones((coords.shape[0],), dtype=np.int32)  # 全部作为前景
                points = (coords, labels)

            mask = self.detection_model.detect(self.image_label.image_path, box=box, points=points)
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
