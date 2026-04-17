import cv2
import numpy as np
import torch
from typing import Dict, List, Tuple, Union


class PromptPredictor:
    """
    从现有掩码生成点提示和单个框提示。

    本仓库中的训练对齐：
    - 训练器最终向 SAM 提供多个点和一个 XYXY 框。
    - 数据集期望 annotation["bbox"] 保持 COCO 格式 [x, y, w, h]。
    - 数据集可选地读取 annotation["bbox_prompt"] 作为提示框，也使用 COCO 格式。

    因此，该预测器将训练提示保持为与完整目标掩码对齐的单个框，同时仅保留候选 XYXY 框以供检查。
    """

    def __init__(self, sam_model, SamPredictor):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = sam_model.to(self.device)
        self.sam_predictor = SamPredictor

    def preprocess_mask(self, mask_path: str) -> np.ndarray:
        """加载掩码图像并转换为二值格式"""
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to load mask image from {mask_path}")
        _, binary_mask = cv2.threshold(mask.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
        return binary_mask

    def split_mask_to_instances(
        self,
        mask: np.ndarray,
        min_area_threshold: int = 100,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        将二值掩码分割成多个实例掩码，并提取对应的轮廓。
        Using connected components is more stable than relying only on external
        contours, and it preserves the original component pixels instead of
        filling everything from an outer contour.
        """
        binary_mask = (mask > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

        instance_masks: List[np.ndarray] = []
        valid_contours: List[np.ndarray] = []

        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            if area < min_area_threshold:
                continue

            instance_mask = np.where(labels == label_idx, 255, 0).astype(np.uint8)
            contours, _ = cv2.findContours(instance_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            instance_masks.append(instance_mask)
            valid_contours.append(max(contours, key=cv2.contourArea))

        return instance_masks, valid_contours

    def sample_candidate_points(
        self,
        instance_masks: List[np.ndarray],
        full_mask: np.ndarray,
        image_shape: Tuple[int, int],
        fg_sample_num: int = 100,
        bg_sample_num: int = 100,
        bg_margin: int = 50, #简单背景点与前景的最小距离，单位像素 
        hard_bg_margin: int = 20, # 困难背景点与前景的最大距离，单位像素 
        hard_bg_ratio: float = 0.5, # 困难负样本占背景样本的比例
    ) -> Tuple[np.ndarray, np.ndarray]:
        # 先基于 mask 采样候选点，后续再结合 image embeddings 做质量筛选。
        all_fg_coords = []
        for inst_mask in instance_masks:
            fg_coords = np.argwhere(inst_mask == 255)
            if len(fg_coords) > 0:
                all_fg_coords.append(fg_coords[:, [1, 0]])

        all_fg_coords = np.vstack(all_fg_coords) if all_fg_coords else np.empty((0, 2), dtype=np.float32)

        fg_sample = np.empty((0, 2), dtype=np.float32)
        if len(all_fg_coords) > 0:
            sample_idx = np.random.choice(len(all_fg_coords), min(fg_sample_num, len(all_fg_coords)), replace=False)
            fg_sample = all_fg_coords[sample_idx].astype(np.float32)
        fg_labels = np.ones(len(fg_sample), dtype=np.int64)

        # 背景候选点混合困难负样本和普通背景样本。
        # 困难负样本靠近前景边界，更适合模拟真实交互里的纠错点。
        dist_transform = cv2.distanceTransform(255 - full_mask, cv2.DIST_L2, 5)

        hard_bg_coords = np.argwhere(
            (full_mask == 0) &
            (dist_transform > 0) &
            (dist_transform <= hard_bg_margin)
        )
        easy_bg_coords = np.argwhere((full_mask == 0) & (dist_transform >= bg_margin))

        bg_sample_parts = []
        target_hard = int(round(bg_sample_num * hard_bg_ratio))
        target_easy = max(0, bg_sample_num - target_hard)

        if len(hard_bg_coords) > 0 and target_hard > 0:
            hard_bg_coords = hard_bg_coords[:, [1, 0]]
            sample_idx = np.random.choice(len(hard_bg_coords), min(target_hard, len(hard_bg_coords)), replace=False)
            bg_sample_parts.append(hard_bg_coords[sample_idx].astype(np.float32))

        if len(easy_bg_coords) > 0 and target_easy > 0:
            easy_bg_coords = easy_bg_coords[:, [1, 0]]
            sample_idx = np.random.choice(len(easy_bg_coords), min(target_easy, len(easy_bg_coords)), replace=False)
            bg_sample_parts.append(easy_bg_coords[sample_idx].astype(np.float32))

        current_bg = sum(len(part) for part in bg_sample_parts)
        if current_bg < bg_sample_num:
            residual_bg_coords = np.argwhere(full_mask == 0)
            if len(residual_bg_coords) > 0:
                residual_bg_coords = residual_bg_coords[:, [1, 0]]
                sample_idx = np.random.choice(
                    len(residual_bg_coords),
                    min(bg_sample_num - current_bg, len(residual_bg_coords)),
                    replace=False,
                )
                bg_sample_parts.append(residual_bg_coords[sample_idx].astype(np.float32))

        bg_sample = (
            np.vstack(bg_sample_parts).astype(np.float32)
            if bg_sample_parts
            else np.empty((0, 2), dtype=np.float32)
        )
        bg_labels = np.zeros(len(bg_sample), dtype=np.int64)

        if len(fg_sample) + len(bg_sample) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)

        all_candidate_points = np.vstack([fg_sample, bg_sample]).astype(np.float32)
        all_candidate_labels = np.hstack([fg_labels, bg_labels]).astype(np.int64)
        return all_candidate_points, all_candidate_labels

    def get_point_embeddings(self, sam_predictor, points: np.ndarray) -> np.ndarray:
        # 将原图坐标映射到 SAM 的 feature grid，并提取对应位置的 image embedding。
        image_embedding = sam_predictor.features
        embed_h, embed_w = image_embedding.shape[-2:]
        input_h, input_w = sam_predictor.input_size

        scale_w = embed_w / float(input_w)
        scale_h = embed_h / float(input_h)

        points_embed = points.copy()
        points_embed[:, 0] = points_embed[:, 0] * scale_w
        points_embed[:, 1] = points_embed[:, 1] * scale_h
        points_embed = np.round(points_embed).astype(int)
        points_embed[:, 0] = np.clip(points_embed[:, 0], 0, embed_w - 1)
        points_embed[:, 1] = np.clip(points_embed[:, 1], 0, embed_h - 1)

        feats = []
        for x, y in points_embed:
            feat = image_embedding[0, :, y, x].detach().cpu().numpy().astype(np.float32)
            feats.append(feat)
        return np.stack(feats, axis=0) if feats else np.empty((0, image_embedding.shape[1]), dtype=np.float32)

    @staticmethod
    def _l2_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """使用L2范数对特征进行归一化，添加小的epsilon以避免除零错误"""
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.clip(norm, eps, None)

    def score_candidate_points(
        self,
        sam_predictor,
        candidate_points: np.ndarray,
        candidate_labels: np.ndarray,
        full_mask: np.ndarray,
    ) -> np.ndarray:
        """基于点的特征、与前景/背景原型的相似度、以及距离边界的深度，对候选点进行评分"""
        if len(candidate_points) == 0:
            return np.empty((0,), dtype=np.float32)

        point_embeddings = self.get_point_embeddings(sam_predictor, candidate_points)
        point_embeddings_norm = self._l2_normalize(point_embeddings)
        saliency = np.linalg.norm(point_embeddings, axis=1).astype(np.float32)

        fg_mask = candidate_labels == 1
        bg_mask = candidate_labels == 0

        # 用 mask 已知的前景/背景候选点在 embedding 空间里构造原型：
        # fg_proto = mean(E_fg_candidates), bg_proto = mean(E_bg_candidates)
        if fg_mask.sum() > 0:
            fg_proto = self._l2_normalize(point_embeddings[fg_mask].mean(axis=0, keepdims=True))[0]
        else:
            fg_proto = np.zeros((point_embeddings.shape[1],), dtype=np.float32)

        if bg_mask.sum() > 0:
            bg_proto = self._l2_normalize(point_embeddings[bg_mask].mean(axis=0, keepdims=True))[0]
        else:
            bg_proto = np.zeros((point_embeddings.shape[1],), dtype=np.float32)

        # 用与前景/背景原型的相似度衡量点的“判别性”，不再只看显著性范数。
        sim_to_fg = point_embeddings_norm @ fg_proto
        sim_to_bg = point_embeddings_norm @ bg_proto

        fg_dist = cv2.distanceTransform(full_mask.astype(np.uint8), cv2.DIST_L2, 5)
        bg_dist = cv2.distanceTransform((255 - full_mask).astype(np.uint8), cv2.DIST_L2, 5)

        point_xy = np.round(candidate_points).astype(int)
        point_xy[:, 0] = np.clip(point_xy[:, 0], 0, full_mask.shape[1] - 1)
        point_xy[:, 1] = np.clip(point_xy[:, 1], 0, full_mask.shape[0] - 1)

        fg_depth = np.asarray([fg_dist[y, x] for x, y in point_xy], dtype=np.float32)
        bg_depth = np.asarray([bg_dist[y, x] for x, y in point_xy], dtype=np.float32)

        fg_depth = fg_depth / max(1.0, float(fg_depth.max()))
        bg_depth = bg_depth / max(1.0, float(bg_depth.max()))
        saliency = saliency / max(1e-6, float(saliency.max()))

        scores = np.zeros((len(candidate_points),), dtype=np.float32)
        if fg_mask.sum() > 0:
            # 前景点分数近似：
            # score_fg = sim(e, fg_proto) - sim(e, bg_proto) + interior_bonus
            scores[fg_mask] = (
                sim_to_fg[fg_mask]
                - sim_to_bg[fg_mask]
                + 0.2 * fg_depth[fg_mask]
                + 0.1 * saliency[fg_mask]
            )

        if bg_mask.sum() > 0:
            boundary_hardness = 1.0 - bg_depth[bg_mask]
            # 背景点故意保留“像前景”的困难样本，增强纠错能力。
            # 这里近似：
            # score_bg = sim(e, fg_proto) + boundary_bonus + confusion_bonus
            scores[bg_mask] = (
                sim_to_bg[bg_mask]
                + 0.3 * sim_to_fg[bg_mask]
                + 0.2 * boundary_hardness
                + 0.1 * saliency[bg_mask]
            )
        return scores

    def score_easy_background_points(
        self,
        sam_predictor,
        bg_points: np.ndarray,
        full_mask: np.ndarray,
    ) -> np.ndarray:
        """简单背景点评分：仅使用背景原型相似度与离前景边界距离。"""
        if len(bg_points) == 0:
            return np.empty((0,), dtype=np.float32)

        point_embeddings = self.get_point_embeddings(sam_predictor, bg_points)
        if len(point_embeddings) == 0:
            return np.empty((0,), dtype=np.float32)

        point_embeddings_norm = self._l2_normalize(point_embeddings)
        bg_proto = self._l2_normalize(point_embeddings.mean(axis=0, keepdims=True))[0]
        sim_to_bg = point_embeddings_norm @ bg_proto

        bg_dist = cv2.distanceTransform((255 - full_mask).astype(np.uint8), cv2.DIST_L2, 5)
        point_xy = np.round(bg_points).astype(int)
        point_xy[:, 0] = np.clip(point_xy[:, 0], 0, full_mask.shape[1] - 1)
        point_xy[:, 1] = np.clip(point_xy[:, 1], 0, full_mask.shape[0] - 1)

        bg_depth = np.asarray([bg_dist[y, x] for x, y in point_xy], dtype=np.float32)
        bg_depth = bg_depth / max(1.0, float(bg_depth.max()))

        # 简单背景点更关注“像背景”且“离前景边界更远”。
        scores = 0.7 * sim_to_bg + 0.3 * bg_depth
        return scores.astype(np.float32)

    @staticmethod
    def select_diverse_points(
        points: np.ndarray,
        scores: np.ndarray,
        top_k: int,
        min_distance: float,
    ) -> np.ndarray:
        # 按分数贪心选点，并强制最小间距，避免高分点过度集中在局部。
        if len(points) == 0 or top_k <= 0:
            return np.empty((0,), dtype=np.int64)

        order = np.argsort(scores)[::-1]
        selected_indices: List[int] = []

        for idx in order:
            if len(selected_indices) >= top_k:
                break

            if not selected_indices:
                selected_indices.append(int(idx))
                continue

            distances = np.linalg.norm(points[selected_indices] - points[idx], axis=1)
            if np.all(distances >= min_distance):
                selected_indices.append(int(idx))

        if len(selected_indices) < min(top_k, len(points)):
            for idx in order:
                if len(selected_indices) >= min(top_k, len(points)):
                    break
                if int(idx) not in selected_indices:
                    selected_indices.append(int(idx))

        return np.asarray(selected_indices, dtype=np.int64)

    def filter_high_quality_points(
        self,
        sam_predictor,
        candidate_points: np.ndarray,
        candidate_labels: np.ndarray,
        full_mask: np.ndarray,
        instance_masks: List[np.ndarray],
        top_k_fg: int = 5,
        top_k_bg: int = 2,
        fg_min_distance: float = 35.0,
        bg_min_distance: float = 25.0,
        easy_bg_ratio: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(candidate_points) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)

        #  基于特征相似度、空间位置等综合评分，对候选点进行质量筛选，保留前景和背景的高质量点。
        point_scores = self.score_candidate_points(
            sam_predictor=sam_predictor,
            candidate_points=candidate_points,
            candidate_labels=candidate_labels,
            full_mask=full_mask,
        )

        fg_mask = candidate_labels == 1
        bg_mask = candidate_labels == 0

        # ========= 前景点：实例感知筛选 =========
        high_quality_fg = np.empty((0, 2), dtype=np.float32)
        if fg_mask.sum() > 0:
            fg_scores = point_scores[fg_mask]
            fg_points = candidate_points[fg_mask]

            # 保证top_k_fg至少覆盖每个有效实例
            target_fg_num = max(top_k_fg, len(instance_masks))

            selected_fg_idx = self.select_instance_aware_fg_points(
                fg_points=fg_points,
                fg_scores=fg_scores,
                instance_masks=instance_masks,
                total_fg_points=target_fg_num,
                fg_min_distance=fg_min_distance,
            )
            high_quality_fg = fg_points[selected_fg_idx]

        # ========= 背景点：困难背景 + 简单背景 =========
        high_quality_bg = np.empty((0, 2), dtype=np.float32)
        if bg_mask.sum() > 0:
            bg_scores = point_scores[bg_mask]
            bg_points = candidate_points[bg_mask]

            target_bg_num = min(top_k_bg, len(bg_scores))
            easy_bg_ratio = float(np.clip(easy_bg_ratio, 0.0, 1.0))
            easy_bg_num = int(round(target_bg_num * easy_bg_ratio))
            hard_bg_num = target_bg_num - easy_bg_num

            selected_bg_indices: List[int] = []

            if hard_bg_num > 0:
                hard_bg_idx = self.select_diverse_points(
                    points=bg_points,
                    scores=bg_scores,
                    top_k=min(hard_bg_num, len(bg_scores)),
                    min_distance=bg_min_distance,
                )
                selected_bg_indices.extend(hard_bg_idx.tolist())

            remaining_easy_num = target_bg_num - len(selected_bg_indices)
            if remaining_easy_num > 0:
                remaining_mask = np.ones(len(bg_points), dtype=bool)
                if selected_bg_indices:
                    remaining_mask[np.asarray(selected_bg_indices, dtype=np.int64)] = False

                remaining_bg_points = bg_points[remaining_mask]
                if len(remaining_bg_points) > 0:
                    easy_scores = self.score_easy_background_points(
                        sam_predictor=sam_predictor,
                        bg_points=remaining_bg_points,
                        full_mask=full_mask,
                    )
                    easy_local_idx = self.select_diverse_points(
                        points=remaining_bg_points,
                        scores=easy_scores,
                        top_k=min(remaining_easy_num, len(remaining_bg_points)),
                        min_distance=bg_min_distance,
                    )
                    remaining_global_idx = np.where(remaining_mask)[0]
                    selected_bg_indices.extend(remaining_global_idx[easy_local_idx].tolist())

            if selected_bg_indices:
                selected_bg_indices = sorted(set(int(i) for i in selected_bg_indices))
                high_quality_bg = bg_points[np.asarray(selected_bg_indices, dtype=np.int64)]

        if len(high_quality_fg) + len(high_quality_bg) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int64)

        high_quality_points = np.vstack([high_quality_fg, high_quality_bg]).astype(np.float32)
        high_quality_labels = np.hstack(
            [
                np.ones(len(high_quality_fg), dtype=np.int64),
                np.zeros(len(high_quality_bg), dtype=np.int64),
            ]
        )
        return high_quality_points, high_quality_labels


    def generate_multi_granularity_bboxes(
        self,
        contours: List[np.ndarray],
        image_shape: Tuple[int, int],
        num_single_bboxes: int = 3,
        num_aggregate_bboxes: int = 2,
    ) -> List[List[int]]:
        """从轮廓生成多个不同粒度的候选框，包括单个实例框和聚合框"""
        all_bboxes: List[np.ndarray] = []
        h, w = image_shape[:2]

        contour_areas = [cv2.contourArea(cnt) for cnt in contours]
        sorted_idx = np.argsort(contour_areas)[::-1]
        top_contours = [contours[i] for i in sorted_idx[:num_single_bboxes]]

        for cnt in top_contours:
            x, y, box_w, box_h = cv2.boundingRect(cnt)
            all_bboxes.append(np.array([x, y, x + box_w, y + box_h], dtype=np.int32))

        if len(contours) >= 2 and num_aggregate_bboxes > 0:
            all_points = np.vstack([cnt.reshape(-1, 2) for cnt in contours])
            x_min, y_min = all_points.min(axis=0)
            x_max, y_max = all_points.max(axis=0)
            all_bboxes.append(np.array([x_min, y_min, x_max, y_max], dtype=np.int32))

            if len(sorted_idx) >= 2 and num_aggregate_bboxes > 1:
                top2_contours = [contours[sorted_idx[0]], contours[sorted_idx[1]]]
                top2_points = np.vstack([cnt.reshape(-1, 2) for cnt in top2_contours])
                x_min2, y_min2 = top2_points.min(axis=0)
                x_max2, y_max2 = top2_points.max(axis=0)
                all_bboxes.append(np.array([x_min2, y_min2, x_max2, y_max2], dtype=np.int32))

        clipped = []
        for bbox in all_bboxes:
            bbox = np.clip(bbox, [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1]).astype(np.int32)
            clipped.append(bbox.tolist())
        return clipped

    @staticmethod
    def xyxy_to_coco(bbox_xyxy: Union[np.ndarray, List[float], Tuple[float, float, float, float]]) -> List[int]:
        """将XYXY格式的边界框转换为COCO格式的边界框 [x, y, w, h]"""
        bbox = np.asarray(bbox_xyxy, dtype=np.float32).reshape(-1)
        if bbox.size != 4:
            return [0, 0, 1, 1]

        x0, y0, x1, y1 = bbox.tolist()
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        w = max(1.0, x1 - x0)
        h = max(1.0, y1 - y0)
        return [int(round(x0)), int(round(y0)), int(round(w)), int(round(h))]

    def generate_prompt_bbox(
        self,
        full_mask: np.ndarray,
        contours: List[np.ndarray],
        image_shape: Tuple[int, int],
        bbox_padding_ratio: float = 0.05,
        max_padding_px: int = 12,
    ) -> Dict[str, List[int]]:
        """
        Generate one box prompt aligned with the whole target mask.

        This fixes the training mismatch where a list of XYXY boxes was being
        written into COCO's bbox field.
        """
        h, w = image_shape[:2]
        ys, xs = np.where(full_mask > 0)

        if len(xs) > 0 and len(ys) > 0:
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        elif contours:
            all_points = np.vstack([cnt.reshape(-1, 2) for cnt in contours])
            x0, y0 = [int(v) for v in all_points.min(axis=0).tolist()]
            x1, y1 = [int(v) for v in all_points.max(axis=0).tolist()]
        else:
            x0, y0, x1, y1 = 0, 0, min(1, w - 1), min(1, h - 1)

        box_w = max(1, x1 - x0)
        box_h = max(1, y1 - y0)
        pad_x = min(max_padding_px, max(1, int(round(box_w * bbox_padding_ratio))))
        pad_y = min(max_padding_px, max(1, int(round(box_h * bbox_padding_ratio))))

        bbox_xyxy = [
            max(0, x0 - pad_x),
            max(0, y0 - pad_y),
            min(w - 1, x1 + pad_x),
            min(h - 1, y1 + pad_y),
        ]

        bbox_xyxy = np.clip(np.asarray(bbox_xyxy, dtype=np.int32), [0, 0, 0, 0], [w - 1, h - 1, w - 1, h - 1]).tolist()
        return {
            "xyxy": [int(v) for v in bbox_xyxy],
            "coco": self.xyxy_to_coco(bbox_xyxy),
        }

    def generate_high_quality_prompts(
        self,
        image_path: str,
        mask_path: str,
        fg_sample_num: int = 100,
        bg_sample_num: int = 50,
        top_k_fg: int = 6,
        top_k_bg: int = 6,
        num_single_bboxes: int = 3,
        num_aggregate_bboxes: int = 2,
        min_area_threshold: int = 200,
    ) -> Dict[str, Union[List[List[float]], List[int], List[List[int]]]]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image from {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        full_mask = self.preprocess_mask(mask_path)
        image_shape = image.shape

        instance_masks, contours = self.split_mask_to_instances(full_mask, min_area_threshold)
        if len(instance_masks) == 0:
            raise ValueError("No valid foreground instance found in mask after filtering.")

        self.sam_predictor.set_image(image)

        candidate_points, candidate_labels = self.sample_candidate_points(
            instance_masks,
            full_mask,
            image_shape,
            fg_sample_num,
            bg_sample_num,
        )
        high_quality_points, high_quality_labels = self.filter_high_quality_points(
            self.sam_predictor,
            candidate_points,
            candidate_labels,
            full_mask,
            instance_masks,
            top_k_fg,
            top_k_bg,
        )

        prompt_bbox = self.generate_prompt_bbox(full_mask, contours, image_shape)
        candidate_bboxes_xyxy = self.generate_multi_granularity_bboxes(
            contours,
            image_shape,
            num_single_bboxes,
            num_aggregate_bboxes,
        )

        prompts = {
            "points": high_quality_points.astype(np.float32).tolist(),
            "labels": high_quality_labels.astype(np.int64).tolist(),
            "bbox_prompt": prompt_bbox["coco"],
            "bbox_prompt_xyxy": prompt_bbox["xyxy"],
            "candidate_bboxes_xyxy": candidate_bboxes_xyxy,
        }

        self.sam_predictor.reset_image()
        return prompts

    def allocate_points_by_area(
        self,
        instance_masks: List[np.ndarray], # 每个实例的二值掩码列表
        total_points: int, # 要分配的总点数
        min_points_per_instance: int = 1,
        )-> List[int]:
            """
            根据实例面积动态分配点数：
            - 每个有效实例至少分配 min_points_per_instance 个点
            - 剩余点数按面积比例分配
            - 返回长度为实例数的列表，每个元素表示对应实例应分配的点数
            """
            num_instances = len(instance_masks)
            if num_instances == 0:
                return []

            # 保证总点数至少能覆盖每个实例一个点
            total_points = max(total_points, num_instances * min_points_per_instance)

            areas = np.array([np.sum(mask > 0) for mask in instance_masks], dtype=np.float32)
            areas = np.sqrt(np.maximum(areas, 1.0)) # 面积开根号，弱化大实例的过度优势，同时保证小实例至少有1点（通过后续的最小点数分配）

            # 先给每个实例分配最小点数
            allocation = np.full(num_instances, min_points_per_instance, dtype=np.int64)
            remaining = total_points - num_instances * min_points_per_instance

            if remaining <= 0:
                return allocation.tolist()

            area_sum = float(areas.sum()) # 总面积
            if area_sum <= 0:
                for i in range(remaining):
                    allocation[i % num_instances] += 1
                return allocation.tolist()

            # 按面积比例分配剩余点数
            raw_extra = remaining * (areas / area_sum)
            extra_floor = np.floor(raw_extra).astype(np.int64)
            allocation += extra_floor

            # 用最大余数法补齐剩余
            residual = remaining - int(extra_floor.sum())
            if residual > 0:
                remainders = raw_extra - extra_floor
                order = np.argsort(remainders)[::-1]
                for i in range(residual):
                    allocation[order[i]] += 1

            return allocation.tolist()
    
    def select_instance_aware_fg_points(
        self,
        fg_points: np.ndarray,
        fg_scores: np.ndarray,
        instance_masks: List[np.ndarray],
        total_fg_points: int,
        fg_min_distance: float = 35.0,
    ) -> np.ndarray:
        """
        实例感知的前景点筛选：
        1. 每个实例至少选1个高质量点
        2. 剩余点数按实例面积比例继续分配
        3. 每个实例内部仍使用 select_diverse_points 做分散筛选
        返回：被选中的 fg_points 的索引（相对于 fg_points）
        """
        if len(fg_points) == 0 or len(instance_masks) == 0 or total_fg_points <= 0:
            return np.empty((0,), dtype=np.int64)

        # 至少每个实例1个
        allocations = self.allocate_points_by_area(
            instance_masks=instance_masks,
            total_points=total_fg_points,
            min_points_per_instance=1,
        )

        selected_global_indices = []

        # 建立每个点属于哪个实例
        point_instance_ids = -np.ones(len(fg_points), dtype=np.int64)

        point_xy = np.round(fg_points).astype(int)
        for idx, (x, y) in enumerate(point_xy):
            x = np.clip(x, 0, instance_masks[0].shape[1] - 1)
            y = np.clip(y, 0, instance_masks[0].shape[0] - 1)
            for inst_id, inst_mask in enumerate(instance_masks):
                if inst_mask[y, x] > 0:
                    point_instance_ids[idx] = inst_id
                    break

        # 对每个实例分别筛点
        for inst_id, quota in enumerate(allocations):
            inst_indices = np.where(point_instance_ids == inst_id)[0]
            if len(inst_indices) == 0 or quota <= 0:
                continue

            inst_points = fg_points[inst_indices]
            inst_scores = fg_scores[inst_indices]

            local_selected = self.select_diverse_points(
                points=inst_points,
                scores=inst_scores,
                top_k=min(quota, len(inst_points)),
                min_distance=fg_min_distance,
            )

            selected_global_indices.extend(inst_indices[local_selected].tolist())

        if len(selected_global_indices) == 0:
            return np.empty((0,), dtype=np.int64)

        # 去重
        selected_global_indices = np.array(sorted(set(selected_global_indices)), dtype=np.int64)
        return selected_global_indices

    def visualize_prompts_with_coords(
        self,
        image_path: str,
        mask_path: str,
        prompts: Dict[str, Union[np.ndarray, List[np.ndarray], List[List[float]], List[int], List[List[int]]]],
        show_candidate_bboxes: bool = False,
        save_path = None,
        point_text_max_rows: int = 20,
    ):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image from {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = self.preprocess_mask(mask_path)

        points = np.asarray(prompts.get("points", []), dtype=np.float32).reshape(-1, 2)
        labels = np.asarray(prompts.get("labels", []), dtype=np.int64).reshape(-1)
        candidate_bboxes = prompts.get("candidate_bboxes_xyxy", [])
        prompt_bbox_xyxy = np.asarray(prompts.get("bbox_prompt_xyxy", []), dtype=np.float32).reshape(-1)

        fg_points = points[labels == 1] if len(points) > 0 else np.empty((0, 2), dtype=np.float32)
        bg_points = points[labels == 0] if len(points) > 0 else np.empty((0, 2), dtype=np.float32)

        fg_text_lines = ["FG Points:"]
        if len(fg_points) == 0:
            fg_text_lines.append("  None")
        else:
            for i, p in enumerate(fg_points[:point_text_max_rows]):
                fg_text_lines.append(f"  {i+1}: ({int(round(p[0]))}, {int(round(p[1]))})")
            if len(fg_points) > point_text_max_rows:
                fg_text_lines.append(f"  ... total={len(fg_points)}")

        bg_text_lines = ["BG Points:"]
        if len(bg_points) == 0:
            bg_text_lines.append("  None")
        else:
            for i, p in enumerate(bg_points[:point_text_max_rows]):
                bg_text_lines.append(f"  {i+1}: ({int(round(p[0]))}, {int(round(p[1]))})")
            if len(bg_points) > point_text_max_rows:
                bg_text_lines.append(f"  ... total={len(bg_points)}")

        text_block = "\n".join(fg_text_lines + [""] + bg_text_lines)

        fig = plt.figure(figsize=(18, 6))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])

        ax1.imshow(image)
        ax1.set_title("Original Image")
        ax1.axis("off")

        ax2.imshow(mask, cmap="gray")
        ax2.set_title("Mask")
        ax2.axis("off")

        ax3.imshow(image)

        if len(fg_points) > 0:
            ax3.scatter(fg_points[:, 0], fg_points[:, 1], color="red", s=55, marker="o", label="Foreground")
        if len(bg_points) > 0:
            ax3.scatter(bg_points[:, 0], bg_points[:, 1], color="blue", s=55, marker="x", label="Background")

        if show_candidate_bboxes:
            for i, bbox in enumerate(candidate_bboxes):
                if not isinstance(bbox, (list, tuple, np.ndarray)) or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = bbox
                rect = Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    fill=False, edgecolor="yellow", linewidth=1.2, linestyle="--",
                    label="Candidate BBox" if i == 0 else None
                )
                ax3.add_patch(rect)

        if prompt_bbox_xyxy.size == 4:
            x1, y1, x2, y2 = prompt_bbox_xyxy.tolist()
            rect = Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, edgecolor="lime", linewidth=2.2, label="Prompt BBox"
            )
            ax3.add_patch(rect)

        ax3.set_title("Prompts")
        ax3.axis("off")
        ax3.legend(loc="upper right")

        ax3.text(
            1.03, 0.98, text_block,
            transform=ax3.transAxes,
            fontsize=10,
            va="top",
            ha="left",
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="gray")
        )

        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Visualization saved to: {save_path}")

        plt.show()

if __name__ == "__main__":
    import sys
    sys.path.append("segment_anything")
    from segment_anything import SamPredictor, sam_model_registry  # type: ignore

    IMAGE_PATH = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data/AEL/images/AEL_0001.jpg"
    MASK_PATH = "D:/Download/CodeSpace/SAM_Road_diseases/source/essence_data/AEL/masks/AEL_0001.png"
    CHECKPOINTS_PATH = "D:/Download/CodeSpace/GitFiles/sam_for_road_diseases/finetune/vit_model/sam_vit_b_01ec64.pth"

    sam_model = sam_model_registry["vit_b"](checkpoint=CHECKPOINTS_PATH)
    sam_predictor = SamPredictor(sam_model)
    prompt_predictor = PromptPredictor(sam_model, sam_predictor)

    prompts = prompt_predictor.generate_high_quality_prompts(
        image_path=IMAGE_PATH,
        mask_path=MASK_PATH,
        fg_sample_num=100,
        bg_sample_num=50,
        top_k_fg=6,
        top_k_bg=6,
        num_single_bboxes=3,
        num_aggregate_bboxes=2,
        min_area_threshold=300, # 单位为像素
    )

    print("=" * 50)
    print("Generated point prompts:")
    points = np.asarray(prompts["points"], dtype=np.float32).reshape(-1, 2)
    labels = np.asarray(prompts["labels"], dtype=np.int64).reshape(-1)
    print(f"  Foreground points: {points[labels == 1]}")
    print(f"  Background points: {points[labels == 0]}")
    print(f"  Prompt bbox (COCO): {prompts['bbox_prompt']}")
    print(f"  Prompt bbox (XYXY): {prompts['bbox_prompt_xyxy']}")
    print(f"  Candidate bboxes (XYXY): {prompts['candidate_bboxes_xyxy']}")
    print("=" * 50)

    prompt_predictor.visualize_prompts_with_coords(IMAGE_PATH, MASK_PATH, prompts) #type: ignore
