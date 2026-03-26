"""负责对模型进行评估和测试，包括在测试集上评估指标的计算和某一结果的可视化展示。"""
import os
import sys
import numpy as np
import torch
import tqdm
from torch.utils.data import DataLoader
from PIL import Image
import matplotlib.pyplot as plt
import torch.nn.functional as F
# 将项目根目录添加到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)  # sam_for_road_diseases 目录
sys.path.insert(0, project_root) # 添加项目根目录到系统路径
# 将segment_anything 目录添加到系统路径
segment_anything_dir = os.path.join(project_root, 'segment_anything')
sys.path.insert(1, segment_anything_dir)

from segment_anything import sam_model_registry, SamPredictor # type: ignore
from Dataset import SAMDataset
from ReifineHead import RefineHead

# 构建数据加载器
def create_dataloader(config,sam_model):
    """创建测试数据加载器"""
    data_config = config['data']

    test_dataset = SAMDataset(
            annotation_file=data_config['annotations']['test'],
            image_dir=data_config['image_dir'],
            split='test',
            image_size=data_config['image_size'],
            sam_model=sam_model
        )
        
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=data_config['num_workers'],
        pin_memory=True
    )

    return test_loader

def load_model(config):
    """加载SAM模型"""
    model_config = config['model']
    checkpoint_path = model_config['checkpoint']
    checkpoint = torch.load(checkpoint_path)
    model_type = model_config['model_type']
    refine_head_dict = None
        
    # 加载模型
    basic_path = "sam_for_road_diseases/finetune/vit_model/sam_vit_b_01ec64.pth"
    sam_model = sam_model_registry[model_type](basic_path) # 先加载基本模型
    
    if isinstance(checkpoint, dict) and 'model_state_dict' not in checkpoint:
        sam_model.load_state_dict(checkpoint)
    else:
        sam_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        refine_head_dict = checkpoint['refine_head_state_dict'] if 'refine_head_state_dict' in checkpoint else None
        

    print(f"Loaded SAM {model_type} from {checkpoint_path}")

    return sam_model, refine_head_dict


# 各个指标计算函数
def iou_score(pred_mask, true_mask):
    """计算IoU指标"""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    iou = intersection / union if union > 0 else 1.0
    return iou


def _sanitize_prompts(batch, device):
    """将 dataset 返回的 prompt 统一成 SAM 所需格式。

    期望 batch 包含：
    - point_coords: (B,K,2) 或 (B,2) 或 numpy
    - point_labels: (B,K) 或 (B,) 或 numpy
    - bbox:        (B,4) 或 (4,) 或 numpy，且为 XYXY

    返回：points=(coords, labels) 或 None，boxes 或 None
    """
    point_coords = batch.get('point_coords', None)
    point_labels = batch.get('point_labels', None)
    bbox = batch.get('bbox', None)

    points = None
    boxes = None

    if point_coords is not None and point_labels is not None:
        if isinstance(point_coords, np.ndarray):
            point_coords = torch.from_numpy(point_coords)
        if isinstance(point_labels, np.ndarray):
            point_labels = torch.from_numpy(point_labels)

        point_coords = point_coords.to(device=device, dtype=torch.float32)
        point_labels = point_labels.to(device=device, dtype=torch.int64)

        if point_coords.dim() == 2 and point_coords.size(-1) == 2:
            point_coords = point_coords.unsqueeze(1)  # [B,1,2]
        if point_labels.dim() == 1:
            point_labels = point_labels.unsqueeze(1)  # [B,1]

        # 若点全是 -1，可认为无点提示
        if not torch.all(point_labels == -1):
            points = (point_coords, point_labels)

    if bbox is not None:
        if isinstance(bbox, np.ndarray):
            bbox = torch.from_numpy(bbox)
        boxes = bbox.to(device=device, dtype=torch.float32)
        if boxes.dim() == 1 and boxes.numel() == 4:
            boxes = boxes.view(1, 4)

    return points, boxes


def _to_numpy_mask(x: torch.Tensor, thr: float = 0.5) -> np.ndarray:
    """logits/prob -> binary mask numpy bool"""
    if x.dtype.is_floating_point:
        x = torch.sigmoid(x)
        x = (x > thr).to(torch.bool)
    else:
        x = x.to(torch.bool)
    return x.detach().cpu().numpy()


def _denormalize_sam_image(image_chw: torch.Tensor, sam_model) -> np.ndarray:
    """将 dataset normalize 后的图像还原到 [0,1] 以便 matplotlib 显示。"""
    img = image_chw.detach().cpu().float()

    pm = getattr(sam_model, 'pixel_mean', torch.tensor([123.675, 116.28, 103.53]))
    ps = getattr(sam_model, 'pixel_std', torch.tensor([58.395, 57.12, 57.375]))
    if isinstance(pm, torch.Tensor):
        pm = pm.detach().cpu().view(3, 1, 1)
    else:
        pm = torch.tensor(pm).view(3, 1, 1)
    if isinstance(ps, torch.Tensor):
        ps = ps.detach().cpu().view(3, 1, 1)
    else:
        ps = torch.tensor(ps).view(3, 1, 1)

    # reverse normalize: x*std + mean, still in 0-255
    img = img * ps + pm
    img = img.clamp(0, 255) / 255.0
    img_hwc = img.permute(1, 2, 0).numpy()
    return img_hwc


def evaluate_model(sam_model, refine_head_dict, test_loader, device, thr: float = 0.5, visualize_index: int = 0):
    """评估模型在测试集上的性能，并可视化一张样本。"""
    sam_model.to(device)
    sam_model.eval()

    refine_head = RefineHead().to(device)
    refine_head.load_state_dict(refine_head_dict)
    refine_head.eval()

    iou_scores = []

    vis_pack = None  # (img_hwc, gt_np, pred_np)

    with torch.no_grad():
        pbar = tqdm.tqdm(test_loader, desc="Evaluating")
        for idx, batch in enumerate(pbar):
            images = batch['image'].to(device)  # [B,3,1024,1024]
            gt_mask = batch['mask'].to(device)  # [B,1,1024,1024]

            points, boxes = _sanitize_prompts(batch, device)

            image_embeddings = sam_model.image_encoder(images)
            sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
                points=points,
                boxes=boxes,
                masks=None,
            )

            low_res_masks, _ = sam_model.mask_decoder(
                image_embeddings=image_embeddings,
                image_pe=sam_model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )


            logits = refine_head(low_res_masks,image_embeddings)

            pred_np = _to_numpy_mask(logits, thr=thr)[0, 0]
            gt_np = _to_numpy_mask(gt_mask, thr=0.5)[0, 0]

            iou = iou_score(pred_np, gt_np)
            iou_scores.append(iou)

            pbar.set_postfix({
                'iou': float(iou),
            })
        pbar.update()

    # 获得最终的平均 IoU 分数
    mean_iou = float(np.mean(iou_scores)) if len(iou_scores) else 0.0
    return mean_iou

    #         if vis_pack is None and idx == visualize_index:
    #             img_hwc = _denormalize_sam_image(images[0], sam_model)
    #             vis_pack = (img_hwc, gt_np, pred_np)

    # mean_iou = float(np.mean(iou_scores)) if len(iou_scores) else 0.0
    # print(f"Mean IoU: {mean_iou:.6f}")

    # if vis_pack is not None:
    #     img_hwc, gt_np, pred_np = vis_pack

    #     plt.figure(figsize=(14, 4))

    #     plt.subplot(1, 4, 1)
    #     plt.title("Input Image")
    #     plt.axis('off')
    #     plt.imshow(img_hwc)

    #     plt.subplot(1, 4, 2)
    #     plt.title("Ground Truth Mask")
    #     plt.axis('off')
    #     plt.imshow(gt_np.astype(np.uint8), cmap='gray', vmin=0, vmax=1)

    #     plt.subplot(1, 4, 3)
    #     plt.title("Predicted Mask")
    #     plt.axis('off')
    #     plt.imshow(pred_np.astype(np.uint8), cmap='gray', vmin=0, vmax=1)

    #     plt.subplot(1, 4, 4)
    #     plt.title("Overlay")
    #     plt.axis('off')
    #     plt.imshow(img_hwc)
    #     plt.imshow(pred_np.astype(np.uint8), cmap='jet', alpha=0.45, vmin=0, vmax=1)

    #     plt.tight_layout()
    #     plt.show()

if __name__ == "__main__":
    # 多个模型放置的文件夹
    pth_dir = "sam_for_road_diseases/finetune/runs/checkpoints"
    pth_files = [f for f in os.listdir(pth_dir) if f.endswith('.pth')]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_list = []

    # 逐个访问文件夹中的模型文件，进行测试
    for pth_file in tqdm.tqdm(pth_files, desc="Testing Models"):
        # print(f"\nTesting model: {pth_file}")
        # 测试配置
        config = {
            "data": {
                "annotations": {
                    "test": "dataset_with_prompt/annotations/test.json"
                },
                "image_dir": "dataset_with_prompt/images",
                "image_size": 1024,
                "num_workers": 6
            },
            "model": {
                "checkpoint": "sam_for_road_diseases/finetune/runs/checkpoints/" + pth_file,
                "model_type": "vit_b"
            }
        }

        # 加载模型
        sam_model, refine_head_dict = load_model(config)

        # 创建数据加载器
        test_loader = create_dataloader(config, sam_model)

        # 评估模型
        iou = evaluate_model(sam_model, refine_head_dict, test_loader, device=device, thr=0.5, visualize_index=0)

        test_list.append((pth_file, iou))
    print(test_list)
