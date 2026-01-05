import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
import numpy as np
import json
import cv2
import os

# 1. 定义 Dataset
class SAMDataset(Dataset):
    def __init__(self, json_file, img_dir, sam_model):
        with open(json_file, 'r') as f:
            self.data = json.load(f)
        self.img_dir = img_dir
        self.transform = ResizeLongestSide(sam_model.image_encoder.img_size)
        
    def __len__(self):
        return len(self.data['annotations'])

    def __getitem__(self, idx):
        ann = self.data['annotations'][idx]
        img_info = next(item for item in self.data['images'] if item["id"] == ann["image_id"])
        
        # 加载图像
        image = cv2.imread(os.path.join(self.img_dir, img_info['file_name']))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # type: ignore
        
        # 获取 BBox 和 Point (从你的 JSON 中提取)
        bbox = np.array(ann['bbox']) # [x, y, w, h]
        # 转换为 [x1, y1, x2, y2]
        bbox = np.array([bbox[0], bbox[1], bbox[0]+bbox[2], bbox[1]+bbox[3]])
        
        # 预处理
        input_image = self.transform.apply_image(image)
        input_image_torch = torch.as_tensor(input_image).permute(2, 0, 1).contiguous()
        transformed_bbox = self.transform.apply_boxes(bbox, image.shape[:2])
        
        # 此处省略了 Mask 的 RLE 解码过程，训练时需转换为 Binary Mask
        # 假设你已经有处理函数 get_mask_from_rle
        # gt_mask = get_mask_from_rle(ann['segmentation']) 

        return {
            "image": input_image_torch,
            "boxes": torch.as_tensor(transformed_bbox, dtype=torch.float),
            "original_size": image.shape[:2]
            # "gt_mask": torch.as_tensor(gt_mask)
        }

# 2. 训练循环
def train_sam(model, dataloader, epochs=10, lr=1e-5):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    # 通常只微调 Mask Decoder，冻结 Image Encoder
    for param in model.image_encoder.parameters():
        param.requires_grad = False
    for param in model.prompt_encoder.parameters():
        param.requires_grad = False
        
    optimizer = optim.Adam(model.mask_decoder.parameters(), lr=lr, weight_decay=0)
    loss_fn = nn.MSELoss() # 或者使用 Dice Loss / BCE Loss

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch in dataloader:
            # 提取数据
            input_image = batch['image'].to(device)
            box_prompt = batch['boxes'].to(device)
            
            # 1. 图像编码
            with torch.no_grad():
                image_embedding = model.image_encoder(input_image)
            
            # 2. Prompt 编码
            sparse_embeddings, dense_embeddings = model.prompt_encoder(
                points=None,
                boxes=box_prompt,
                masks=None,
            )
            
            # 3. 解码预测
            low_res_masks, iou_predictions = model.mask_decoder(
                image_embeddings=image_embedding,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            
            # 4. 计算 Loss 并更新 (此处以伪代码示意 Loss 计算)
            # loss = loss_fn(low_res_masks, batch['gt_mask'])
            # optimizer.zero_grad()
            # loss.backward()
            # optimizer.step()
            # epoch_loss += loss.item()
            
        print(f"Epoch {epoch} finished.")

# 3. 执行
model = sam_model_registry["vit_b"](checkpoint="segment_anything_main\\vit_model\\sam_vit_b_01ec64.pth")
dataset = SAMDataset("train.json", "images/", model)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
train_sam(model, dataloader)