import torch
import torch.nn as nn
import torch.nn.functional as F


class RefineHead(nn.Module):
    """
    将 SAM 的 image_encoder 输出(64x64)与 mask_decoder 输出(256x256 logits)融合，
    生成 1024x1024 的 refined logits，用于细裂缝分割。
    """
    def __init__(self, img_emb_ch: int = 256, mid_ch: int = 64):
        super().__init__()
        # 将 64x64 的 img embedding 投影并上采样到 256x256 后与 mask logits 融合
        self.img_proj = nn.Sequential(
            nn.Conv2d(img_emb_ch, mid_ch, kernel_size=1, bias=False),# 1x1 卷积降维
            nn.BatchNorm2d(mid_ch), # 批归一化
            nn.ReLU(inplace=True), # 激活函数
        )

        # mask logits 是 1 通道，先变成 mid_ch
        self.mask_proj = nn.Sequential(
            nn.Conv2d(1, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # 融合后做两级上采样到 1024
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_ch * 2, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        self.out_conv = nn.Conv2d(mid_ch, 1, kernel_size=1)

    def forward(self, low_res_masks_256: torch.Tensor, img_emb_64: torch.Tensor) -> torch.Tensor:
        """
        low_res_masks_256: [B,1,256,256] (logits)
        img_emb_64:        [B,256,64,64]
        return refined_logits_1024: [B,1,1024,1024]
        """
        img = self.img_proj(img_emb_64)                        # [B,mid,64,64]
        # 注意：这里直接上采样到 256x256，保持与 mask logits 尺寸一致，方便融合；后续再上采到 1024x1024
        img = F.interpolate(img, size=(256, 256), mode="bilinear", align_corners=False)

        m = self.mask_proj(low_res_masks_256)                  # [B,mid,256,256]
        # 融合 img embedding 和 mask logits
        x = torch.cat([m, img], dim=1)                 # [B,2*mid,256,256]
        # 融合后再处理一下，准备上采样到 1024x1024
        x = self.fuse(x)                                       # [B,mid,256,256]

        # 上采样到 1024x1024
        x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
        refined = self.out_conv(x)                             # [B,1,1024,1024] logits
        return refined