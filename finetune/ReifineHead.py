import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """每一级上采样后的局部残差细化块。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.act(out + identity)
        return out


class RefineHead(nn.Module):
    """
    将 SAM 的 low-res mask logits 与最终 image embeddings 融合，
    并采用两级上采样 256 -> 512 -> 1024 逐步恢复高分辨率分割结果。
    """

    def __init__(self, img_emb_ch: int = 256, mid_ch: int = 64):
        super().__init__()

        self.img_proj = nn.Sequential(
            nn.Conv2d(img_emb_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        self.mask_proj = nn.Sequential(
            nn.Conv2d(1, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )

        # 256x256 尺度先融合高层语义特征与 low-res mask。
        self.fuse_256 = nn.Sequential(
            nn.Conv2d(mid_ch * 2, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.refine_256 = ResidualConvBlock(mid_ch)

        # 512x512 尺度再做一轮上采样后细化。
        self.refine_512 = ResidualConvBlock(mid_ch)

        # 1024x1024 尺度最后一轮上采样后细化。
        self.refine_1024 = ResidualConvBlock(mid_ch)
        self.out_conv = nn.Conv2d(mid_ch, 1, kernel_size=1)

    def forward(self, low_res_masks_256: torch.Tensor, img_emb_64: torch.Tensor) -> torch.Tensor:
        """
        low_res_masks_256: [B,1,256,256]
        img_emb_64:        [B,256,64,64]
        return:            [B,1,1024,1024]
        """
        img_feat = self.img_proj(img_emb_64)
        img_feat = F.interpolate(img_feat, size=(256, 256), mode="bilinear", align_corners=False)

        mask_feat = self.mask_proj(low_res_masks_256)
        x = torch.cat([mask_feat, img_feat], dim=1)
        x = self.fuse_256(x)
        x = self.refine_256(x)

        x = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        x = self.refine_512(x)

        x = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
        x = self.refine_1024(x)

        refined = self.out_conv(x)
        return refined
