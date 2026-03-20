"""PromptFilter类，"""
import torch
from torch.cuda.amp import GradScaler, autocast
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
class PromptFilter(nn.Module):
    def __init__(
        self,
        image_width: int = 1024,
        image_height: int = 1024,
        patch_width: int = 64,
        patch_height: int = 64,
    ):
        super().__init__()
        self.image_width = image_width
        self.image_height = image_height
        self.patch_width = patch_width
        self.patch_height = patch_height

        # Encoder for ori_image
        self.encoder_image = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        # Encoder for vit_embed
        self.encoder_vit = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(), 
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        # Decoder to combine and output probability map
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),  # Output probabilities
        )

    def forward(self, ori_image, vit_embed):

        with torch.no_grad():
            # Reshape vit_embed
            vit_embed = vit_embed.view(-1, 1, 1024, 1024)

        # Embed original image
        ori_embed = self.encoder_image(ori_image)
        
        # Embed vit_embed
        vit_embed_out = self.encoder_vit(vit_embed)
        
        # Stack them together along the channel dimension
        combined = torch.cat([ori_embed, vit_embed_out], dim=1)
        
        # Decode the combined output to get probability map
        out = self.decoder(combined)
        return out
