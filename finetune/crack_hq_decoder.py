"""HQ-SAM 的 Mask Decoder 模块，增加了一个专门用于裂纹检测的高质量分支。"""
from __future__ import annotations

from typing import Any, Dict, Optional, Type

import torch
from torch import nn

from segment_anything.modeling.common import LayerNorm2d 
from segment_anything.modeling.mask_decoder import MLP, MaskDecoder 


class CrackHQMaskDecoder(MaskDecoder):
    """在 SAM Mask Decoder 基础上增加一个专门用于裂纹检测的高质量分支。"""
    def __init__(
        self,
        *,
        transformer_dim: int,
        transformer: nn.Module,
        num_multimask_outputs: int = 3,
        activation: Type[nn.Module] = nn.GELU,
        iou_head_depth: int = 3,
        iou_head_hidden_dim: int = 256,
    ) -> None:
        super().__init__(
            transformer_dim=transformer_dim,
            transformer=transformer,
            num_multimask_outputs=num_multimask_outputs,
            activation=activation,
            iou_head_depth=iou_head_depth,
            iou_head_hidden_dim=iou_head_hidden_dim,
        )
        out_dim = transformer_dim // 8

        self.hq_token = nn.Embedding(1, transformer_dim)
        self.hq_mlp = MLP(transformer_dim, transformer_dim, out_dim, 3)
        self.hq_alpha = nn.Parameter(torch.tensor(0.5))

        self.hq_image_proj = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4, kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, out_dim, kernel_size=2, stride=2),
            activation(),
        )
        self.hq_feature_fuse = nn.Sequential(
            nn.Conv2d(out_dim * 2, out_dim, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_dim),
            activation(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(out_dim),
            activation(),
        )

    @classmethod
    def from_mask_decoder(
        cls,
        base_decoder: MaskDecoder,
        state_dict: Optional[Dict[str, Any]] = None,
    ) -> "CrackHQMaskDecoder":
        hidden_dim = base_decoder.iou_prediction_head.layers[0].out_features
        decoder = cls(
            transformer_dim=base_decoder.transformer_dim,
            transformer=base_decoder.transformer,
            num_multimask_outputs=base_decoder.num_multimask_outputs,
            iou_head_depth=base_decoder.iou_prediction_head.num_layers,
            iou_head_hidden_dim=hidden_dim,
        )

        if state_dict is None:
            decoder.load_state_dict(base_decoder.state_dict(), strict=False)
        else:
            decoder.load_state_dict(state_dict, strict=False)
        return decoder

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool,
    ):
        sam_masks, hq_mask, iou_pred = self.predict_masks(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
        )

        # 以第一个 SAM mask 作为主分支
        base_mask = sam_masks[:, :1]

        # HQ 只做局部增强
        gate = torch.sigmoid(base_mask)
        fused_mask = base_mask + self.hq_alpha * gate * hq_mask

        return fused_mask, iou_pred[:, :1]

    def predict_masks(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
    ):
        output_tokens = torch.cat(
            [self.iou_token.weight, self.mask_tokens.weight, self.hq_token.weight],
            dim=0,
        )
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_prompt_embeddings.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_prompt_embeddings), dim=1)

        repeat_factor = tokens.shape[0] // image_embeddings.shape[0]
        image_embeddings = torch.repeat_interleave(image_embeddings, repeat_factor, dim=0)
        dense_prompt_embeddings = torch.repeat_interleave(dense_prompt_embeddings, repeat_factor, dim=0)

        src = image_embeddings + dense_prompt_embeddings
        pos_src = torch.repeat_interleave(image_pe, repeat_factor, dim=0)
        b, c, h, w = src.shape

        hs, src = self.transformer(src, pos_src, tokens)
        iou_token_out = hs[:, 0, :]
        mask_tokens_out = hs[:, 1 : 1 + self.num_mask_tokens, :]
        hq_token_out = hs[:, 1 + self.num_mask_tokens, :]

        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled_embedding = self.output_upscaling(src)
        image_features = self.hq_image_proj(image_embeddings)
        hq_features = self.hq_feature_fuse(torch.cat([upscaled_embedding, image_features], dim=1))

        hyper_in = torch.stack(
            [mlp(mask_tokens_out[:, i, :]) for i, mlp in enumerate(self.output_hypernetworks_mlps)],
            dim=1,
        )
        b, c, h, w = upscaled_embedding.shape
        sam_masks = (hyper_in @ upscaled_embedding.view(b, c, h * w)).view(b, -1, h, w)

        hq_hyper = self.hq_mlp(hq_token_out)
        hq_mask = (hq_hyper.unsqueeze(1) @ hq_features.view(b, c, h * w)).view(b, 1, h, w)

        iou_pred = self.iou_prediction_head(iou_token_out)
        return sam_masks, hq_mask, iou_pred



def build_crack_hq_decoder(base_decoder: MaskDecoder, state_dict: Optional[Dict[str, Any]] = None) -> CrackHQMaskDecoder:
    """从基础的 SAM Mask Decoder 构建一个 CrackHQMaskDecoder，并加载权重。"""
    return CrackHQMaskDecoder.from_mask_decoder(base_decoder, state_dict=state_dict)


def upgrade_sam_mask_decoder(sam_model: Any, state_dict: Optional[Dict[str, Any]] = None) -> Any:
    """将 SAM 模型的 Mask Decoder 替换为 CrackHQMaskDecoder，并加载权重。"""
    sam_model.mask_decoder = build_crack_hq_decoder(sam_model.mask_decoder, state_dict=state_dict)
    return sam_model
