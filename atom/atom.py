# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# --------------------------------------------------------

from typing import Tuple

import torch
from vision_transformer import Attention, Block, VisionTransformer

from .merge import bipartite_soft_matching, merge_wavg
from .utils import rep_scheduling



def calculate_num_merged_tokens(original_tokens: torch.Tensor, merged_tokens: torch.Tensor) -> int:
    return original_tokens.shape[1] - merged_tokens.shape[1]

'''
REP Block
'''
class REPBlock(Block):

    def _drop_path1(self, x):
        return self.drop_path1(x) if hasattr(self, "drop_path1") else self.drop_path(x)

    def _drop_path2(self, x):
        return self.drop_path2(x) if hasattr(self, "drop_path2") else self.drop_path(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self._tome_info["r"].pop(0)
        length = self._tome_info["length"]

        prompt_tokens = x[:, :length]
        image_tokens = x[:, length:]

        attn_size = self._tome_info["size"] if self._tome_info["prop_attn"] else None
        image_tokens_attn, metric = self.attn(self.norm1(image_tokens), attn_size)
        image_tokens = image_tokens + self._drop_path1(image_tokens_attn)

        if r > 0:
            merge, _ = bipartite_soft_matching(metric, r, self._tome_info["class_token"], self._tome_info["distill_token"])
            original_image_tokens = image_tokens.clone()
            image_tokens, self._tome_info["size"] = merge_wavg(merge, image_tokens, self._tome_info["size"])

            num_merged_tokens = calculate_num_merged_tokens(original_image_tokens, image_tokens)
            self._tome_info["num_merged_tokens"] = num_merged_tokens

        image_tokens = image_tokens + self._drop_path2(self.mlp(self.norm2(image_tokens)))
        x = torch.cat((prompt_tokens, image_tokens), dim=1)
        return x


class ToMeAttention(Attention):
    """
    Modified attention mechanism to incorporate proportional attention and return a metric.
    
    Modifications:
     - Apply proportional attention
     - Return the mean of k over heads from attention
    """

    def forward(
        self, x: torch.Tensor, size: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the modified attention mechanism.
        
        Args:
        - x (torch.Tensor): Input tensor.
        - size (torch.Tensor, optional): Proportional attention size.
        
        Returns:
        - Tuple[torch.Tensor, torch.Tensor]: Transformed tensor and mean of key vectors.
        """
        
        # Note: this is copied from timm.models.vision_transformer.Attention with modifications.
        # Shape extraction.
        B, N, C = x.shape
        
        # Split the input tensor into query, key, and value components.
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )  # make torchscript happy (cannot use tensor as tuple)

        # Compute attention scores.
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # If size is provided, modify attention scores for proportional attention.
        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]

        # Normalize attention scores.
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # Compute the output tensor using the attention scores and value vectors.
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # Return the output tensor and the mean of key vectors across the heads.
        return x, k.mean(1)


def make_tome_class(transformer_class):
    """
    This function creates a ToMe (Token Merging) variant of a given Vision Transformer class.
    
    Args:
    - transformer_class: Base Vision Transformer class to extend with ToMe.
    
    Returns:
    - ToMeVisionTransformer: Extended Vision Transformer class with ToMe functionality.
    """
    class ToMeVisionTransformer(transformer_class):
        """
        This subclass extends the given transformer class to support the ToMe mechanism.
        
        Modifications:
        - Initialize r, token size, and token sources.
        """

        def forward(self, *args, **kwdargs) -> torch.Tensor:
            """
            Overridden forward method to initialize ToMe-related info before processing.
            """
            self._tome_info["r"] = rep_scheduling(len(self.blocks), self.r)
            self._tome_info["size"] = None
            self._tome_info["source"] = None
            self._tome_info["length"] = self.length

            # Proceed with the forward pass of the base transformer class.
            return super().forward(*args, **kwdargs)

    return ToMeVisionTransformer


def apply_patch(
    model: VisionTransformer, trace_source: bool = False, prop_attn: bool = True
):
    """
    This function patches an instance of a Vision Transformer model to incorporate the ToMe mechanism.
    
    Args:
    - model (VisionTransformer): The model to patch.
    - trace_source (bool, optional): If true, keeps track of the source of each token.
    - prop_attn (bool, optional): If true, propagates attention size for proportional attention.
    
    Notes:
    - If you want to track the source of each token (e.g., for visualization), set `trace_source` to True.
      The sources will be accessible via `model._tome_info["source"]` afterward.
    - For proportional attention, set `prop_attn` to True. This is recommended for evaluating models directly.
      For training or evaluating MAE models, set it to False.
    """
    
    # Create a ToMe variant of the model's class.
    ToMeVisionTransformer = make_tome_class(model.__class__)

    # Convert the model's class to the new ToMe variant.
    model.__class__ = ToMeVisionTransformer
    
    # Initialize ToMe-specific properties.
    model.r = 0
    model.length = 0
    model._tome_info = {
        "r": model.r,
        "size": None,
        "source": None,
        "trace_source": trace_source,
        "prop_attn": prop_attn,
        "class_token": model.cls_token is not None,
        "distill_token": False,
        "length": model.length,
    }

    # Check for a distill token (used in distillation-based models).
    if hasattr(model, "dist_token") and model.dist_token is not None:
        model._tome_info["distill_token"] = True

    # Replace the classes of blocks and attention modules in the model.
    for module in model.modules():
        if isinstance(module, Block):
            module.__class__ = REPBlock
            module._tome_info = model._tome_info
        elif isinstance(module, Attention):
            module.__class__ = ToMeAttention
