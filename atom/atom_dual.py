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
from vision_transformer import Block, VisionTransformer_dual
from attention import PreT_Attention

from .merge_prefix import bipartite_soft_matching, merge_source, merge_wavg
from .utils import rep_scheduling

def calculate_num_merged_tokens(original_tokens: torch.Tensor, merged_tokens: torch.Tensor) -> int:
    return original_tokens.shape[1] - merged_tokens.shape[1]

'''
REP Block
'''
class REPBlock_dual(Block):

    def _drop_path1(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop_path1(x) if hasattr(self, "drop_path1") else self.drop_path(x)

    def _drop_path2(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop_path2(x) if hasattr(self, "drop_path2") else self.drop_path(x)

    def forward(
        self, 
        x: torch.Tensor, 
        **kwargs: dict
    ) -> torch.Tensor:
        prompt = kwargs.get("prompt", None)
        prompt_length = 5

        attn_size = self._tome_info["size"] if self._tome_info["prop_attn"] else None
        x_attn, metric = self.attn(self.norm1(x), attn_size=attn_size, prompt=prompt)
        x = x + self._drop_path1(x_attn)

        
        excluded_prompt: torch.Tensor = x[:, :prompt_length, :]
        new_seq_length = x.shape[1] - prompt_length
        excluded_prompt_metric = metric[:, prompt_length:, :]
        excluded_prompt_metric = excluded_prompt_metric[:, :new_seq_length, :]

        if self._tome_info["size"] is not None:
            size_scale = excluded_prompt_metric.shape[1] / metric.shape[1]
            self._tome_info["size"] = self._tome_info["size"] * size_scale
            attn_size = self._tome_info["size"]
        x = x[:, prompt_length:, :]

        r = self._tome_info["r"].pop(0)
        if r > 0:
            merge, _ = bipartite_soft_matching(
                excluded_prompt_metric,
                r,
                self._tome_info["class_token"],
                self._tome_info["distill_token"],
            )
            original_image_tokens = x.clone()            
            x, self._tome_info["size"] = merge_wavg(merge, x, self._tome_info["size"])
            num_merged_tokens = calculate_num_merged_tokens(original_image_tokens, x)
            self._tome_info["num_merged_tokens"] = num_merged_tokens
        
        x = x + self._drop_path2(self.mlp(self.norm2(x)))
        x = torch.cat([excluded_prompt, x], dim=1)
        return x




class ToMeAttention(PreT_Attention):
    """
    Modifications:
     - Apply proportional attention
     - Return the mean of k over heads from attention
    """

    def forward(
        self, 
        x: torch.Tensor, 
        **kwargs: dict
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        size = kwargs.get("size", None)
        prompt = kwargs.get("prompt", None)
        # Note: this is copied from timm.models.vision_transformer.Attention with modifications.
        B, N, C = x.shape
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

        if prompt is not None:
            # prefix key, value
            prompt = prompt.permute(1, 0, 3, 2, 4).contiguous() # 2, B, num_heads, prompt_length, C // num_heads
            key_prefix = prompt[0] # B, num_heads, prompt_length, embed_dim // num_heads
            value_prefix = prompt[1] # B, num_heads, prompt_length, embed_dim // num_heads

            expected_shape = (B, self.num_heads, C // self.num_heads)
            
            assert (key_prefix.shape[0], key_prefix.shape[1], key_prefix.shape[3]) == expected_shape, f'key_prefix.shape: {key_prefix.shape} not match k.shape: {k.shape}'
            assert (value_prefix.shape[0], value_prefix.shape[1], value_prefix.shape[3]) == expected_shape, f'value_prefix.shape: {value_prefix.shape} not match v.shape: {v.shape}'

            k = torch.cat([key_prefix, k], dim=2)
            v = torch.cat([value_prefix, v], dim=2)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Apply proportional attention
        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # Return k as well here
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
    model: VisionTransformer_dual, trace_source: bool = False, prop_attn: bool = True
):
    """
    Applies ToMe to this transformer. Afterward, set r using model.r.

    If you want to know the source of each token (e.g., for visualization), set trace_source = true.
    The sources will be available at model._tome_info["source"] afterward.

    For proportional attention, set prop_attn to True. This is only necessary when evaluating models off
    the shelf. For trianing and for evaluating MAE models off the self set this to be False.
    """
    ToMeVisionTransformer = make_tome_class(model.__class__)

    model.__class__ = ToMeVisionTransformer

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

    if hasattr(model, "dist_token") and model.dist_token is not None:
        model._tome_info["distill_token"] = True

    for module in model.modules():
        if isinstance(module, Block):
            module.__class__ = REPBlock_dual
            module._tome_info = model._tome_info
        elif isinstance(module, PreT_Attention):
            module.__class__ = ToMeAttention
