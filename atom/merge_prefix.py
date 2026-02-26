import math
from typing import Callable, Tuple

import torch


def do_nothing(x, mode=None):
    return x


def bipartite_soft_matching(
    metric: torch.Tensor,
    r: int,
    class_token: bool = False,
    distill_token: bool = False,
) -> Tuple[Callable, Callable]:
    """
    Applies Token Merging with a balanced matching set (50%, 50%).

    Input size is [batch, tokens, channels].
    r indicates the number of tokens to remove (max 50% of tokens).

    Extra args:
     - class_token: Whether or not there's a class token.
     - distill_token: Whether or not there's also a distillation token.

    When enabled, the class token and distillation tokens won't get merged.
    
    Args:
    - metric: Tensor containing representation for each token.
    - r: Number of tokens to merge.
    - class_token: Boolean indicating presence of a class token.
    - distill_token: Boolean indicating presence of a distillation token.

    Returns:
    - merge: Function to merge tokens.
    - unmerge: Function to undo the merging of tokens.
    """
    # Count the number of tokens that shouldn't be merged (protected tokens).
    protected = 0
    if class_token:
        protected += 1
    if distill_token:
        protected += 1

    # Compute the effective `r`, ensuring it doesn't exceed available tokens.
    # We can only reduce by a maximum of 50% tokens
        
    # print(f'bipartite_metric.shape: {metric.shape}')
    t = metric.shape[1]
    r = min(r, (t - protected) // 2)

    if r <= 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        # Normalize the metric tensor for accurate dot product calculations.
        metric = metric / metric.norm(dim=-1, keepdim=True)
        # print("normalized metric.shape: ", metric.shape)
        
        # Split the tokens into two sets: `a` for even indices and `b` for odd indices.
        a, b = metric[..., ::2, :], metric[..., 1::2, :]
        
        # Compute similarity scores between tokens in `a` and `b` using dot product.
        scores = a @ b.transpose(-1, -2)

        # Ensure the class and distillation tokens are not merged.
        if class_token:
            scores[..., 0, :] = -math.inf
        if distill_token:
            scores[..., :, 0] = -math.inf

        # Find the tokens in `a` that have the highest similarity with any token in `b`.
        node_max, node_idx = scores.max(dim=-1)
        
        # Sort the tokens in `a` by their highest similarity score in descending order.
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        # Extract the indices for tokens that will and will not be merged.
        unm_idx = edge_idx[..., r:, :]  # Unmerged Tokens
        src_idx = edge_idx[..., :r, :]  # Merged Tokens
        
        # Get the corresponding indices in `b` for the tokens in `a` that will be merged.
        dst_idx = node_idx[..., None].gather(dim=-2, index=src_idx)

        if class_token:
            # Sort to ensure the class token is at the start
            unm_idx = unm_idx.sort(dim=1)[0]

    def merge(x: torch.Tensor, mode="mean") -> torch.Tensor:
        src, dst = x[..., ::2, :], x[..., 1::2, :]
        n, t1, c = src.shape
        unm = src.gather(dim=-2, index=unm_idx.expand(n, t1 - r, c))
        src = src.gather(dim=-2, index=src_idx.expand(n, r, c))
        dst = dst.scatter_reduce(-2, dst_idx.expand(n, r, c), src, reduce=mode)

        if distill_token:
            return torch.cat([unm[:, :1], dst[:, :1], unm[:, 1:], dst[:, 1:]], dim=1)
        else:
            return torch.cat([unm, dst], dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        unm_len = unm_idx.shape[1]
        unm, dst = x[..., :unm_len, :], x[..., unm_len:, :]
        n, _, c = unm.shape

        src = dst.gather(dim=-2, index=dst_idx.expand(n, r, c))

        out = torch.zeros(n, metric.shape[1], c, device=x.device, dtype=x.dtype)

        out[..., 1::2, :] = dst
        out.scatter_(dim=-2, index=(2 * unm_idx).expand(n, unm_len, c), src=unm)
        out.scatter_(dim=-2, index=(2 * src_idx).expand(n, r, c), src=src)

        return out

    return merge, unmerge

def merge_wavg(
    merge: Callable, x: torch.Tensor, size: torch.Tensor = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies the merge function by taking a weighted average based on token size.
    Returns the merged tensor and the new token sizes.
    """
    
    # If no token sizes are provided, assume all tokens have a size of 1.
    if size is None:
        size = torch.ones_like(x[..., 0, None])
        
    # Merge the input tensor 'x' after scaling it by the token sizes.
    x = merge(x * size, mode="sum")
    # Merge the token sizes.
    size = merge(size, mode="sum")

    # Compute the weighted average of the merged tensor by dividing it by the merged token sizes.
    x = x / size
    return x, size


def merge_source(
    merge: Callable, x: torch.Tensor, source: torch.Tensor = None
) -> torch.Tensor:
    """
    For source tracking. Source is an adjacency matrix between the initial tokens and final merged groups.
    x is used to find out how many tokens there are in case the source is None.
    """
    # If no source matrix is provided, create an identity matrix for each batch in 'x'.
    if source is None:
        n, t, _ = x.shape
        source = torch.eye(t, device=x.device)[None, ...].expand(n, t, t)
    
    # Merge the source matrix using the maximum value among the merged tokens.
    source = merge(source, mode="amax")
    return source