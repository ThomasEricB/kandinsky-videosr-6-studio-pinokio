"""NABLA sparse attention without flex attention, for machines where it can't be compiled.

The SR transformer's attention (diffusers `Kandinsky6SRAttnProcessor`) builds a block mask
over 64-token blocks and runs it through `flex_attention`. Flex attention is only fast and
memory-safe when `torch.compile` can generate a kernel for it, which needs Triton (NVIDIA,
AMD and Intel GPUs on Linux, triton-windows on Windows). Uncompiled, it materialises the full
attention matrix: ~2 billion scores per head for one 512x768 tile, far more than any machine
has. That rules out Apple Silicon, the CPU, and Windows without Triton.

This processor computes the same thing another way. Every selected key block is a "full"
block of the flex BlockMask (the diffusers mask has no mask_mod), so attention for one query
block is plain softmax attention over the concatenation of its selected key/value blocks.
For a chunk of query blocks at a time it gathers those blocks (padded to the longest list
in the chunk, padding masked out) and calls `scaled_dot_product_attention`, which runs on
every device. Memory stays bounded by the chunk size. Results match flex attention up to
floating-point summation order.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from diffusers.models.transformers import transformer_kandinsky6_sr as k6sr

BLOCK = 64  # NABLA block size in tokens (8x8 spatial neighbourhood)


def nabla_block_selection(query: torch.Tensor, key: torch.Tensor, sta: torch.Tensor, threshold: float) -> torch.Tensor:
    """The boolean (B, heads, blocks, blocks) block mask `nabla_block_mask` turns into a BlockMask.

    Mirrors diffusers' `nabla_block_mask` line for line, minus the BlockMask packing.
    Inputs are (B, heads, S, D).
    """
    batch, heads, tokens, dim = query.shape
    blocks = tokens // BLOCK
    qa = query.reshape(batch, heads, blocks, BLOCK, dim).mean(-2)
    ka = key.reshape(batch, heads, blocks, BLOCK, dim).mean(-2).transpose(-2, -1)
    attn_map = torch.softmax((qa @ ka) / math.sqrt(dim), dim=-1)
    vals, inds = attn_map.sort(-1)
    mask = (vals.cumsum_(-1) >= 1 - threshold).int().gather(-1, inds.argsort(-1))
    return torch.logical_or(mask, sta)


def _chunk_size(device: torch.device, heads: int, dim: int, max_blocks: int, itemsize: int) -> int:
    """Query blocks per SDPA call, so the gathered keys+values stay near the memory budget."""
    budget_mb = float(os.environ.get("VSR_SPARSE_CHUNK_MB", "0") or 0)
    if budget_mb <= 0:
        budget_mb = 1024 if device.type == "cpu" else 768
    per_block = 2 * heads * max_blocks * BLOCK * dim * itemsize  # keys + values of one query block
    per_block += heads * BLOCK * max_blocks * BLOCK * 4  # the score matrix SDPA may materialise (fp32 worst case)
    return max(1, int(budget_mb * 2**20 // per_block))


def block_sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, selection: torch.Tensor
) -> torch.Tensor:
    """Attention of (B, heads, S, D) tensors restricted to the selected 64-token key blocks."""
    batch, heads, tokens, dim = query.shape
    blocks = tokens // BLOCK
    q = query.reshape(batch, heads, blocks, BLOCK, dim)
    k = key.reshape(batch, heads, blocks, BLOCK, dim)
    v = value.reshape(batch, heads, blocks, BLOCK, dim)
    counts = selection.sum(-1)  # (B, h, blocks)
    # Selected block indices first (stable order), then the unselected ones as padding.
    order = selection.to(torch.int8).argsort(dim=-1, descending=True, stable=True)
    out = torch.empty_like(q)
    max_blocks = int(counts.max())
    step = _chunk_size(query.device, heads, dim, max_blocks, query.element_size())
    for start in range(0, blocks, step):
        stop = min(start + step, blocks)
        width = int(counts[..., start:stop].max())
        idx = order[..., start:stop, :width]  # (B, h, n, width)
        n = stop - start
        # Gather the selected key/value blocks of each query block: (B, h, n, width*BLOCK, D).
        flat = idx.reshape(batch, heads, n * width)
        gather = flat[..., None, None].expand(-1, -1, -1, BLOCK, dim)
        kk = torch.gather(k, 2, gather).reshape(batch, heads, n, width * BLOCK, dim)
        vv = torch.gather(v, 2, gather).reshape(batch, heads, n, width * BLOCK, dim)
        valid = torch.arange(width, device=query.device) < counts[..., start:stop, None]  # (B, h, n, width)
        mask = None
        if not bool(valid.all()):
            mask = valid[..., None, :, None].expand(-1, -1, -1, BLOCK, -1, BLOCK).reshape(
                batch, heads * n, BLOCK, width * BLOCK
            )
        # 4-D (batch, heads x query blocks, tokens, dim) so SDPA can use its fused kernels.
        result = F.scaled_dot_product_attention(
            q[:, :, start:stop].reshape(batch, heads * n, BLOCK, dim),
            kk.reshape(batch, heads * n, width * BLOCK, dim),
            vv.reshape(batch, heads * n, width * BLOCK, dim),
            attn_mask=mask,
        )
        out[:, :, start:stop] = result.reshape(batch, heads, n, BLOCK, dim)
        del kk, vv, gather, mask, result
    return out.reshape(batch, heads, tokens, dim)


class BlockSparseAttnProcessor:
    """Drop-in for `Kandinsky6SRAttnProcessor` that needs neither flex attention nor Triton."""

    _parallel_config = None

    def __call__(self, attn, hidden_states: torch.Tensor, rotary_emb: torch.Tensor, sparse_params: dict) -> torch.Tensor:
        query = attn.to_query(hidden_states).unflatten(-1, (attn.num_heads, -1))
        key = attn.to_key(hidden_states).unflatten(-1, (attn.num_heads, -1))
        value = attn.to_value(hidden_states).unflatten(-1, (attn.num_heads, -1))
        query = attn.query_norm(query.float()).type_as(query)
        key = attn.key_norm(key.float()).type_as(key)
        query = k6sr.apply_rotary(query, rotary_emb)
        key = k6sr.apply_rotary(key, rotary_emb)

        q, k, v = (t.transpose(1, 2) for t in (query, key, value))  # (B, heads, S, D)
        selection = nabla_block_selection(q, k, sparse_params["sta_mask"], sparse_params["threshold"])
        hidden_states = block_sparse_attention(q, k, v, selection).transpose(1, 2)
        return attn.out_layer(hidden_states.flatten(2, 3))


def install(transformer: torch.nn.Module) -> int:
    """Swap every SR attention processor for the block-sparse one; returns how many were swapped."""
    swapped = 0
    for module in transformer.modules():
        if isinstance(module, k6sr.Kandinsky6SRAttention):
            module.processor = BlockSparseAttnProcessor()
            swapped += 1
    return swapped


# --------------------------------------------------------------------------- compiled flex


_compiled_flex = None
FLEX_KERNEL_OPTIONS = {"BLOCK_M": BLOCK, "BLOCK_N": BLOCK}


def compiled_flex_attention():
    """flex_attention compiled once per process, the way the kandinsky_sr package does it.

    Compiling only the attention call (instead of whole transformer blocks) keeps it
    independent of how the weights are placed, so it also works with group offloading.
    """
    global _compiled_flex
    if _compiled_flex is None:
        from torch.nn.attention.flex_attention import flex_attention

        _compiled_flex = torch.compile(flex_attention, dynamic=True)
    return _compiled_flex


class CompiledFlexAttnProcessor:
    """`Kandinsky6SRAttnProcessor` with the NABLA BlockMask fed straight to compiled flex attention."""

    _parallel_config = None

    def __call__(self, attn, hidden_states: torch.Tensor, rotary_emb: torch.Tensor, sparse_params: dict) -> torch.Tensor:
        query = attn.to_query(hidden_states).unflatten(-1, (attn.num_heads, -1))
        key = attn.to_key(hidden_states).unflatten(-1, (attn.num_heads, -1))
        value = attn.to_value(hidden_states).unflatten(-1, (attn.num_heads, -1))
        query = attn.query_norm(query.float()).type_as(query)
        key = attn.key_norm(key.float()).type_as(key)
        query = k6sr.apply_rotary(query, rotary_emb)
        key = k6sr.apply_rotary(key, rotary_emb)

        q, k, v = (t.transpose(1, 2) for t in (query, key, value))  # (B, heads, S, D)
        block_mask = k6sr.nabla_block_mask(q, k, sparse_params["sta_mask"], thr=sparse_params["threshold"])
        # The NABLA mask uses 64-token blocks; Inductor's default tiles can be 128, which it rejects.
        hidden_states = compiled_flex_attention()(
            q, k, v, block_mask=block_mask, kernel_options=FLEX_KERNEL_OPTIONS
        ).transpose(1, 2)
        return attn.out_layer(hidden_states.flatten(2, 3))


def install_processor(transformer: torch.nn.Module, processor_cls) -> int:
    swapped = 0
    for module in transformer.modules():
        if isinstance(module, k6sr.Kandinsky6SRAttention):
            module.processor = processor_cls()
            swapped += 1
    return swapped
