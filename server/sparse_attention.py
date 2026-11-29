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
For a group of query blocks at a time it gathers the key blocks any of them selected, masks
out the rest per query block and calls `scaled_dot_product_attention`, which runs on every
device. Memory stays bounded by the group size. Results match flex attention up to
floating-point summation order.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from diffusers.models.transformers import transformer_kandinsky6_sr as k6sr

BLOCK = 64  # NABLA block size in tokens (8x8 spatial neighbourhood)
YIELD = None  # called after every chunk of block_sparse_attention, if set (loader.install_gpu_yield)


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


def _group_size(device: torch.device, heads: int, dim: int, width: int, blocks: int, itemsize: int) -> int:
    """Query blocks per SDPA call, so its mask, scores and gathered keys stay near the budget."""
    budget_mb = float(os.environ.get("VSR_SPARSE_CHUNK_MB", "0") or 0)
    if budget_mb <= 0:
        # Apple GPUs also draw the screen: smaller chunks keep each stretch of GPU work short.
        budget_mb = {"cpu": 2048, "mps": 768}.get(device.type, 3072)
    # The token mask (bool) and the score matrix SDPA may materialise (fp32 worst case).
    per_block = heads * BLOCK * width * BLOCK * (1 + 4)
    return max(1, min(blocks, int(budget_mb * 2**20 // per_block)))


def block_sparse_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, selection: torch.Tensor
) -> torch.Tensor:
    """Attention of (B, heads, S, D) tensors restricted to the selected 64-token key blocks.

    Query blocks go in groups: each group gathers the union of its blocks' selections once
    and masks out, per query block, the blocks it did not select. Neighbouring query blocks
    select mostly the same blocks, so this reads each key block a few times per layer
    instead of once per query block that selected it: about 3x faster than one query block
    at a time, with the same result. When the union is nearly everything, the keys are
    used in place without gathering.
    """
    batch, heads, tokens, dim = query.shape
    blocks = tokens // BLOCK
    k = key.reshape(batch, heads, blocks, BLOCK, dim)
    v = value.reshape(batch, heads, blocks, BLOCK, dim)
    out = torch.empty_like(query)
    # Size the groups for the widest union a group could have: every block.
    step = _group_size(query.device, heads, dim, blocks, blocks, query.element_size())
    for start in range(0, blocks, step):
        stop = min(start + step, blocks)
        chosen = selection[:, :, start:stop]  # (B, h, n, blocks)
        union = chosen.any(-2)  # (B, h, blocks)
        width = int(union.sum(-1).max())
        if width > 0.85 * blocks:  # gathering would copy almost everything
            kk, vv, allowed, width = key, value, chosen, blocks
        else:
            # The union's block indices first (stable order), padding after; padding is masked.
            idx = union.to(torch.int8).argsort(dim=-1, descending=True, stable=True)[..., :width]
            gather = idx[..., None, None].expand(-1, -1, -1, BLOCK, dim)
            kk = torch.gather(k, 2, gather).reshape(batch, heads, width * BLOCK, dim)
            vv = torch.gather(v, 2, gather).reshape(batch, heads, width * BLOCK, dim)
            allowed = chosen.gather(-1, idx[:, :, None, :].expand(-1, -1, stop - start, -1))
            del gather
        n = stop - start
        mask = allowed[:, :, :, None, :, None].expand(-1, -1, -1, BLOCK, -1, BLOCK).reshape(
            batch, heads, n * BLOCK, width * BLOCK)
        out[:, :, start * BLOCK:stop * BLOCK] = F.scaled_dot_product_attention(
            query[:, :, start * BLOCK:stop * BLOCK], kk, vv, attn_mask=mask)
        del kk, vv, mask, allowed
        if YIELD is not None:
            YIELD()
    return out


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
_flex_failed: str | None = None  # why compiled flex failed on a real tile, if it did
FLEX_KERNEL_OPTIONS = {"BLOCK_M": BLOCK, "BLOCK_N": BLOCK}


def compiled_flex_attention():
    """flex_attention compiled once per process, the way the kandinsky_sr package does it.

    Compiling only the attention call (instead of whole transformer blocks) keeps it
    independent of how the weights are placed, so it also works with group offloading.
    """
    global _compiled_flex
    if _compiled_flex is None:
        from torch.nn.attention.flex_attention import flex_attention

        # fullgraph: if Dynamo can't compile it, fail (and fall back to the block-sparse SDPA)
        # instead of running flex attention eagerly, which builds the whole attention matrix:
        # tens of GB for one tile, enough to swap a Mac until it freezes.
        _compiled_flex = torch.compile(flex_attention, dynamic=True, fullgraph=True)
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
        global _flex_failed
        if not _flex_failed:
            try:
                block_mask = k6sr.nabla_block_mask(q, k, sparse_params["sta_mask"], thr=sparse_params["threshold"])
                # The NABLA mask uses 64-token blocks; Inductor's default tiles can be 128, which it rejects.
                hidden_states = compiled_flex_attention()(
                    q, k, v, block_mask=block_mask, kernel_options=FLEX_KERNEL_OPTIONS
                ).transpose(1, 2)
                return attn.out_layer(hidden_states.flatten(2, 3))
            except Exception as error:  # noqa: BLE001 - anything but running out of memory: fall back
                if "out of memory" in str(error).lower():
                    raise
                # The startup check compiles a tiny mask; a real tile can still fail (e.g. a
                # Metal kernel limit). The sparse SDPA computes the same thing, only slower.
                _flex_failed = str(error).splitlines()[0][:200] if str(error) else type(error).__name__
                print(f"Flex attention failed on a real tile ({_flex_failed}): "
                      "switching to block-sparse SDPA for the rest of this session.", flush=True)
        selection = nabla_block_selection(q, k, sparse_params["sta_mask"], sparse_params["threshold"])
        hidden_states = block_sparse_attention(q, k, v, selection).transpose(1, 2)
        return attn.out_layer(hidden_states.flatten(2, 3))


def install_processor(transformer: torch.nn.Module, processor_cls) -> int:
    swapped = 0
    for module in transformer.modules():
        if isinstance(module, k6sr.Kandinsky6SRAttention):
            module.processor = processor_cls()
            swapped += 1
    return swapped
