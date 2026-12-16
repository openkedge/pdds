"""Optional Fused Triton Dequantization Kernel for PackedCASTQuantCache (CUDA).

Eliminates intermediate PyTorch uint8 shift/stack/fp32-broadcast allocations during
group-32 bit-unpacking for 2-bit, 4-bit, and 8-bit packed K (axis=0, transposed) and
V (axis=1) tensors. Automatically falls back to `unpack_tensor_gpu` when Triton or
CUDA is unavailable (e.g., CPU or Apple MPS).
"""

from __future__ import annotations

import torch

from .packed_cache import GPUPackedTensor, unpack_tensor_gpu

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _unpack_group32_kernel(
        packed_ptr,
        scales_ptr,
        zeros_ptr,
        out_ptr,
        n_rows,
        orig_cols,
        packed_stride_r,
        scale_stride_r,
        out_stride_l,
        out_stride_d,
        BITS: tl.constexpr,
        AXIS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        mask = cols < orig_cols

        vals_per_byte: tl.constexpr = 8 // BITS
        bit_mask: tl.constexpr = (1 << BITS) - 1
        byte_idx = cols // vals_per_byte
        shift = (cols % vals_per_byte) * BITS

        p = tl.load(packed_ptr + row * packed_stride_r + byte_idx, mask=mask, other=0).to(tl.int32)
        q = ((p >> shift) & bit_mask).to(tl.float32)

        grp_idx = cols // GROUP_SIZE
        sc = tl.load(scales_ptr + row * scale_stride_r + grp_idx, mask=mask, other=0.0).to(tl.float32)
        zp = tl.load(zeros_ptr + row * scale_stride_r + grp_idx, mask=mask, other=0.0).to(tl.float32)
        val = (zp + q * sc).to(out_ptr.dtype.element_ty)

        if AXIS == 0:
            # Output shape is [orig_cols (L), n_rows (D)] -> transposed write
            tl.store(out_ptr + cols * out_stride_l + row * out_stride_d, val, mask=mask)
        else:
            # Output shape is [n_rows (L), orig_cols (D)]
            tl.store(out_ptr + row * out_stride_l + cols * out_stride_d, val, mask=mask)


def triton_unpack_tensor(
    pkt: GPUPackedTensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack `GPUPackedTensor` using fused Triton kernel on CUDA, or PyTorch fallback."""
    if not (HAS_TRITON and pkt.packed_codes.is_cuda):
        return unpack_tensor_gpu(pkt, out_dtype=out_dtype)

    L, D = pkt.orig_shape
    n_rows = D if pkt.axis == 0 else L
    orig_cols = L if pkt.axis == 0 else D
    out = torch.empty((L, D), dtype=out_dtype, device=pkt.packed_codes.device)

    BLOCK_COLS = 128
    grid = (n_rows, (orig_cols + BLOCK_COLS - 1) // BLOCK_COLS)
    _unpack_group32_kernel[grid](
        pkt.packed_codes,
        pkt.scales,
        pkt.zeros,
        out,
        n_rows,
        orig_cols,
        pkt.packed_codes.stride(0),
        pkt.scales.stride(0),
        out.stride(0),
        out.stride(1),
        BITS=pkt.bits,
        AXIS=pkt.axis,
        GROUP_SIZE=pkt.group_size,
        BLOCK_COLS=BLOCK_COLS,
    )
    return out
