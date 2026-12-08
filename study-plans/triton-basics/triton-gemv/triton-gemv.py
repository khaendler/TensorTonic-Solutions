import torch
import triton
import triton.language as tl


@triton.jit
def gemv_kernel(
    a_ptr, x_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    row_offset = row * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offset = tl.arange(0, BLOCK_N)
    row_mask = row_offset < M
    
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for i in range(0, N, BLOCK_N):
        col_offset = i + n_offset
        col_mask = col_offset < N

        a_ptrs = row_offset[:, None] * stride_am + col_offset[None, :] * stride_an
        a = tl.load(a_ptr + a_ptrs, row_mask[:, None] & col_mask[None, :], 0.0)
        x = tl.load(x_ptr + col_offset, col_mask, 0.0)

        acc += tl.sum(a * x[None, :], axis=1)

    tl.store(out_ptr + row_offset, acc, row_mask)

def solve(A: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch gemv_kernel: out = A @ x."""
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 64
    grid = (triton.cdiv(M, BLOCK_M),)
    gemv_kernel[grid](
        A, x, out,
        M, N,
        A.stride(0), A.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )