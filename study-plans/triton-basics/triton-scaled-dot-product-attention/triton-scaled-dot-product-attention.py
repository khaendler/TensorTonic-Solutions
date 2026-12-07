import torch
import triton
import triton.language as tl


@triton.jit
def matmul_qk_kernel(
    Q_ptr, K_ptr, S_ptr,
    N, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offset_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M) 
    offset_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offset_d = tl.arange(0, BLOCK_D)

    row_mask = offset_m < N
    col_mask = offset_n < N
    d_mask = offset_d < D

    q = tl.load(Q_ptr + offset_m[:, None] * D + offset_d[None, :], row_mask[:, None] & d_mask[None, :], 0.0)
    k = tl.load(K_ptr + offset_n[:, None] * D + offset_d[None, :], col_mask[:, None] & d_mask[None, :], 0.0)
    s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
    
    tl.store(S_ptr + offset_m[:, None] * N + offset_n[None, :], s, row_mask[:, None] & col_mask[None, :])


@triton.jit
def softmax_rows_kernel(
    S_ptr, N, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    s = tl.load(S_ptr + row * N + cols, mask, -float("inf"))
    s_max = tl.max(s, axis=0)
    e = tl.exp(s - s_max)
    e_sum = tl.sum(e, axis=0)
    tl.store(S_ptr + row * N + cols, e / e_sum, mask)


@triton.jit
def matmul_av_kernel(
    S_ptr, V_ptr, out_ptr,
    N, D,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offset_m = pid_m + BLOCK_M * tl.arange(0, BLOCK_M)
    offset_d = tl.arange(0, BLOCK_D)
    row_mask = offset_m < N
    d_mask = offset_d < D

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for i in range(0, N, BLOCK_N):
        offset_n = i + tl.arange(0, BLOCK_N)
        col_mask = offset_n < N
        s = tl.load(S_ptr + offset_m[:, None] * N + offset_n[None, :], row_mask[:, None] & col_mask[None, :], 0.0)
        v = tl.load(V_ptr + offset_n[:, None] * D + offset_d[None, :], col_mask[:, None] & d_mask[None, :], 0.0)
        acc += tl.sum(s[:, :, None] * v[None, :, :], axis=1)

    tl.store(out_ptr + offset_m[:, None] * D + offset_d[None, :], acc, row_mask[:, None] & d_mask[None, :])


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the three-stage attention: QK^T -> softmax -> @V."""
    N, D = Q.shape
    scale = 1.0 / (D ** 0.5)
    S = torch.empty((N, N), device=Q.device, dtype=torch.float32)

    BLOCK_M = 1
    BLOCK_N = 16
    BLOCK_D = 1
    while BLOCK_D < D:
        BLOCK_D *= 2
    BLOCK_N_PADDED = 1
    while BLOCK_N_PADDED < N:
        BLOCK_N_PADDED *= 2

    grid_qk = ((N + BLOCK_M - 1) // BLOCK_M, (N + BLOCK_N - 1) // BLOCK_N)
    matmul_qk_kernel[grid_qk](
        Q, K, S, N, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    softmax_rows_kernel[(N,)](S, N, BLOCK_N=BLOCK_N_PADDED)

    grid_av = ((N + BLOCK_M - 1) // BLOCK_M,)
    matmul_av_kernel[grid_av](
        S, V, out, N, D,
        BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N,
    )