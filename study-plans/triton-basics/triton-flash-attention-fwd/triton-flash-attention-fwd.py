import torch
import triton
import triton.language as tl


@triton.jit
def flash_attention_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, out_ptr,
    M, N, D, scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    base_offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)
    
    mask_m = offs_m < M
    mask_d = offs_d < D

    q = tl.load(Q_ptr + offs_m[:, None] * D + offs_d[None, :], mask_m[:, None] & mask_d[None, :], 0.0)
    
    m_i = tl.full((BLOCK_M,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    o_i = tl.zeros((BLOCK_M, BLOCK_DMODEL), dtype=tl.float32)

    for start_n in range(0, N, BLOCK_N):
        offs_n = start_n + base_offs_n
        mask_n = offs_n < N

        k = tl.load(K_ptr + offs_n[:, None] * D + offs_d[None, :], mask_n[:, None] & mask_d[None, :], 0.0)
        v = tl.load(V_ptr + offs_n[:, None] * D + offs_d[None, :], mask_n[:, None] & mask_d[None, :], 0.0)

        s = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        s = tl.where(mask_n[None, :], s, -1.0e30)
        
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        e = tl.exp(s - m_new[:, None])
        
        l_i = l_i * alpha + tl.sum(e, axis=1)
        m_i = m_new
        o_i = o_i * alpha[:, None] + tl.sum(e[:, :, None] * v[None, :, :], axis=1)
        
    o_i = o_i / l_i[:, None]
    tl.store(out_ptr + offs_m[:, None] * D + offs_d[None, :], o_i, mask_m[:, None] & mask_d[None, :])

def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the FlashAttention forward kernel: out = softmax(Q K^T / sqrt(D)) V."""
    M, D = Q.shape
    N = K.shape[0]
    scale = 1.0 / (D ** 0.5)
    BLOCK_M = 16
    BLOCK_N = 16
    BLOCK_DMODEL = 1
    while BLOCK_DMODEL < D:
        BLOCK_DMODEL *= 2
    grid = ((N + BLOCK_M - 1) // BLOCK_M,)
    flash_attention_fwd_kernel[grid](
        Q, K, V, out,
        M, N, D, scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=BLOCK_DMODEL,
    )