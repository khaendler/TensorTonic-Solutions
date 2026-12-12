import torch
import triton
import triton.language as tl


@triton.jit
def online_softmax_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK_SIZE)

    m = -1.0e30
    l = 0.0
    
    for start in range(0, N, BLOCK_SIZE):
        cols = start + lane
        mask = cols < N
        chunk = tl.load(x_ptr + pid * N + cols, mask, -1.0e30)
        
        chunk_max = tl.max(chunk, axis=0)
        m_new = tl.maximum(m, chunk_max)
        l = l * tl.exp(m - m_new) + tl.sum(tl.exp(chunk - m_new), axis=0)
        m = m_new

    for start in range(0, N, BLOCK_SIZE):
        cols = start + lane
        mask = cols < N
        chunk = tl.load(x_ptr + pid * N + cols, mask, -1.0e30)
        
        y = tl.exp(chunk - m) / l
        tl.store(out_ptr + pid * N + cols, y, mask)
    

def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch the online softmax kernel row-wise."""
    M, N = x.shape
    BLOCK_SIZE = 1024
    grid = (M,)
    online_softmax_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)