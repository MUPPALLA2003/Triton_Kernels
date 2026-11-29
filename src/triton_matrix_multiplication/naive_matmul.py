import torch
import triton
import triton.language as tl

@triton.jit
def naive_matmul_kernel(A_ptr,B_ptr,C_ptr,M,N,K,stride_am,stride_ak,stride_bk,stride_bn,stride_cm,stride_cn):

    pid = tl.program_id(axis=0)
    row = pid // N
    col = pid % N

    for k in range(K):

        a_val = tl.load(A_ptr + row * stride_am + k * stride_ak)
        b_val = tl.load(B_ptr + k * stride_bk + col * stride_bn)
        accum += a_val * b_val

    tl.store(C_ptr+ row * stride_cm + col * stride_cn,accum)


class NaiveMatMul:

    def naive_matmul_wrapper(self,a:torch.Tensor,b:torch.Tensor) -> torch.Tensor:

        M,K = a.shape
        K2,N = b.shape

        assert K == K2, "Inner dimensions must match for matmul"

        C = torch.zeros((M,N),device = a.device,dtype = a.dtype)
        grid = (M*N,) 
        naive_matmul_kernel[grid](a,b,C,M,N,K,a.stride(0),a.stride(1),b.stride(0),b.stride(1),C.stride(0),C.stride(1))

        return C    