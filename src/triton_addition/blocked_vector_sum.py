import torch
import triton
import triton.language as tl

@triton.jit
def blocked_vector_sum_kernel(a_ptr,b_ptr,out_ptr,block_size:tl.constexpr,n_elements:int):

    pid = tl.program_id(axis = 0)
    offsets = pid * block_size + tl.arange(0,block_size)
    mask = (offsets < n_elements)
    a = tl.load(a_ptr + offsets,mask=mask)
    b = tl.load(b_ptr + offsets,mask=mask)
    output = a + b
    tl.store(out_ptr + offsets,output,mask=mask)

class BlockedVectorSum:

    def blocked_vector_sum_wrapper(self,a:torch.Tensor,b:torch.Tensor,block_size:int):

        output = torch.empty_like(a)
        n_elements = len(a)
        grid = (triton.cdiv(n_elements,block_size),)
        blocked_vector_sum_kernel[grid](a,b,output,block_size,n_elements)

        return output  
    
