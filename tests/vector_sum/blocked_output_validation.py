import pytest
import torch
from src.triton_addition.blocked_vector_sum import BlockedVectorSum

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),reason="needs CUDA")

SIZES = [2**20,2**24,2**26,2**24 + 3]
BLOCK_SIZES = [128,1024]

@pytest.mark.parametrize("n",SIZES)
@pytest.mark.parametrize("block_size",BLOCK_SIZES)
def test_blocked_vector_sum(n,block_size):
    
    a = torch.randn(n,device="cuda")
    b = torch.randn(n,device="cuda")
    out = BlockedVectorSum().blocked_vector_sum_wrapper(a,b,block_size)
    torch.testing.assert_close(out,a + b)