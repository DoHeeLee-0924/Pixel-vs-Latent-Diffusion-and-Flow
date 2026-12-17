"""Inference-only workaround for this host's broken CUBLAS strided batch GEMM.

Use separate GEMMs with the same math. Install only in the preprocessing process,
never in generative training. CPU operations and 2D GPU GEMMs are unchanged.
"""
import torch

def install():
    original = torch.matmul
    def matmul(left, right, *, out=None):
        if left.is_cuda and right.is_cuda and left.ndim>=2 and right.ndim>=2 and max(left.ndim,right.ndim)>2:
            batch=torch.broadcast_shapes(left.shape[:-2],right.shape[:-2])
            aa=left.expand(*batch,*left.shape[-2:]).reshape(-1,*left.shape[-2:])
            bb=right.expand(*batch,*right.shape[-2:]).reshape(-1,*right.shape[-2:])
            value=torch.stack([torch.mm(a,b) for a,b in zip(aa,bb)]).reshape(*batch,left.shape[-2],right.shape[-1])
            if out is not None:out.copy_(value);return out
            return value
        return original(left,right,out=out)
    torch.matmul=matmul
    torch.Tensor.__matmul__=matmul
    original_einsum=torch.einsum
    def einsum(equation,*operands):
        if equation in ('bhwc,hkc->bhwk','bhwc,wkc->bhwk') and operands[0].is_cuda:
            x,r=operands; b,h,w,c=x.shape
            if equation=='bhwc,hkc->bhwk':
                return torch.stack([torch.mm(x[:,i].reshape(b*w,c),r[i].T).reshape(b,w,-1) for i in range(h)],dim=1)
            return torch.stack([torch.mm(x[:,:,i].reshape(b*h,c),r[i].T).reshape(b,h,-1) for i in range(w)],dim=2)
        return original_einsum(equation,*operands)
    torch.einsum=einsum
