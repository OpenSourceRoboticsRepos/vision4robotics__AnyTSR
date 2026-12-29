"""Pure-PyTorch stand-in for mamba_ssm.ops.selective_scan_interface (inference only).

Same recurrence as selective_scan_ref of mamba-ssm 1.0.1, for the one call form that
AnyTSR uses (B and C of shape B,G,N,L, real A), but computed in chunks along the
sequence, so that memory does not grow with length x state size.
Used when no GPU is available; docker/evaluate.py checks it against the CUDA kernel.
"""
import torch
import torch.nn.functional as F

CHUNK = 2048


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    if B.dim() != 4 or C.dim() != 4 or A.is_complex():
        raise NotImplementedError("only the call form used by AnyTSR is supported")
    dtype_in = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, length = u.shape
    groups, n_state = B.shape[1], B.shape[2]
    per = dim // groups
    A = A.float().view(1, groups, per, n_state)
    x = A.new_zeros((batch, groups, per, n_state))
    out = u.new_empty((batch, dim, length))
    for s in range(0, length, CHUNK):
        e = min(s + CHUNK, length)
        # time first, so that each step is a plain view
        d = delta[..., s:e].reshape(batch, groups, per, -1).permute(3, 0, 1, 2).unsqueeze(-1)
        uu = u[..., s:e].reshape(batch, groups, per, -1).permute(3, 0, 1, 2).unsqueeze(-1)
        b = B[..., s:e].float().permute(3, 0, 1, 2).unsqueeze(3)
        c = C[..., s:e].float().permute(3, 0, 1, 2).unsqueeze(3)
        decay = torch.exp(d * A)
        drive = d * uu * b
        states = torch.empty_like(drive)
        for i in range(e - s):
            x = torch.addcmul(drive[i], decay[i], x)
            states[i] = x
        out[..., s:e] = (states * c).sum(-1).permute(1, 2, 3, 0).reshape(batch, dim, -1)
    if D is not None:
        out = out + u * D.float().view(1, -1, 1)
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return (out, x.reshape(batch, dim, n_state)) if return_last_state else out


selective_scan_fn = selective_scan_ref
