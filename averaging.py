import torch
import torch.nn.functional as F

def avg_loop(x):
    B, T, C = x.shape
    out = torch.zeros(B, T, C)
    for b in range(B):
        for t in range(T):
            out[b, t] = x[b,:t+1].mean(0)
    return out

    
def avg_tril(x):
    B, T, C = x.shape
    w = torch.tril(torch.ones(T, T))        # 左下角是 1，右上角是 0
    w = w / w.sum(1, keepdim=True)          # 每行除以自己的和
    return w @ x                            # (T, T) @ (B, T, C) -> (B, T, C)

def avg_softmax(x):
    B, T, C = x.shape
    tril = torch.tril(torch.ones(T, T))
    w = tril.masked_fill(tril == 0, float("-inf"))
    w = F.softmax(w, dim=-1)

    return w @ x