# ids
# token embedding + position embedding -> x
# f(X) = layernorm(X) -> multihead attention 
#           attention: q dot k / sqrt len(d-1) -> tril mask -> softmax -> @ V
# x' = x + f(x)
# y = layernorm(x')
# FFN 384 1536 384
#  x' + y
# layernorm
# logits
#





import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import bpe 
from bigram import *

N =  6 #num of head
T =  256 # block size, context length
B =  64 #batch size

d = torch.load("bpe.pt") 
train, val, merges,  = d["train"], d["val"], d["merges"]
vocab_size = 256 + len(merges)   

class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)     
        # sin/cos  blocks  LayerNorm  output layer

        # for t in range(block_size):
        #     for c in range(n_embd):
        #         if c % 2 == 0:
        #             self.pos_emb[t,c]= math.sin(t / 10000 ** (c / n_embd))
        #         else:
        #             self.pos_emb[t,c] = math.cos(t / 10000 ** (c / n_embd))
        t = torch.arange(block_size).unsqueeze(1)    # 0,1,2
        c = torch.arange(0, n_embd, 2)               # 0,2,4
        angle = t / 10000 ** (c / n_embd)            # broadcasting

        pe = torch.zeros(block_size, n_embd)
        pe[:, 0::2] = torch.sin(angle)             
        pe[:, 1::2] = torch.cos(angle)               
        self.register_buffer("pos_emb", pe)
        self.drop = nn.Dropout(dropout) 
        #layernorm
        self.LN = nn.LayerNorm(n_embd)

        #output
        self.output = nn.Linear(n_embd, vocab_size)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)])

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.tok_emb(idx)          # (B, T, n_embd)
        x = self.drop(tok + self.pos_emb[:T])       # (T, n_embd)

        output = self.blocks(x)
        output = self.LN(output)
        logits = self.output(output)               # (B, T, 512)

        if targets is None:
            return logits, None                    # 
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
            return logits, loss


class AttentionHead(nn.Module):
    def __init__(self, n_embd, block_size, head_size, dropout=0.0):
        super().__init__()
        self.q = nn.Linear(n_embd, head_size, bias=False)
        self.k = nn.Linear(n_embd, head_size, bias=False)
        self.v = nn.Linear(n_embd, head_size, bias=False)
        self.drop = nn.Dropout(dropout) 
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x)        
        k = self.k(x)         
        v = self.v(x)        
            
        score = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5
        score = score.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        score = F.softmax(score, -1)
        head = score @ v
        return self.drop(head)

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__() 
        self.heads = nn.ModuleList([AttentionHead(n_embd, block_size, n_embd // n_head, dropout) for _ in range(n_head)])
        self.drop = nn.Dropout(dropout) 
        # combine
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):

        out = []
        for head in self.heads:
            out.append(head(x))
        out = self.proj(torch.cat(out, dim=-1))
        return self.drop(out)

class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.up  = nn.Linear(n_embd, 4 * n_embd)
        self.relu = nn.ReLU()
        self.down = nn.Linear(4 * n_embd, n_embd)
        self.drop = nn.Dropout(dropout) 

    def forward(self, x):
        up = self.up(x)
        relu = self.relu(up)
        down = self.down(relu)

        return self.drop(down)
        

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        self.LN1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.LN2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, dropout)
        

    def forward(self, x):
        temp = self.attn(self.LN1(x))
        temp += x

        out = self.ffn(self.LN2(temp))
        out += temp
        return out
# h = AttentionHead(3, 4, 5)        
# x = torch.randn(5, 4, 3)           
# print(h(x))

# m = GPT(512, 32, 4, 3, 8)
# x = torch.randint(0, 512, (32, 8))
# y = torch.randint(0, 512, (32, 8))
# logits, loss = m(x, y)
# print(logits.shape, loss.item(), sum(p.numel() for p in m.parameters()))

if __name__ == "__main__":
    import time
    torch.manual_seed(54188)
    model = GPT(vocab_size, 384, 6, 6, T, dropout=0.2).to("cuda")
    best = 99

    for k in range(12):                                   # 12  250 
        t0 = time.time()
        fit(model, train, T, B, 250, 3e-4, seed=k)
        tr = estimate_loss(model, train, T, B, 50)
        va = estimate_loss(model, val, T, B, 50)

        print((k + 1) * 250, "步  train", round(tr, 3), " val", round(va, 3),
              " 每字符", round(va / d["cpt"], 3), f" {time.time() - t0:.0f} 秒", flush=True)
        
        if va < best:                                     # val 
            best = va
            torch.save(model.state_dict(), "gpt_bpe.pt")

    model.load_state_dict(torch.load("gpt_bpe.pt"))       # 读回最好的那次
    idx = torch.tensor([bpe.encode("ROMEO:", merges)]).to("cuda")
    model.eval() 
    out = generate(model, idx, 300, T)
    print(bpe.decode(out[0].tolist(), merges).replace("\ufffd", "?"))