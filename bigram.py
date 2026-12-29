import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def load_data(path="input.txt"):
    inputs = open(path, encoding="utf-8").read()
    stoi, itos = build_vocab(inputs)

    data = torch.tensor([stoi[w] for w in inputs])
    n = int(0.9 * len(data)) 
    
    return data[:n], data[n:], stoi, itos

def encode(s ,stoi): return [stoi[w] for w in s]

def decode(ids, itos):

    s = [itos[w] for w in ids]
    s = "".join(s)

    return s 

def get_batch(data, block_size, batch_size , g=None):
    ix = torch.randint(0, len(data) - block_size, (batch_size, ), generator=g)
    
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix] )
                    
    return x, y

def build_vocab (words):
    s = set()
    
    ind = 0
    stoi,itos = {},{}

    for word in words:
        for letter in word:
            s.add(letter)
            
    s = sorted(s) 
    for letter in s:
        stoi[letter] = ind 
        itos[ind] = letter
        ind += 1
    return stoi, itos

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)      # 就是 makemore 的 W

    def forward(self, idx, targets=None):
        logits = self.table(idx)                               # (B, T) -> (B, T, C)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


def fit(model, data, block_size, batch_size, steps, lr, seed=0):
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        x, y = get_batch(data, block_size, batch_size, g)
        _, loss = model(x.to(dev), y.to(dev))                  # 1. forward
        opt.zero_grad()                                        # 2. 清零
        loss.backward()                                        # 3. backward
        opt.step()                                             # 4. 更新
        losses.append(loss.item())
    return losses


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size=32, iters=200, seed=0):
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, block_size, batch_size, g)
        _, loss = model(x.to(dev), y.to(dev))
        total += loss.item()
    model.train()
    return total / iters


@torch.no_grad()
def generate(model, idx, n, block_size, g=None):
    for _ in range(n):
        logits, _ = model(idx[:, -block_size:])                # 最多喂最后 block_size 个
        p = F.softmax(logits[:, -1], dim=-1)                   # 只要最后一个位置，(B, C)
        nxt = torch.multinomial(p, 1, generator=g)             # 按概率抽一个，(B, 1)
        idx = torch.cat([idx, nxt], dim=1)                     # 接到后面
    return idx


if __name__ == "__main__":
    train, val, stoi, itos = load_data()
    torch.manual_seed(13387)
    model = BigramLanguageModel(len(stoi))
    losses = fit(model, train, 8, 32, 5000, 1e-2)
    print("bigram val", estimate_loss(model, val, 8))
    start = torch.zeros((1, 1), dtype=torch.long)              # 从换行符开始
    print(decode(generate(model, start, 300, 8)[0].tolist(), itos))

    import matplotlib.pyplot as plt
    smooth = [sum(losses[i:i+100]) / 100 for i in range(0, 5000, 100)]
    plt.plot(losses, alpha=0.3)
    plt.plot(range(0, 5000, 100), smooth)
    plt.xlabel("step"); plt.ylabel("loss")
    plt.savefig("loss_bigram.png")