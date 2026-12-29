import time, torch
import bpe

text = open("input.txt", encoding="utf-8").read()
n = int(0.9 * len(text))                       # 0.9
t = time.time()

merges = bpe.train(text[:100000], 256)         # merge table
train_ids = bpe.encode(text[:n], merges)
val_ids = bpe.encode(text[n:], merges)

torch.save({"merges": merges,
            "train": torch.tensor(train_ids),
            "val": torch.tensor(val_ids),
            "cpt": (len(text) - n) / len(val_ids)}, "bpe.pt")

print(256 + len(merges), len(train_ids), len(val_ids))
print(round(time.time() - t), "秒")