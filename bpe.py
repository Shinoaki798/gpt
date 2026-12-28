def count_pairs(ids):	    #train 里，每合并一次之前	数每一对相邻的编号出现几次，返回字典，键是元组	[1, 2, 1, 2, 3] 得到 {(1, 2): 2, (2, 1): 1, (2, 3): 1}
    d = {}
    for a,b in zip(ids, ids[1:]):
        d[a,b] = d.get((a,b), 0) + 1
        
    return d
def merge(ids, pair, new_id):#train 和 encode 里，每合并一次	从左到右把 pair 换成 new_id，返回新列表，不改原来的	merge([1, 1, 1], (1, 1), 9) 是 [9, 1]
    new = []
    i = 0
    while i < len(ids)  - 1:
        if (ids[i],ids[i+1]) == pair:
            new.append(new_id)
            i += 2
        else:
            new.append(ids[i])
            i += 1

    if i == len(ids) - 1:
        new.append(ids[i]) 
    return new

def train(text, num_merges):	#拿到训练文本以后，一次	重复“数、取最多的、合并”，返回合并表	train("low lower lowest", 3) 就是上面那张表
    ids = list(text.encode("utf-8"))    # "low" → [108, 111, 119]
    merges = {}
    for i in range (num_merges):
        d = count_pairs(ids)
        if not d: break

        maxkey = max(d, key=d.get)
        key = i + 256
        ids = merge(ids, maxkey, key)
        merges[maxkey] = key
    return merges

def encode(text, merges):	#文字喂给模型之前	文字变字节，再按表的顺序逐条合并，返回编号列表	encode("slow", merges) 是 [115, 257]
    ids = list(text.encode("utf-8"))
    for rule in merges:
        ids = merge(ids, rule, merges[rule])
    return ids

def decode(ids, merges):
    vocab = {}
    for i in range(256):
        vocab[i] = bytes([i])                  # 0 到 255 就是字节自己
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]    # 新编号 = 两半的字节接起来

    out = b""
    for i in ids:
        out += vocab[i]                        # 查表，一段一段拼
    return out.decode("utf-8", errors="replace")

if __name__ == "__main__":
    text = open("input.txt", encoding="utf-8").read()[:100000]
    merges = train(text, 200)
    ids = encode(text, merges)
    print(len(text), len(ids))                                  # 100000 50923
    print([decode([256 + i], merges) for i in range(10)])       # 最先合成的 10 块
    print(decode(ids, merges) == text)                          # True