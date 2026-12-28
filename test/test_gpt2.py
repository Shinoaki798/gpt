"""第 2 课的测试：bigram 基线和三种加权平均。 运行：uv run pytest test_gpt2.py -q"""
import pytest
import torch


def _拿(模块名, *名字):
    """用到哪个才去找哪个：没写的只让用到它的测试失败，别的照样能跑。"""
    import importlib
    def 包(名):
        def f(*a, **k):
            模块 = importlib.import_module(模块名)
            if not hasattr(模块, 名):
                pytest.fail(f"{模块名}.py 里还没有 {名}", pytrace=False)
            r = getattr(模块, 名)(*a, **k)
            if r is None:
                pytest.fail(f"{名} 返回了 None：是不是忘了 return", pytrace=False)
            return r
        return f
    return [包(n) for n in 名字]


def _跑(m, *a):
    r = m(*a)
    if r is None:
        pytest.fail(f"{type(m).__name__} 的 forward 返回了 None：是不是忘了 return", pytrace=False)
    return r


import math
Bigram, generate, estimate_loss, fit = _拿("gpt", "BigramLanguageModel", "generate", "estimate_loss", "fit")
avgs = _拿("averaging", "avg_loop", "avg_tril", "avg_softmax")
DATA = torch.arange(5).repeat(400)          # 0 1 2 3 4 0 1 2 3 4 …，bigram 能完全学会


def test_bigram的形状():
    m = Bigram(65)
    assert sum(p.numel() for p in m.parameters()) == 65 * 65
    x = torch.randint(0, 65, (4, 8))
    logits, loss = _跑(m, x)
    assert logits.shape == (4, 8, 65) and loss is None, "不给 targets 时 loss 是 None"


def test_bigram的loss等于自己算的():
    m = Bigram(65)
    x, y = torch.randint(0, 65, (4, 8)), torch.randint(0, 65, (4, 8))
    logits, loss = _跑(m, x, y)
    lp = logits.log_softmax(-1)
    mine = -torch.stack([lp[b, t, y[b, t]] for b in range(4) for t in range(8)]).mean()
    assert loss.item() == pytest.approx(mine.item(), abs=1e-5)


def test_fit能学会():
    torch.manual_seed(0)
    m = Bigram(5)
    losses = fit(m, DATA, 8, 16, 300, 0.05)
    assert len(losses) == 300 and all(isinstance(v, float) for v in losses), "每步的 loss 用 .item() 记下来"
    assert losses[-1] < 0.1 < losses[0], "0 后面永远是 1，学 300 步 loss 应该接近 0"


def test_estimate_loss():
    torch.manual_seed(0)
    m = Bigram(5)
    v = estimate_loss(m, DATA, 8, iters=20)
    assert isinstance(v, float) and 0.5 < v < 5
    assert all(p.grad is None for p in m.parameters())
    assert m.training, "评估完要切回 train()"


def test_generate():
    torch.manual_seed(0)
    m = Bigram(5)
    fit(m, DATA, 8, 16, 300, 0.1)
    out = generate(m, torch.tensor([[0], [3]]), 9, 8)
    assert out.shape == (2, 10), "原来的 1 个加新生成的 9 个"
    assert out[0].tolist() == [0, 1, 2, 3, 4, 0, 1, 2, 3, 4] and out[1, :3].tolist() == [3, 4, 0]


def test_generate会裁掉太长的上文():
    seen = []
    class 假模型(torch.nn.Module):
        def forward(self, idx, targets=None):
            seen.append(idx.shape[1])
            return torch.zeros(*idx.shape, 5), None
    generate(假模型(), torch.zeros((1, 1), dtype=torch.long), 6, 3)
    assert seen == [1, 2, 3, 3, 3, 3], "每次最多喂最后 block_size 个"


@pytest.mark.parametrize("k", [0, 1, 2], ids=["avg_loop", "avg_tril", "avg_softmax"])
def test_三种平均(k):
    x = torch.randn(4, 8, 2, generator=torch.Generator().manual_seed(0))
    out = avgs[k](x)
    assert out.shape == x.shape
    assert torch.allclose(out[:, 0], x[:, 0]), "第 0 个位置只能看到自己"
    assert torch.allclose(out[1, 2], (x[1, 0] + x[1, 1] + x[1, 2]) / 3, atol=1e-6)
    assert torch.allclose(out[:, -1], x.mean(1), atol=1e-6)


def test_三种平均互相一致():
    x = torch.randn(3, 11, 6)
    a, b, c = (f(x) for f in avgs)
    assert torch.allclose(a, b, atol=1e-6) and torch.allclose(a, c, atol=1e-6)
