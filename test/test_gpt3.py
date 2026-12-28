"""第 3 课的测试：单头自注意力。 运行：uv run pytest test_gpt3.py -q"""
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
Head, OneHeadLM = _拿("gpt", "Head", "OneHeadLM")


def test_参数只有三个矩阵():
    h = Head(32, 16, 8)
    assert sum(p.numel() for p in h.parameters()) == 3 * 32 * 16, "q、k、v 三个 Linear，都不要 bias；tril 不是参数"
    assert "tril" in dict(h.named_buffers()), "tril 用 register_buffer 存"


def test_输出形状():
    assert _跑(Head(32, 16, 8), torch.randn(4, 8, 32)).shape == (4, 8, 16)
    assert _跑(Head(32, 16, 8), torch.randn(4, 5, 32)).shape == (4, 5, 16), "T 可以比 block_size 短"


def test_看不到未来():
    torch.manual_seed(0)
    h, x = Head(32, 16, 8), torch.randn(1, 8, 32)
    a = _跑(h, x)
    x2 = x.clone(); x2[:, 5:] = 100.0                # 改掉第 5 个以后的内容
    assert torch.allclose(a[:, :5], _跑(h, x2)[:, :5]), "前 5 个位置的输出不该变"
    assert not torch.allclose(a[:, 5:], _跑(h, x2)[:, 5:])


def test_和手算的公式一致():
    torch.manual_seed(1)
    h, x = Head(6, 4, 5), torch.randn(1, 5, 6)
    q, k, v = h.query(x)[0], h.key(x)[0], h.value(x)[0]
    for t in range(5):                               # 一个位置一个位置地慢慢算
        s = torch.stack([q[t] @ k[j] / math.sqrt(4) for j in range(t + 1)])
        want = (s.softmax(0)[:, None] * v[: t + 1]).sum(0)
        assert torch.allclose(_跑(h, x)[0, t], want, atol=1e-5), f"第 {t} 个位置对不上：查 √head_size、softmax 的维度"


def test_OneHeadLM():
    m = OneHeadLM(65, 32, 8)
    assert sum(p.numel() for p in m.parameters()) == 7553, "token 表、位置表、Head(32, 32)、lm_head"
    x = torch.randint(0, 65, (4, 8))
    logits, loss = _跑(m, x, x)
    assert logits.shape == (4, 8, 65) and loss.item() == pytest.approx(math.log(65), abs=0.7)
    assert _跑(m, x[:, :3])[0].shape == (4, 3, 65), "短的输入也要能跑，generate 会用到"


def test_位置嵌入真的加上了():
    torch.manual_seed(0)
    logits, _ = _跑(OneHeadLM(65, 32, 8), torch.full((1, 8), 7))
    assert not torch.allclose(logits[0, 0], logits[0, 7]), "8 个一样的字，不同位置的输出应该不同"
