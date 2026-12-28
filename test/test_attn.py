"""第 6 课限时重写的测试。 运行：uv run pytest test_attn.py -q"""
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


Attn, = _拿("attn", "CausalSelfAttention")


def test_形状和参数量():
    m = Attn(32, 4)
    assert _跑(m, torch.randn(2, 10, 32)).shape == (2, 10, 32)
    assert sum(p.numel() for p in m.parameters()) == 4 * 32 * 32, "q、k、v、输出投影，都不要 bias"


def test_看不到未来():
    torch.manual_seed(0)
    m, x = Attn(32, 4), torch.randn(1, 10, 32)
    x2 = x.clone(); x2[:, 6:] = 9.0
    assert torch.allclose(_跑(m, x)[:, :6], _跑(m, x2)[:, :6], atol=1e-6)


def test_第0个位置只看自己():
    torch.manual_seed(0)
    m, x = Attn(32, 4), torch.randn(1, 10, 32)
    assert torch.allclose(_跑(m, x)[:, :1], _跑(m, x[:, :1]), atol=1e-6)


def test_头的切法不会把位置和维度搅在一起():
    torch.manual_seed(0)
    m, x = Attn(32, 4), torch.randn(3, 10, 32)
    y = _跑(m, x)
    assert torch.allclose(_跑(m, x[1:2]), y[1:2], atol=1e-6), "每个样本单独算和一起算应该一样"
    # 输入 0 和其他位置交换第 1、2 个：最后一个位置看到的是同一堆东西，输出不变
    p = x[:, [1, 0] + list(range(2, 10))]
    assert torch.allclose(_跑(m, p)[:, -1], y[:, -1], atol=1e-5), "reshape 之前忘了 transpose，时间和头就混了"


def test_和PyTorch的官方实现一致():
    torch.manual_seed(0)
    m, x = Attn(32, 4), torch.randn(2, 6, 32)
    切 = lambda t: torch.stack(t.chunk(4, dim=-1), 1)          # (B, T, 32) → (B, 4, T, 8)
    want = torch.nn.functional.scaled_dot_product_attention(切(m.q(x)), 切(m.k(x)), 切(m.v(x)), is_causal=True)
    want = m.proj(torch.cat(want.unbind(1), -1))
    assert torch.allclose(_跑(m, x), want, atol=1e-5), "形状都对但数不对：查 √head_size、softmax 的维度"
