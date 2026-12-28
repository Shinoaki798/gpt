"""第 4 课的测试：多头、前馈、Block、GPT。 运行：uv run pytest test_gpt4.py -q"""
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
torch.set_num_threads(1)      # 测试里的模型很小，单线程反而快
MHA, FF, Block, GPT = _拿("gpt", "MultiHeadAttention", "FeedForward", "Block", "GPT")
fit, generate = _拿("gpt", "fit", "generate")
n = lambda m: sum(p.numel() for p in m.parameters())


def test_多头():
    m = MHA(32, 4, 8)
    assert _跑(m, torch.randn(2, 8, 32)).shape == (2, 8, 32)
    assert n(m) == 3 * 32 * 32 + 32 * 32 + 32, "4 个 Head(32, 8) 用 ModuleList 装，再加一个带 bias 的输出投影"


def test_前馈():
    m = FF(32)
    assert n(m) == (32 * 128 + 128) + (128 * 32 + 32), "放大到 4 倍，再缩回来"
    x = torch.randn(2, 8, 32)
    y = _跑(m, x)
    x2 = x.clone(); x2[:, 3] = 0
    assert torch.allclose(_跑(m, x2)[:, 4:], y[:, 4:]), "前馈层各个位置互不影响"


def test_Block的残差():
    b = Block(32, 4, 8)
    x = torch.randn(2, 8, 32)
    for p in b.parameters():
        torch.nn.init.zeros_(p)
    assert torch.allclose(_跑(b, x), x), "子层输出全是 0 时，Block 应该原样返回 x"


def test_Block有两个LayerNorm():
    b = Block(32, 4, 8)
    assert sum(isinstance(m, torch.nn.LayerNorm) for m in b.modules()) == 2
    import gpt
    seen = []
    for m in b.modules():
        if isinstance(m, (gpt.MultiHeadAttention, gpt.FeedForward)):
            m.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))   # 偷看送进子层的东西
    _跑(b, torch.randn(2, 8, 32) * 50 + 7)
    assert len(seen) == 2, "一个多头、一个前馈，各调用一次"
    for z in seen:
        assert z.mean(-1).abs().max() < 1e-3 and (z.std(-1) - 1).abs().max() < 0.1, "pre-norm：先过 LayerNorm 再进子层"


def test_GPT的参数量():
    assert n(GPT(65, 32, 4, 3, 8)) == 42369
    assert n(GPT(65, 384, 6, 6, 256)) == 10788929, "放大版的配置"


def test_GPT的形状和初始loss():
    torch.manual_seed(0)
    m = GPT(65, 32, 4, 3, 8)
    x = torch.randint(0, 65, (4, 8))
    logits, loss = _跑(m, x, x)
    assert logits.shape == (4, 8, 65) and loss.item() == pytest.approx(math.log(65), abs=0.7)
    assert _跑(m, x)[1] is None


def test_整个模型看不到未来():
    torch.manual_seed(0)
    m = GPT(65, 32, 4, 3, 8).eval()
    x = torch.randint(0, 65, (1, 8))
    x2 = x.clone(); x2[0, 5:] = (x[0, 5:] + 1) % 65
    assert torch.allclose(_跑(m, x)[0][:, :5], _跑(m, x2)[0][:, :5], atol=1e-5)


def test_dropout只在训练时生效():
    m, x = GPT(65, 32, 4, 2, 8, dropout=0.5), torch.randint(0, 65, (1, 8))
    assert not torch.allclose(_跑(m, x)[0], _跑(m, x)[0]), "dropout 没接上"
    m.eval()
    assert torch.allclose(_跑(m, x)[0], _跑(m, x)[0])


def test_能学会看上文才知道的规律():
    torch.manual_seed(0)
    data = torch.tensor([0, 1, 0, 2]).repeat(500)     # 0 后面是 1 还是 2，要看再前一个
    m = GPT(3, 16, 2, 1, 8)
    assert fit(m, data, 8, 16, 300, 3e-3)[-1] < 0.25, "bigram 最好也只能到 0.35"
