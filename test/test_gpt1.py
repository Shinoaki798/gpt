"""第 1 课的测试：数据。 运行：uv run pytest test_gpt1.py -q"""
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


load_data, encode, decode, get_batch = _拿("gpt", "load_data", "encode", "decode", "get_batch")


def test_小文件的划分和字符表(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello world, abcdefg", encoding="utf-8")      # 20 个字符
    train, val, stoi, itos = load_data(str(f))
    assert len(train) == 18 and len(val) == 2, "前 90% 是训练集，后 10% 是验证集"
    assert train.dtype == torch.int64
    assert sorted(stoi) == list(stoi) and list(stoi.values()) == list(range(len(stoi))), "字符要排序后从 0 编号"
    assert all(itos[i] == c for c, i in stoi.items())


def test_莎士比亚的数字对得上():
    train, val, stoi, _ = load_data()
    assert len(stoi) == 65
    assert (len(train), len(val)) == (1003854, 111540)


def test_encode_decode互为反函数():
    stoi = {"h": 0, "i": 1, "!": 2}
    assert encode("hi!", stoi) == [0, 1, 2]
    assert decode([1, 0, 2], {0: "h", 1: "i", 2: "!"}) == "ih!"


def test_get_batch的形状():
    x, y = get_batch(torch.arange(1000), 8, 4)
    assert x.shape == (4, 8) and y.shape == (4, 8), "都是 (batch_size, block_size)"


def test_y正好比x晚一位():
    x, y = get_batch(torch.arange(1000), 8, 4)      # 数据是 0,1,2,…，所以 y 应该处处等于 x + 1
    assert torch.equal(y, x + 1)
    assert torch.equal(x[:, 1:], x[:, :1] + torch.arange(1, 8)), "每一行是连续的一段"


def test_起点是随机的():
    x, _ = get_batch(torch.arange(100000), 8, 16)
    assert len(set(x[:, 0].tolist())) > 10


def test_最后一段也不会越界():
    seen = set()
    for _ in range(300):
        x, y = get_batch(torch.arange(12), 8, 4)
        assert y.shape == (4, 8)
        seen |= set(x[:, 0].tolist())
    assert seen == {0, 1, 2, 3}, "12 个 token、block_size 8：起点只能是 0 到 3，而且 3 要能取到"


def test_传入生成器可以复现():
    a = get_batch(torch.arange(1000), 8, 4, torch.Generator().manual_seed(1))[0]
    b = get_batch(torch.arange(1000), 8, 4, torch.Generator().manual_seed(1))[0]
    assert torch.equal(a, b), "把 g 传给 randint 的 generator="
