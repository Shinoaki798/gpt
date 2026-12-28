"""BPE 的测试。 放在 gpt 文件夹里，和 bpe.py、input.txt 同一层。运行：uv run pytest test_bpe.py -q"""
import pytest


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


count_pairs, merge, train, encode, decode = _拿("bpe", "count_pairs", "merge", "train", "encode", "decode")

句子 = "low lower lowest"
三次 = {(108, 111): 256, (256, 119): 257, (32, 257): 258}


def test_数相邻的对():
    assert count_pairs([1, 2, 1, 2, 3]) == {(1, 2): 2, (2, 1): 1, (2, 3): 1}


def test_只有一个编号时没有对():
    assert count_pairs([7]) == {}


def test_合并一对():
    assert merge([1, 2, 1, 2, 3], (1, 2), 9) == [9, 9, 3]


def test_合并不能重叠():
    assert merge([1, 1, 1], (1, 1), 9) == [9, 1], "前两个合成 9 以后要跳过两格"


def test_最后一个编号不能丢也不能越界():
    assert merge([5, 1], (1, 2), 9) == [5, 1]


def test_merge不改原来的列表():
    ids = [1, 2, 3]
    merge(ids, (1, 2), 9)
    assert ids == [1, 2, 3], "返回新列表，别改传进来的那个"


def test_训练三次():
    assert train(句子, 3) == 三次


def test_没有可合并的就提前停():
    assert train("ab", 10) == {(97, 98): 256}


def test_encode():
    assert encode(句子, 三次) == [257, 258, 101, 114, 258, 101, 115, 116]


def test_没见过的词也能切():
    assert encode("slow", 三次) == [115, 257]


def test_decode能变回来():
    assert decode([257, 258, 101, 114], 三次) == "low lower"


def test_中文也能变回来():
    m = train("今天天气好，明天天气也好", 5)
    assert decode(encode("天气好", m), m) == "天气好", "先把所有字节拼完，最后才一次 decode"


def test_莎士比亚():
    text = open("input.txt", encoding="utf-8").read()[:50000]
    m = train(text, 50)
    assert len(m) == 50
    ids = encode(text, m)
    assert decode(ids, m) == text
    assert len(ids) < 0.75 * len(text), "合并 50 次以后，块数应该明显变少"