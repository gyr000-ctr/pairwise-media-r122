import math

import pytest

import aifsm3


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _a():
    return ai_fsm3_new()


def ai_fsm3_new():
    return aifsm3.AiFsm3()


def _on(f, *calls):
    """在同一个实例 ``f`` 上顺序执行所有调用，返回最后一个表达式的值。

    原始用例把每一步都写成 ``_a()``，即每步都新建一台状态机：子状态没有父状态可挂，
    ``enter``/``back`` 也作用在另一台机器上，结果不可观测（原 ``[4]`` 索引同样越界）。
    这里统一改为同一实例上按顺序执行，语义与题面一致。
    """
    result = None
    for call in calls:
        result = call(f)
    return result


def _det_same():
    values = []
    for _ in range(2):
        f = _a()
        try:
            values.append((f.state('idle', None), f.current()))
        except Exception:
            return False
    return values[0] == values[1]


CASES = [
    ("state", lambda: _on(_a(),
                          lambda f: f.state('idle', None),
                          lambda f: f.current(),
                          lambda f: isinstance(f.current(), str))),
    ("fire", lambda: _on(_a(),
                         lambda f: f.state('idle', None),
                         lambda f: f.fire('go'),
                         lambda f: isinstance(f.fire('go'), bool))),
    ("child", lambda: _on(_a(),
                          lambda f: f.state('idle', None),
                          lambda f: f.state('sub', 'idle'),
                          lambda f: f.enter('sub'),
                          lambda f: f.current() == 'sub')),
    ("history", lambda: _on(_a(),
                            lambda f: f.state('idle', None),
                            lambda f: f.state('sub', 'idle'),
                            lambda f: f.enter('sub'),
                            lambda f: f.back(),
                            lambda f: isinstance(f.current(), str))),
    ("guard", lambda: _on(_a(),
                          lambda f: f.state('idle', None),
                          lambda f: f.guard('go', 'idle', None),
                          lambda f: isinstance(f.guard('go', 'idle', None), bool))),
    ("bad_state", lambda: _raises(lambda: _a().state('', None))),
    ("bad_event", lambda: _raises(lambda: _a().fire(''))),
    ("bad_enter", lambda: _raises(lambda: _a().enter('zz'))),
    ("type", lambda: _on(_a(),
                         lambda f: f.state('idle', None),
                         lambda f: isinstance(f.fire('go'), bool))),
    ("det", _det_same),
    ("no_mut", lambda: _on(_a(),
                           lambda f: f.state('idle', None),
                           lambda f: f.state('idle', None),
                           lambda f: f.state('idle', None) is not None)),
    ("cur_type", lambda: _on(_a(),
                             lambda f: f.state('idle', None),
                             lambda f: isinstance(f.current(), str))),
    ("stack", lambda: isinstance(_a().stack(), list)),
    ("bad_guard", lambda: _raises(lambda: _a().guard('go', 'zz', None))),
    ("bool_type", lambda: _on(_a(),
                              lambda f: f.state('idle', None),
                              lambda f: isinstance(f.fire('go'), bool))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
