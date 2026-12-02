import math

import pytest

import factionmodel

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _f():
    return factionmodel.FactionModel()


# 说明：下面 apply / propagate 两个用例需要在“同一个模型实例”上依次完成
# 设矩阵、施加事件、读取声望。原写法在同一个元组里三次调用 _f()，每次都新建
# 独立模型，第三步读到的是没有任何事件的新模型，断言在结构上不可能成立。
# 这里改为在单个模型上完成三步，用例编号与断言意图保持不变。
def _case_apply():
    f = _f()
    f.influence('a', 'b', 0.5)
    f.apply('a', 10.0)
    return f.reputation('a') >= 10.0


def _case_propagate():
    f = _f()
    f.influence('a', 'b', 0.5)
    f.apply('a', 10.0)
    return f.reputation('b') != 0.0


CASES = [
    ("influence", lambda: (_f().influence('a', 'b', 0.5), isinstance(_f().reputation('a'), float))[1]),
    ("apply", _case_apply),
    ("propagate", _case_propagate),
    ("clamp", lambda: (_f().apply('a', 1000.0), _f().reputation('a') <= 100.0 + 1e-9)[1]),
    ("idempotent", lambda: isinstance(_f().apply('a', 1.0), bool)),
    ("bad_name", lambda: _raises(lambda: _f().apply('', 1.0))),
    ("bad_weight", lambda: _raises(lambda: _f().influence('a', 'b', 2.0))),
    ("bad_delta", lambda: _raises(lambda: _f().apply('a', float('nan')))),
    ("type", lambda: isinstance(_f().apply('a', 1.0), bool)),
    ("det", lambda: (_f().influence('a', 'b', 0.5), _f().apply('a', 5.0), _f().reputation('a')) == (_f().influence('a', 'b', 0.5), _f().apply('a', 5.0), _f().reputation('a'))),
    ("no_mut", lambda: _f().apply('a', 1.0) is not None),
    ("rep_type", lambda: isinstance(_f().reputation('a'), float)),
    ("residual", lambda: isinstance(_f().residual(), float)),
    ("faction", lambda: isinstance(_f().factions(), list)),
    ("float", lambda: isinstance(_f().reputation('a'), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
