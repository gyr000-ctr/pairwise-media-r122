import math

import pytest

import shopcurve

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return shopcurve.ShopCurve(100.0, 0.5, 1000.0)

CASES = [
    ("price", lambda: isinstance(_s().price(10.0, 10.0), float)),
    ("mono_stock", lambda: _s().price(5.0, 10.0) >= _s().price(50.0, 10.0)),
    ("mono_demand", lambda: _s().price(10.0, 50.0) >= _s().price(10.0, 5.0)),
    ("cap", lambda: _s().price(0.0, 1000.0) <= 1000.0 + 1e-9),
    ("history", lambda: (_s().price(10.0, 10.0), isinstance(_s().history(), list))[1]),
    ("bad_elasticity", lambda: _raises(lambda: shopcurve.ShopCurve(100.0, 0.0, 1000.0))),
    ("bad_cap", lambda: _raises(lambda: shopcurve.ShopCurve(100.0, 0.5, 0.0))),
    ("bad_stock", lambda: _raises(lambda: _s().price(-1.0, 10.0))),
    ("type", lambda: isinstance(_s().price(1.0, 1.0), float)),
    ("det", lambda: _s().price(1.0, 1.0) == _s().price(1.0, 1.0)),
    ("nan", lambda: _raises(lambda: _s().price(float('nan'), 1.0))),
    ("no_mut", lambda: _s().price(1.0, 1.0) is not None),
    ("hist_type", lambda: (_s().price(1.0, 1.0), isinstance(_s().history(), list))[1]),
    ("slope", lambda: isinstance(_s().slope(10.0, 10.0), float)),
    ("float", lambda: isinstance(_s().slope(5.0, 5.0), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
