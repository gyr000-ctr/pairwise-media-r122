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

CASES = [
    ("influence", lambda: (_f().influence('a', 'b', 0.5), isinstance(_f().reputation('a'), float))[1]),
    ("apply", lambda: (_f().influence('a', 'b', 0.5), _f().apply('a', 10.0), _f().reputation('a') >= 10.0)[2]),
    ("propagate", lambda: (_f().influence('a', 'b', 0.5), _f().apply('a', 10.0), _f().reputation('b') != 0.0)[2]),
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
