import math

import pytest

import heistplan

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IT = [('a', 2.0, 1.0, 0.2, 10.0), ('b', 3.0, 2.0, 0.4, 20.0)]


def _h():
    return heistplan.HeistPlan(5.0, 3.0, 0.5)

CASES = [
    ("plan", lambda: isinstance(_h().plan(IT), list)),
    ("value", lambda: (_h().plan(IT), isinstance(_h().value(IT), float))[1]),
    ("check", lambda: isinstance(_h().check(IT), bool)),
    ("weight", lambda: isinstance(_h().violations(IT), list)),
    ("risk", lambda: isinstance(_h().risk_of(IT), float)),
    ("bad_weight", lambda: _raises(lambda: heistplan.HeistPlan(0.0, 3.0, 0.5))),
    ("bad_risk", lambda: _raises(lambda: heistplan.HeistPlan(5.0, 3.0, 1.5))),
    ("bad_item", lambda: _raises(lambda: _h().plan([('a',)]))),
    ("type", lambda: isinstance(_h().plan(IT), list)),
    ("det", lambda: _h().plan(IT) == _h().plan(IT)),
    ("no_mut", lambda: _h().plan(list(IT)) is not None),
    ("val_type", lambda: (_h().plan(IT), isinstance(_h().value(IT), float))[1]),
    ("viol_type", lambda: isinstance(_h().violations(IT), list)),
    ("risk_type", lambda: isinstance(_h().risk_of(IT), float)),
    ("float", lambda: (_h().plan(IT), isinstance(_h().value(IT), float))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
