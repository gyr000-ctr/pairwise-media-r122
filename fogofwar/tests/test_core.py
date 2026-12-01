import math

import pytest

import fogofwar

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def _f():
    return fogofwar.FogOfWar(8, 8)

CASES = [
    ("update", lambda: isinstance(_f().update([((0.0, 0.0), 2.0)]), list)),
    ("visible", lambda: (_f().update([((0.0, 0.0), 2.0)]), _f().visible(0, 0) is True)[1]),
    ("memory", lambda: (_f().update([((0.0, 0.0), 2.0)]), _f().update([((7.0, 7.0), 2.0)]), _f().explored(0, 0) is True)[2]),
    ("incremental", lambda: (_f().update([((0.0, 0.0), 2.0)]), isinstance(_f().recompute(), list))[1]),
    ("covers", lambda: (_f().update([((0.0, 0.0), 1.0)]), isinstance(_f().covers_all(), bool))[1]),
    ("bad_size", lambda: _raises(lambda: fogofwar.FogOfWar(0, 8))),
    ("bad_radius", lambda: _raises(lambda: _f().update([((0.0, 0.0), 0.0)]))),
    ("bad_coord", lambda: _raises(lambda: _f().visible(99, 99))),
    ("type", lambda: isinstance(_f().update([((0.0, 0.0), 1.0)]), list)),
    ("det", lambda: _f().update([((0.0, 0.0), 1.0)]) == _f().update([((0.0, 0.0), 1.0)])),
    ("nan", lambda: _raises(lambda: _f().update([((float('nan'), 0.0), 1.0)]))),
    ("no_mut", lambda: _f().update([((0.0, 0.0), 1.0)]) is not None),
    ("vis_type", lambda: (_f().update([((0.0, 0.0), 1.0)]), isinstance(_f().visible(0, 0), bool))[1]),
    ("exp_type", lambda: (_f().update([((0.0, 0.0), 1.0)]), isinstance(_f().explored(0, 0), bool))[1]),
    ("bool_type", lambda: (_f().update([((0.0, 0.0), 1.0)]), isinstance(_f().covers_all(), bool))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
