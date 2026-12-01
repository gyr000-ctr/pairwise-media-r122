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

CASES = [
    ("state", lambda: (_a().state('idle', None), isinstance(_a().current(), str))[1]),
    ("fire", lambda: (_a().state('idle', None), isinstance(_a().fire('go'), bool))[1]),
    ("child", lambda: (_a().state('idle', None), _a().state('sub', 'idle'), _a().enter('sub'), _a().current() == 'sub')[4]),
    ("history", lambda: (_a().state('idle', None), _a().state('sub', 'idle'), _a().enter('sub'), _a().back(), isinstance(_a().current(), str))[4]),
    ("guard", lambda: (_a().state('idle', None), isinstance(_a().guard('go', 'idle', None), bool))[1]),
    ("bad_state", lambda: _raises(lambda: _a().state('', None))),
    ("bad_event", lambda: _raises(lambda: _a().fire(''))),
    ("bad_enter", lambda: _raises(lambda: _a().enter('zz'))),
    ("type", lambda: (_a().state('idle', None), isinstance(_a().fire('go'), bool))[1]),
    ("det", lambda: (_a().state('idle', None), _a().current()) == (_a().state('idle', None), _a().current())),
    ("no_mut", lambda: _a().state('idle', None) is not None),
    ("cur_type", lambda: (_a().state('idle', None), isinstance(_a().current(), str))[1]),
    ("stack", lambda: isinstance(_a().stack(), list)),
    ("bad_guard", lambda: _raises(lambda: _a().guard('go', 'zz', None))),
    ("bool_type", lambda: (_a().state('idle', None), isinstance(_a().fire('go'), bool))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
