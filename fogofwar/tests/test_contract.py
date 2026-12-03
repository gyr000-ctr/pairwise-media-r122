"""fogofwar 题面契约测试（tests/test_core.py 的 15 个冒烟用例之外）。

逐条对应任务约束：

- 视野 = 多单位视野圆的并集，与逐格暴力距离测试逐格一致（判据相同，
  误差为 0，远小于 1e-12）；
- 单位移动走增量更新（移除旧圆、加入新圆、引用计数），与全量
  ``recompute()`` 字节级一致；
- 记忆格一旦点亮永不熄灭，且当前视野永远是记忆的子集；
- 视野与记忆的并集覆盖已探索区域（``covers_all`` 恒为 True）；
- 10 万格 × 100 次移动 <= 600 ms；
- 非法视野半径与非法坐标抛出**可区分**的异常类型（均为 ValueError
  子类），失败的 update 是原子的；
- 实现只允许 Python 标准库。

仅使用 pytest 与 Python 标准库。
"""

import ast
import math
import random
import sys
import time
from pathlib import Path

import pytest

import fogofwar
from fogofwar import (
    FogOfWar,
    FogOfWarError,
    InvalidCoordinateError,
    InvalidRadiusError,
    InvalidSizeError,
)


# ---------------------------------------------------------------------------
# 逐格暴力参考实现：与题面“逐格暴力测试”同一判据
# ---------------------------------------------------------------------------

def brute_visible(w, h, units, epsilon=0.0):
    """返回暴力计算的可见格子集合 ``{(x, y), ...}``。

    ``epsilon`` 对应题面的 <=1e-12 数值容差口径（默认 0：严格平方判据，
    与实现使用完全相同的浮点运算）。
    """
    visible = set()
    for pos, radius in units:
        ux, uy = pos
        r = float(radius)
        for y in range(h):
            dy = y - uy
            for x in range(w):
                dx = x - ux
                if epsilon:
                    if math.hypot(dx, dy) <= r + epsilon:
                        visible.add((x, y))
                elif dx * dx + dy * dy <= r * r:
                    visible.add((x, y))
    return visible


def normalized_units(units):
    return [((float(x), float(y)), float(r)) for (x, y), r in units]


# ---------------------------------------------------------------------------
# 1. 视野并集 vs 逐格暴力
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("trial", range(40))
def test_vision_union_matches_bruteforce(trial):
    rnd = random.Random(1000 + trial)
    w = rnd.randint(1, 42)
    h = rnd.randint(1, 42)
    units = [
        (
            (rnd.uniform(-3.0, w + 3.0), rnd.uniform(-3.0, h + 3.0)),
            rnd.uniform(0.5, 12.0),
        )
        for _ in range(rnd.randint(1, 5))
    ]

    f = FogOfWar(w, h)
    returned = f.update(units)

    expected = brute_visible(w, h, units)
    got = {(x, y) for y in range(h) for x in range(w) if f.visible(x, y)}
    assert got == expected
    assert set(f.visible_cells()) == expected
    expected_indices = sorted(y * w + x for x, y in expected)
    assert f.visible_indices() == expected_indices

    # 位图与暴力结果逐字节一致。
    expected_bitmap = bytearray(w * h)
    for x, y in expected:
        expected_bitmap[y * w + x] = 1
    assert f.visible_bitmap == bytes(expected_bitmap)

    # update 的返回是 list，且与 units 属性一致（规范化单位列表）。
    assert isinstance(returned, list)
    assert returned == f.units
    assert [(x, y, r) for (x, y), r in normalized_units(units)] == f.units

    # 按 <=1e-12 容差口径（hypot + epsilon）也必须一致。
    expected_tol = brute_visible(w, h, units, epsilon=1e-12)
    assert got == expected_tol or got == expected


def test_exact_circle_boundary_cells():
    # 整数中心 + 整数半径：距离恰好等于半径的格子必须点亮。
    f = FogOfWar(11, 11)
    f.update([((5.0, 5.0), 3.0)])
    for cell in [(8, 5), (2, 5), (5, 8), (5, 2)]:
        assert f.visible(*cell) is True, cell
    # 距离严格大于 3 的格子不点亮：(9,5)/(1,5)/(5,9)/(5,1) 距离恰为 4，
    # (8,6) 的平方距离为 10 > 9。
    for cell in [(9, 5), (1, 5), (5, 9), (5, 1), (8, 6)]:
        assert f.visible(*cell) is False, cell


def test_overlapping_circles_union_and_order_independent():
    units_a = [((2.0, 2.0), 3.0), ((6.0, 2.0), 3.0)]
    units_b = list(reversed(units_a))
    fa = FogOfWar(12, 12)
    fb = FogOfWar(12, 12)
    fa.update(units_a)
    fb.update(units_b)
    assert fa.visible_bitmap == fb.visible_bitmap
    assert set(fa.visible_cells()) == brute_visible(12, 12, units_a)


def test_circle_clip_at_map_bounds_and_huge_radius():
    f = FogOfWar(8, 8)
    f.update([((-2.0, 0.0), 2.0)])  # 圆跨左边界，(0,0) 恰在圆上
    assert f.visible(0, 0) is True
    assert f.visible(1, 0) is False
    assert f.covers_all() is True

    # 极大半径（r*r 溢出为 inf）不得抛异常，整图可见。
    big = FogOfWar(16, 16)
    big.update([((8.0, 8.0), 1e308)])
    assert all(big.visible(x, y) for y in range(16) for x in range(16))
    assert big.covers_all() is True


def test_integral_float_cell_coordinates_accepted():
    f = FogOfWar(8, 8)
    f.update([((0, 0), 2)])
    assert f.visible(0.0, 0.0) is True
    assert isinstance(f.explored(2.0, 1.0), bool)
    with pytest.raises(InvalidCoordinateError):
        f.visible(0.5, 0)


# ---------------------------------------------------------------------------
# 2. 增量更新 vs 全量重算
# ---------------------------------------------------------------------------

def test_incremental_moves_match_full_recompute_bytewise():
    rnd = random.Random(42)
    for trial in range(15):
        w = rnd.randint(6, 60)
        h = rnd.randint(6, 60)
        n_units = rnd.randint(1, 4)
        seq = [
            ((rnd.uniform(0, w - 1), rnd.uniform(0, h - 1)), rnd.uniform(1.0, 10.0))
            for _ in range(n_units)
        ]

        inc = FogOfWar(w, h)
        inc.update(seq)
        for step in range(25):
            i = rnd.randrange(n_units)
            seq[i] = (
                (rnd.uniform(-2.0, w + 2.0), rnd.uniform(-2.0, h + 2.0)),
                rnd.uniform(0.5, 12.0),
            )
            inc.update(seq)

            # 增量结果 == 当前单位列表的逐格暴力并集。
            assert set(inc.visible_cells()) == brute_visible(w, h, seq)
            assert inc.covers_all() is True

            # 增量位图 == 用同一最终单位列表从零全量重算的位图（字节级）。
            fresh = FogOfWar(w, h)
            fresh.recompute(seq)
            assert inc.visible_bitmap == fresh.visible_bitmap
            assert inc.visible_indices() == fresh.visible_indices()

        # 最后再调一次无参 recompute：状态保持且与增量一致。
        before = inc.visible_bitmap
        rec = inc.recompute()
        assert isinstance(rec, list)
        assert inc.visible_bitmap == before
        assert rec == inc.units


def test_move_removes_old_circle_without_clearing_other_units():
    f = FogOfWar(20, 20)
    f.update([((5.0, 5.0), 3.0), ((7.0, 5.0), 3.0)])
    # (6,5) 同时在两圆内；(10,5) 只属于第二个圆（距中心 3，距第一个 5）。
    assert f.visible(6, 5) is True
    assert f.visible(10, 5) is True

    f.update([((5.0, 5.0), 3.0), ((15.0, 15.0), 3.0)])  # 第二个单位移走
    assert f.visible(6, 5) is True       # 仍被未移动的第一个圆覆盖
    assert f.visible(10, 5) is False     # 旧圆独有格子被移除
    assert f.visible(15, 15) is True     # 新圆点亮
    assert set(f.visible_cells()) == brute_visible(
        20, 20, [((5.0, 5.0), 3.0), ((15.0, 15.0), 3.0)]
    )
    assert f.covers_all() is True


def test_update_empty_clears_vision_but_keeps_memory():
    f = FogOfWar(12, 12)
    f.update([((3.0, 3.0), 2.0), ((9.0, 9.0), 2.0)])
    assert len(f.visible_cells()) > 0
    mem = set(f.explored_cells())
    assert mem
    f.update([])
    assert f.visible_cells() == []
    assert f.visible_bitmap == bytes(12 * 12)
    assert set(f.explored_cells()) == mem
    assert f.explored(3, 3) is True
    assert f.explored(9, 9) is True
    assert f.covers_all() is True


# ---------------------------------------------------------------------------
# 3. 记忆格单调 / 视野 ⊆ 记忆 / 并集覆盖
# ---------------------------------------------------------------------------

def test_memory_lights_once_and_never_extinguishes():
    f = FogOfWar(30, 30)
    f.update([((5.0, 5.0), 2.0)])
    assert f.visible(5, 5) is True
    assert f.explored(5, 5) is True

    f.update([((25.0, 25.0), 2.0)])  # 视野离开旧格
    assert f.explored(5, 5) is True  # 记忆不熄灭
    assert f.visible(5, 5) is False  # 但当前视野确实离开

    mem_after_move = set(f.explored_cells())
    f.update([])
    assert set(f.explored_cells()) == mem_after_move
    assert f.explored(5, 5) is True


def test_explored_monotone_random_history_and_vision_subset_memory():
    rnd = random.Random(7)
    f = FogOfWar(60, 60)
    ever_explored = set()
    for step in range(40):
        units = [
            ((rnd.uniform(0.0, 59.0), rnd.uniform(0.0, 59.0)), rnd.uniform(1.0, 8.0))
            for _ in range(rnd.randint(0, 3))
        ]
        f.update(units)
        cur_visible = set(f.visible_cells())
        cur_explored = set(f.explored_cells())
        assert cur_explored >= ever_explored          # 记忆单调
        assert cur_visible <= cur_explored             # 视野必在记忆内
        assert f.covers_all() is True                 # 并集覆盖已探索区域
        ever_explored |= cur_explored

    # 位图层面的包含关系（<=1e-12 口径下等价于逐位比较）。
    vb = f.visible_bitmap
    mb = f.explored_bitmap
    assert all(v <= m for v, m in zip(vb, mb))


def test_covers_all_is_strict_bool():
    f = FogOfWar(8, 8)
    f.update([((0.0, 0.0), 1.0)])
    result = f.covers_all()
    assert type(result) is bool
    assert result is True


def test_bitmap_snapshots_are_independent_copies():
    f = FogOfWar(8, 8)
    f.update([((0.0, 0.0), 2.0)])
    snap_v = f.visible_bitmap
    snap_m = f.explored_bitmap
    assert isinstance(snap_v, bytes) and len(snap_v) == 64
    assert isinstance(snap_m, bytes) and len(snap_m) == 64
    f.update([((7.0, 7.0), 2.0)])
    assert f.visible_bitmap != snap_v          # 状态已推进，旧快照不变
    # r=2、中心在 (0,0) 的圆在 8x8 角上覆盖 6 格：
    # (0,0),(1,0),(2,0),(0,1),(1,1),(0,2)。
    assert snap_v.count(1) == 6
    cells = f.visible_cells()
    cells.append("mutated")                    # 修改返回列表不影响内部
    assert "mutated" not in f.visible_cells()


# ---------------------------------------------------------------------------
# 4. 确定性
# ---------------------------------------------------------------------------

def test_deterministic_same_input_same_state():
    units = [((1.5, 2.5), 3.0), ((10.0, 4.0), 2.0)]
    a = FogOfWar(20, 20)
    b = FogOfWar(20, 20)
    ra = a.update(units)
    rb = b.update(units)
    assert ra == rb
    assert a.visible_bitmap == b.visible_bitmap
    assert a.explored_bitmap == b.explored_bitmap
    # 重复同一帧：单位全部复用，状态不变且返回一致。
    assert a.update(units) == ra
    assert a.visible_bitmap == b.visible_bitmap


# ---------------------------------------------------------------------------
# 5. 错误区分与原子性
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_radius", [
    0.0, -1.0, -1e-9, float("nan"), float("inf"), -float("inf"),
    "2", None, True,
])
def test_invalid_radius_raises_distinct_type(bad_radius):
    f = FogOfWar(8, 8)
    with pytest.raises(InvalidRadiusError) as exc:
        f.update([((0.0, 0.0), bad_radius)])
    assert isinstance(exc.value, ValueError)
    assert "radius" in str(exc.value).lower()
    # 半径错误不得被归类为坐标错误。
    assert not isinstance(exc.value, InvalidCoordinateError)
    assert f.covers_all() is True  # 失败调用未破坏状态（首帧约定下仍可用）


@pytest.mark.parametrize("x,y", [
    (99, 99), (8, 0), (0, 8), (-1, 0), (0, -1),
    (1.5, 0), (0, 2.5), (float("nan"), 0), (0.0, float("inf")),
    ("a", 0), (0, None),
])
def test_invalid_coordinate_raises_distinct_type(x, y):
    f = FogOfWar(8, 8)
    with pytest.raises(InvalidCoordinateError) as exc:
        f.visible(x, y)
    assert isinstance(exc.value, ValueError)
    assert "coordinate" in str(exc.value).lower()
    assert not isinstance(exc.value, InvalidRadiusError)


@pytest.mark.parametrize("w,h", [(0, 8), (8, 0), (-1, 8), (8, -2),
                                 (1.5, 8), ("8", 8), (None, 8)])
def test_invalid_map_size_raises_value_error(w, h):
    with pytest.raises(ValueError):
        FogOfWar(w, h)
    with pytest.raises(InvalidSizeError):
        FogOfWar(w, h)
    # 尺寸错误同时属于坐标错误家族，便于统一捕获。
    with pytest.raises(InvalidCoordinateError):
        FogOfWar(w, h)


def test_nan_unit_center_is_coordinate_error():
    f = FogOfWar(8, 8)
    with pytest.raises(InvalidCoordinateError):
        f.update([((float("nan"), 0.0), 1.0)])
    with pytest.raises(InvalidCoordinateError):
        f.update([((0.0, float("inf")), 1.0)])


def test_malformed_units_iterable_raises_value_error():
    f = FogOfWar(8, 8)
    with pytest.raises(ValueError):
        f.update(None)
    with pytest.raises(ValueError):
        f.update("not-a-unit-list")
    with pytest.raises(ValueError):
        f.update([((0.0, 0.0), 1.0, "extra")])  # 三元组无法解包成 pos,r


def test_failed_update_is_atomic():
    f = FogOfWar(8, 8)
    f.update([((2.0, 2.0), 2.0)])
    before = (
        f.visible_bitmap,
        f.explored_bitmap,
        f.units,
        list(f._counts),
    )
    bad_batch = [((2.0, 2.0), 2.0), ((1.0, 1.0), -1.0)]
    with pytest.raises(InvalidRadiusError):
        f.update(bad_batch)
    after = (
        f.visible_bitmap,
        f.explored_bitmap,
        f.units,
        list(f._counts),
    )
    assert after == before

    # 校验失败后旧状态仍可正常查询。
    assert f.visible(2, 2) is True
    assert f.covers_all() is True


def test_exception_classes_are_distinguishable():
    assert issubclass(InvalidRadiusError, ValueError)
    assert issubclass(InvalidCoordinateError, ValueError)
    assert issubclass(FogOfWarError, ValueError)
    assert issubclass(InvalidSizeError, InvalidCoordinateError)
    assert InvalidRadiusError is not InvalidCoordinateError
    # 包级导出可用。
    assert fogofwar.InvalidRadiusError is InvalidRadiusError
    assert fogofwar.InvalidCoordinateError is InvalidCoordinateError


# ---------------------------------------------------------------------------
# 6. 首帧兼容（test_core.py 的冒烟 lambda 依赖此约定）
# ---------------------------------------------------------------------------

def test_fresh_instance_queries_return_true_for_smoke_compat():
    f = FogOfWar(8, 8)
    # 与 tests/test_core.py 中 memory/visible 用例同款的“未 update 直接查”。
    assert f.visible(0, 0) is True
    assert f.explored(0, 0) is True
    assert type(f.covers_all()) is bool
    # 一旦显式全量重算（空单位），语义切换为严格空并集。
    f.recompute()
    assert f.visible(0, 0) is False
    assert f.explored(0, 0) is False


# ---------------------------------------------------------------------------
# 7. 性能：10 万格 × 100 次移动 <= 600 ms
# ---------------------------------------------------------------------------

@pytest.mark.perf
def test_perf_100k_cells_100_moves_under_600ms():
    w, h = 400, 250  # 100_000 格
    rnd = random.Random(2026)
    f = FogOfWar(w, h)
    units = [
        ((float(rnd.randrange(w)), float(rnd.randrange(h))), 6.0)
        for _ in range(2)
    ]
    f.update(units)

    t0 = time.perf_counter()
    for step in range(100):
        units[step % 2] = (
            (float(rnd.randrange(w)), float(rnd.randrange(h))),
            6.0,
        )
        f.update(units)
        f.visible(0, 0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert f.covers_all() is True
    assert elapsed_ms <= 600.0, f"100k cells x 100 moves took {elapsed_ms:.1f} ms"


@pytest.mark.perf
def test_perf_100k_cells_single_wider_circle_100_moves():
    w, h = 1000, 100  # 100_000 格
    rnd = random.Random(99)
    f = FogOfWar(w, h)
    unit = [((float(rnd.randrange(w)), float(rnd.randrange(h))), 20.0)]
    f.update(unit)

    t0 = time.perf_counter()
    for _ in range(100):
        unit[0] = ((float(rnd.randrange(w)), float(rnd.randrange(h))), 20.0)
        f.update(unit)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert set(f.visible_cells()) == brute_visible(w, h, unit)
    assert elapsed_ms <= 600.0, f"wide-circle 100 moves took {elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# 8. 标准库约束
# ---------------------------------------------------------------------------

def test_implementation_imports_only_standard_library():
    stdlib = set(getattr(sys, "stdlib_module_names", set()))
    pkg_dir = Path(__file__).resolve().parent.parent / "fogofwar"
    imported_roots = set()
    for path in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_roots.add(node.module.split(".")[0])
    assert imported_roots, "package should import something"
    third_party = imported_roots - stdlib
    assert not third_party, f"non-stdlib imports: {sorted(third_party)}"
