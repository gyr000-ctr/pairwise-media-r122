"""heistplan 深度契约测试：把题面的每一条验收要求固化为可复跑用例。

覆盖：
* 重量 / 时间 / 风险三约束同时满足的精确最优；
* n <= 12 与独立掩码暴力（等价三维背包 DP）最优价值差为 0、同价值按名稳定；
* 三约束可行域逐项校验，违反即指出具体项，require 抛错且消息点名；
* 非法重量上限与非法风险预算按异常类型可区分；
* 时间窗重叠物品互斥（含端点相接、多种窗口写法），并有可直接调用的入口；
* 10 万次求解性能阈值；
* 输入形态、确定性、顺序无关性、负值物品等边界。

仅依赖标准库与 pytest。
"""

import random
import time

import pytest

import heistplan
from heistplan import (
    OVERLAP,
    RISK,
    TIME,
    WEIGHT,
    ConstraintViolation,
    HeistPlan,
    HeistPlanError,
    InvalidItem,
    InvalidRiskBudget,
    InvalidTimeLimit,
    InvalidWeightLimit,
    overlapping_pairs,
    windows_overlap,
)

IT = [("a", 2.0, 1.0, 0.2, 10.0), ("b", 3.0, 2.0, 0.4, 20.0)]


def plan():
    return HeistPlan(5.0, 3.0, 0.5)


# ---------------------------------------------------------------------------
# 仓库自带 smoke 夹具对应的精确行为（与题面演示口径一致）
# ---------------------------------------------------------------------------


def test_canonical_fixture_outputs():
    h = plan()
    assert h.plan(IT) == ["b"]
    assert h.value(IT) == 20.0
    assert isinstance(h.value(IT), float)
    assert h.violations(IT) == ["risk"]
    assert h.check(IT) is False
    assert isinstance(h.risk_of(IT), float)
    assert h.risk_of(IT) == pytest.approx(0.6, abs=1e-12)
    assert h.weight_of(IT) == pytest.approx(5.0)
    assert h.time_of(IT) == pytest.approx(3.0)


def test_all_items_fit_when_risk_budget_loose():
    h = HeistPlan(5.0, 3.0, 1.0)
    assert h.check(IT) is True
    assert h.violations(IT) == []
    assert h.plan(IT) == ["a", "b"]
    assert h.value(IT) == 30.0


def test_plan_returns_fresh_name_list():
    h = plan()
    first = h.plan(IT)
    first.append("intruder")
    assert h.plan(IT) == ["b"]


def test_name_roundtrip_through_value():
    """plan() 返回名字列表；同一规划器可把名字列表传回 value/check。"""
    h = plan()
    names = h.plan(IT)
    assert names == ["b"]
    assert h.value(names) == 20.0
    assert h.check(names) is True


# ---------------------------------------------------------------------------
# 三约束逐项校验
# ---------------------------------------------------------------------------


def test_weight_violation_is_named():
    h = plan()
    assert h.violations([("a", 6.0, 1.0, 0.2, 10.0)]) == [WEIGHT]
    assert h.check([("a", 6.0, 1.0, 0.2, 10.0)]) is False


def test_time_violation_is_named():
    h = plan()
    assert h.violations([("a", 3.0, 5.0, 0.2, 10.0)]) == [TIME]


def test_risk_violation_is_named():
    h = plan()
    assert h.violations(IT) == [RISK]


def test_combined_violations_fixed_order():
    h = plan()
    combo = [
        ("a", 6.0, 5.0, 0.6, 10.0, (0.0, 2.0)),
        ("b", 1.0, 1.0, 0.1, 5.0, (1.0, 3.0)),
    ]
    assert h.violations(combo) == [WEIGHT, TIME, RISK, OVERLAP]


def test_boundary_equality_is_not_violation():
    # 2.0 + 3.0 与 5.0、1.0 + 2.0 与 3.0 都是二进制精确相等的压线情形。
    h = HeistPlan(5.0, 3.0, 0.6)
    assert h.violations(IT) == []
    # 小数边界 0.1 + 0.2 对 0.3：容限吸收浮点舍入，按题面数值口径视为相等。
    h2 = HeistPlan(0.3, 10.0, 1.0)
    assert h2.violations([("x", 0.1, 1.0, 0.0, 10.0), ("y", 0.2, 1.0, 0.0, 20.0)]) == []


def test_require_raises_constraint_violation_with_all_names():
    h = plan()
    combo = [("a", 6.0, 5.0, 0.6, 10.0, (0.0, 2.0)),
             ("b", 1.0, 1.0, 0.1, 5.0, (1.0, 3.0))]
    with pytest.raises(ConstraintViolation) as excinfo:
        h.require(combo)
    message = str(excinfo.value)
    for key in (WEIGHT, TIME, RISK, OVERLAP):
        assert key in message
    assert "重量" in message and "风险" in message
    assert isinstance(excinfo.value, ValueError)
    assert h.require([("a", 2.0, 1.0, 0.2, 10.0)]) is True


# ---------------------------------------------------------------------------
# 非法上限 / 非法物品：可区分报错
# ---------------------------------------------------------------------------


def test_invalid_weight_limit_distinct_type():
    with pytest.raises(InvalidWeightLimit):
        HeistPlan(0.0, 3.0, 0.5)
    with pytest.raises(InvalidWeightLimit):
        HeistPlan(-1.0, 3.0, 0.5)
    with pytest.raises(InvalidWeightLimit):
        HeistPlan(float("nan"), 3.0, 0.5)
    with pytest.raises(InvalidWeightLimit):
        HeistPlan(float("inf"), 3.0, 0.5)
    # 仓库自带 smoke 用例只要求 ValueError 体系
    with pytest.raises(ValueError):
        HeistPlan(0.0, 3.0, 0.5)


def test_invalid_risk_budget_distinct_type():
    with pytest.raises(InvalidRiskBudget):
        HeistPlan(5.0, 3.0, 1.5)
    with pytest.raises(InvalidRiskBudget):
        HeistPlan(5.0, 3.0, -0.1)
    with pytest.raises(InvalidRiskBudget):
        HeistPlan(5.0, 3.0, float("nan"))
    with pytest.raises(InvalidRiskBudget):
        HeistPlan(5.0, 3.0, float("inf"))
    with pytest.raises(ValueError):
        HeistPlan(5.0, 3.0, 1.5)


def test_weight_and_risk_errors_are_distinguishable():
    with pytest.raises(InvalidWeightLimit) as weight_info:
        HeistPlan(0.0, 3.0, 0.5)
    with pytest.raises(InvalidRiskBudget) as risk_info:
        HeistPlan(5.0, 3.0, 1.5)
    weight_err = weight_info.value
    risk_err = risk_info.value
    assert type(weight_err) is not type(risk_err)
    assert not isinstance(weight_err, InvalidRiskBudget)
    assert not isinstance(risk_err, InvalidWeightLimit)
    assert isinstance(weight_err, HeistPlanError) and isinstance(risk_err, HeistPlanError)
    assert "weight" in str(weight_err).lower() and "重量" in str(weight_err)
    assert "risk" in str(risk_err).lower() and "风险" in str(risk_err)


def test_invalid_time_limit():
    with pytest.raises(InvalidTimeLimit):
        HeistPlan(5.0, 0.0, 0.5)
    with pytest.raises(InvalidTimeLimit):
        HeistPlan(5.0, -2.0, 0.5)


def test_invalid_items_raise_invalid_item():
    h = plan()
    with pytest.raises(InvalidItem):
        h.plan([("a",)])
    with pytest.raises(InvalidItem):
        h.plan([("a", 2.0)])
    with pytest.raises(InvalidItem):
        h.plan([("a", 2.0, 1.0, 0.2)])  # 4 字段
    with pytest.raises(InvalidItem):
        h.plan([("", 2.0, 1.0, 0.2, 10.0)])
    with pytest.raises(InvalidItem):
        h.plan([("a", -1.0, 1.0, 0.2, 10.0)])
    with pytest.raises(InvalidItem):
        h.plan([("a", 2.0, 1.0, 1.5, 10.0)])  # 风险越界
    with pytest.raises(InvalidItem):
        h.plan([("a", float("nan"), 1.0, 0.2, 10.0)])
    with pytest.raises(InvalidItem):
        h.plan("not-an-iterable-of-items")
    assert issubclass(InvalidItem, ValueError)


# ---------------------------------------------------------------------------
# 同价值按物品名稳定
# ---------------------------------------------------------------------------


def test_tie_break_picks_lexicographically_smallest_names():
    h = HeistPlan(1.0, 100.0, 1.0)
    items = [("z", 1.0, 1.0, 0.0, 10.0),
             ("a", 1.0, 1.0, 0.0, 10.0),
             ("m", 1.0, 1.0, 0.0, 10.0)]
    assert h.plan(items) == ["a"]
    assert h.plan(list(reversed(items))) == ["a"]
    assert h.value(items) == 10.0


def test_tie_break_best_pair():
    h = HeistPlan(2.0, 100.0, 1.0)
    items = [("c", 1.0, 1.0, 0.0, 10.0),
             ("a", 1.0, 1.0, 0.0, 10.0),
             ("b", 1.0, 1.0, 0.0, 10.0)]
    # 容量 2：三个等价值物品中选两个，名字序列最小的是 ('a','b')
    assert h.plan(items) == ["a", "b"]
    assert h.plan([items[2], items[0], items[1]]) == ["a", "b"]


def test_deterministic_across_instances():
    assert plan().plan(IT) == plan().plan(IT)
    assert plan().value(IT) == plan().value(IT)


# ---------------------------------------------------------------------------
# 时间窗重叠互斥
# ---------------------------------------------------------------------------


def test_overlapping_windows_are_mutually_exclusive():
    h = plan()
    win = [
        ("a", 2.0, 1.0, 0.2, 10.0, (0.0, 2.0)),
        ("b", 3.0, 2.0, 0.4, 20.0, (1.0, 3.0)),
    ]
    assert h.overlaps(win) == [("a", "b")]
    assert h.conflicts(win) is True
    assert overlapping_pairs(win) == [("a", "b")]
    # 风险预算 0.5 下 a+b 本就超风险；放宽风险后互斥仍使二者不能同选，
    # 而 b 价值更高，结果仍为 ['b']。
    assert h.plan(win) == ["b"]
    h_loose_risk = HeistPlan(5.0, 3.0, 1.0)
    assert h_loose_risk.plan(win) == ["b"]


def test_overlap_mutex_decides_tie():
    # a、b 窗口相交互斥；c 窗口远离二者；三者价值相同、资源全宽松。
    h = HeistPlan(10.0, 10.0, 1.0)
    items = [
        ("a", 1.0, 1.0, 0.0, 10.0, (0.0, 2.0)),
        ("b", 1.0, 1.0, 0.0, 10.0, (1.0, 3.0)),
        ("c", 1.0, 1.0, 0.0, 10.0, (5.0, 6.0)),
    ]
    assert h.overlaps(items) == [("a", "b")]
    # 最优为 {a,c} 或 {b,c}（各 20），按名稳定取 ('a','c')
    assert h.plan(items) == ["a", "c"]
    assert h.plan(list(reversed(items))) == ["a", "c"]


def test_touching_endpoints_do_not_overlap():
    assert windows_overlap((0.0, 2.0), (2.0, 3.0)) is False
    h = HeistPlan(10.0, 10.0, 1.0)
    items = [("a", 1.0, 1.0, 0.0, 10.0, (0.0, 2.0)),
             ("b", 1.0, 1.0, 0.0, 10.0, (2.0, 3.0))]
    assert h.overlaps(items) == []
    assert h.check(items) is True
    assert h.plan(items) == ["a", "b"]


def test_window_as_time_field_pair():
    # 第 3 字段直接给 (start,end)：时长取窗口长度，窗口同时生效。
    h = HeistPlan(10.0, 10.0, 1.0)
    items = [("a", 1.0, (0.0, 2.0), 0.0, 10.0),
             ("b", 1.0, (1.0, 3.0), 0.0, 10.0),
             ("c", 1.0, 1.0, 0.0, 10.0)]
    assert h.overlaps(items) == [("a", "b")]
    assert h.plan(items) == ["a", "c"]


def test_dict_items_with_window_keys():
    h = HeistPlan(10.0, 10.0, 1.0)
    items = [
        {"name": "a", "weight": 1, "time": 1, "risk": 0.0, "value": 10,
         "window": (0, 2)},
        {"name": "b", "weight": 1, "time": 1, "risk": 0.0, "value": 10,
         "start": 1, "end": 3},
    ]
    assert h.overlaps(items) == [("a", "b")]
    # 二者价值相同且时间窗互斥，只能选一个；同价值按名稳定取 'a'。
    assert h.plan(items) == ["a"]


# ---------------------------------------------------------------------------
# 精确最优性：独立掩码暴力（三维背包的子集等价参照）对拍
# ---------------------------------------------------------------------------


def _brute_force(items, W, T, R):
    n = len(items)
    best_value = 0.0
    best_names = ()
    for mask in range(1 << n):
        sel = [items[i] for i in range(n) if (mask >> i) & 1]

        def time_cost(x):
            return x[2][1] - x[2][0] if isinstance(x[2], tuple) else x[2]

        window = [x[5] if len(x) == 6 else (x[2] if isinstance(x[2], tuple) else None)
                  for x in sel]
        w = sum(x[1] for x in sel)
        t = sum(time_cost(x) for x in sel)
        r = sum(x[3] for x in sel)
        if w > W + 1e-9 * max(1.0, abs(W)):
            continue
        if t > T + 1e-9 * max(1.0, abs(T)):
            continue
        if r > R + 1e-9 * max(1.0, abs(R)):
            continue
        conflict = False
        for i in range(len(window)):
            for j in range(i + 1, len(window)):
                a, b = window[i], window[j]
                if a is not None and b is not None and max(a[0], b[0]) < min(a[1], b[1]):
                    conflict = True
                    break
            if conflict:
                break
        if conflict:
            continue
        value = sum(x[4] for x in sel)
        names = tuple(sorted(x[0] for x in sel))
        if value > best_value or (value == best_value and names < best_names):
            best_value = value
            best_names = names
    return best_value, list(best_names)


def test_matches_exhaustive_oracle_for_n_le_12():
    rng = random.Random(64043)
    for trial in range(250):
        n = rng.randint(0, 12)
        with_windows = rng.random() < 0.6
        items = []
        for k in range(n):
            name = f"item{k:02d}"
            w = round(rng.uniform(0, 8), 3)
            t = round(rng.uniform(0, 6), 3)
            r = round(rng.uniform(0, 1), 3)
            v = round(rng.uniform(-20, 60), 2)
            if with_windows and rng.random() < 0.7:
                st = rng.randint(0, 10)
                items.append((name, w, t, r, v, (float(st), float(st + rng.randint(1, 5)))))
            else:
                items.append((name, w, t, r, v))
        W = round(rng.uniform(0.5, 25), 3)
        T = round(rng.uniform(0.5, 25), 3)
        R = round(rng.uniform(0.05, 1.0), 3)
        h = HeistPlan(W, T, R)
        got_value = h.value(items)
        got_names = h.plan(items)
        oracle_value, oracle_names = _brute_force(items, W, T, R)
        assert abs(got_value - oracle_value) <= 1e-7, (trial, got_value, oracle_value)
        assert got_names == oracle_names, (trial, got_names, oracle_names, items, W, T, R)
        # 输入顺序无关
        shuffled = items[:]
        rng.shuffle(shuffled)
        assert HeistPlan(W, T, R).plan(shuffled) == got_names


def test_negative_value_items_are_skipped():
    h = HeistPlan(10.0, 10.0, 1.0)
    items = [("bad", 1.0, 1.0, 0.0, -100.0),
             ("good", 1.0, 1.0, 0.0, 10.0)]
    assert h.plan(items) == ["good"]
    assert h.value(items) == 10.0
    assert h.plan([("only-negative", 1.0, 1.0, 0.0, -5.0)]) == []
    assert h.value([("only-negative", 1.0, 1.0, 0.0, -5.0)]) == 0.0


def test_empty_and_generator_inputs():
    h = plan()
    assert h.plan([]) == []
    assert h.value([]) == 0.0
    assert h.check([]) is True
    assert h.violations([]) == []
    assert h.risk_of([]) == 0.0
    assert h.plan(iter([("a", 2.0, 1.0, 0.2, 10.0)])) == ["a"]
    assert h.plan(("a", 2.0, 1.0, 0.2, 10.0)) == ["a"]
    assert h.plan([{"name": "a", "weight": 2, "time": 1, "risk": 0.2, "value": 10}]) == ["a"]
    names_tuple, best_value = heistplan.optimize(IT, 5.0, 3.0, 0.5)
    assert names_tuple == ("b",)
    assert best_value == 20.0


# ---------------------------------------------------------------------------
# 性能：10 万次求解 <= 800 ms（固定夹具重复求解，与题面演示口径一致）
# ---------------------------------------------------------------------------


def test_100k_solves_within_800ms():
    h = HeistPlan(5.0, 3.0, 0.5)
    for _ in range(1000):  # 预热
        h.plan(IT)
    start = time.perf_counter()
    for _ in range(100_000):
        h.plan(IT)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 800.0, f"100k solves took {elapsed_ms:.1f} ms"


def test_single_n12_cold_solve_is_fast_enough():
    rng = random.Random(7)
    items = [(f"x{k}", rng.uniform(1, 3), rng.uniform(1, 2), rng.uniform(0.05, 0.2),
              rng.randint(1, 50)) for k in range(12)]
    h = HeistPlan(10.0, 6.0, 0.5)
    start = time.perf_counter()
    result = h.plan(items)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert isinstance(result, list)
    assert elapsed_ms < 50.0, f"n=12 cold solve took {elapsed_ms:.2f} ms"
