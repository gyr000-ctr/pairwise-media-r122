"""shopcurve 题面契约测试（除 tests/test_core.py 的 15 个冒烟用例外）。

逐条对应任务约束：
- 价格-库存-需求联动曲线；分段边界 C0/C1 连续（<=1e-6）；
- 价格随库存单调不增、随需求单调不减（逐段可测）；
- 库存为 0 时价格封顶且不再上涨；
- 参数变化后历史点不被回溯修改；
- 10 万次求值 <= 300 ms；
- 非法弹性与非法库存抛出可区分的异常类型（均为 ValueError 子类）。

仅使用 pytest 与 Python 标准库。
"""

import math
import time

import pytest

import shopcurve
from shopcurve import (
    ShopCurve,
    HistoryPoint,
    ShopCurveError,
    InvalidElasticityError,
    InvalidCapError,
    InvalidBaseError,
    InvalidStockError,
    InvalidDemandError,
)


def _curve():
    return ShopCurve(100.0, 0.5, 1000.0)


# ---------------------------------------------------------------------------
# 基本行为
# ---------------------------------------------------------------------------

def test_basic_types_and_determinism():
    c = _curve()
    p = c.price(10.0, 10.0)
    assert isinstance(p, float)
    assert isinstance(c.slope(10.0, 10.0), float)
    assert isinstance(c.history(), list)
    assert c.price(1.0, 1.0) == c.price(1.0, 1.0)
    assert c.price(10.0, 10.0) == 100.0  # 供需平衡锚点 == base


def test_history_records_are_frozen_triples():
    c = _curve()
    c.price(10.0, 10.0)
    c.price(5.0, 20.0)
    h = c.history()
    assert len(h) == 2
    assert all(isinstance(p, HistoryPoint) and isinstance(p, tuple) for p in h)
    assert h[0] == (10.0, 10.0, 100.0)
    assert h[0]["price"] == h[0].price == h[0][2]
    assert h[0] == {"stock": 10.0, "demand": 10.0, "price": 100.0}
    # history() 返回副本，外部修改不影响内部
    h.append("junk")
    assert len(c.history()) == 2
    # 每次 price 恰好追加一条
    c.price(1.0, 1.0)
    assert len(c.history()) == 3


# ---------------------------------------------------------------------------
# 封顶
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("demand", [0.0, 1.0, 10.0, 1000.0, 1e6])
def test_stock_zero_is_capped(demand):
    c = _curve()
    assert c.price(0.0, demand) == 1000.0
    assert c.slope_stock(0.0, demand) == 0.0


@pytest.mark.parametrize("base,e,cap", [
    (100.0, 0.5, 1000.0),
    (100.0, 1.0, 1000.0),
    (50.0, 2.0, 200.0),
    (100.0, 0.2, 50.0),   # cap < base
    (1.0, 0.1, 10.0),
])
def test_price_never_exceeds_cap(base, e, cap):
    c = ShopCurve(base, e, cap)
    for s in [0.0, 1e-9, 1e-3, 0.1, 1.0, 10.0, 1e3]:
        for d in [0.0, 1e-3, 1.0, 10.0, 100.0, 1e4]:
            p = c.price(s, d)
            assert math.isfinite(p)
            assert p <= cap + 1e-9 * max(1.0, cap)
            assert p >= -1e-9


def test_cap_plateau_slope_zero():
    c = _curve()
    x_cap = c.x_cap()
    # 紧张度超过封顶衔接点后处于水平封顶段
    assert c.slope(1.0, x_cap * 2.0, axis="ratio") == 0.0
    assert c.slope_stock(0.5, 1000.0) == 0.0  # 0.5/1000 -> x=2000 > x_cap


# ---------------------------------------------------------------------------
# 单调性（逐段可测）
# ---------------------------------------------------------------------------

def test_each_segment_monotone_via_public_api():
    c = _curve()
    for seg in c.segments():
        x0, x1 = seg["x0"], seg["x1"]
        xs = [x0 + (x1 - x0) * k / 24.0 for k in range(25)]
        prices = [c.price(1.0, x) for x in xs]  # S=1 -> 联动坐标 x = D
        for a, b in zip(prices, prices[1:]):
            assert b >= a - 1e-9 * max(1.0, a), (seg["index"], a, b)
        for x in xs:
            assert c.slope(1.0, x, axis="ratio") >= -1e-8


@pytest.mark.parametrize("base,e,cap", [
    (100.0, 0.5, 1000.0),
    (100.0, 1.0, 1000.0),
    (100.0, 0.25, 800.0),
    (50.0, 2.0, 300.0),
])
def test_stock_and_demand_monotonicity_sweeps(base, e, cap):
    c = ShopCurve(base, e, cap)
    stocks = [0.0, 1e-4, 1e-2, 0.1, 0.5, 1, 2, 5, 10, 25, 100, 1e3]
    demands = [0.0, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 1000.0]
    for d in demands:
        prev = None
        for s in stocks:
            p = c.price(s, d)
            assert c.slope_stock(s, d) <= 1e-7
            if prev is not None:
                assert p <= prev + 1e-8 * max(1.0, prev)
            prev = p
    for s in [0.1, 1.0, 10.0, 100.0]:
        prev = None
        for d in demands:
            p = c.price(s, d)
            assert c.slope_demand(s, d) >= -1e-7
            if prev is not None:
                assert p >= prev - 1e-8 * max(1.0, prev)
            prev = p


def test_monotonicity_across_stock_boundaries_dense():
    c = _curve()
    d = 100.0
    stocks = {0.0, 1e-9}
    for b in c.stock_boundaries(d):
        for mul in (1 - 1e-6, 1.0, 1 + 1e-6):
            stocks.add(max(0.0, b * mul))
    for k in range(300):
        stocks.add(10 ** ((k % 17) / 4.0 - 4.0))
    stocks = sorted(stocks)
    prev = None
    for s in stocks:
        p = c.price(s, d)
        if prev is not None:
            assert p <= prev + 1e-7 * max(1.0, prev)
        prev = p


# ---------------------------------------------------------------------------
# 分段边界 C0 / C1 连续（<=1e-6）
# ---------------------------------------------------------------------------

def test_segment_endpoints_value_and_derivative_match():
    c = _curve()
    segs = c.segments()
    assert len(segs) == c.segment_count()
    for i, seg in enumerate(segs):
        # 多项式在 t=h 处的值与导数必须等于右端节点值 / 共享斜率
        h = seg["x1"] - seg["x0"]
        c0, c1, c2, c3 = seg["c0"], seg["c1"], seg["c2"], seg["c3"]
        y_end = c0 + h * (c1 + h * (c2 + h * c3))
        fp_end = c1 + 2.0 * c2 * h + 3.0 * c3 * h * h
        assert abs(y_end - seg["y1"]) <= 1e-10 * max(1.0, abs(seg["y1"]))
        assert abs(fp_end - seg["slope1"]) <= 1e-9 * max(1.0, abs(seg["slope1"]))
        if i + 1 < len(segs):
            nxt = segs[i + 1]
            assert abs(seg["y1"] - nxt["y0"]) <= 1e-12
            assert abs(seg["slope1"] - nxt["slope0"]) <= 1e-12  # C1


def test_public_slope_continuous_across_knots():
    c = _curve()
    for xk in c.boundaries()[1:]:  # 含封顶衔接点
        if xk <= 0:
            continue
        # 沿联动坐标 x 在节点两侧极小偏移处取导数，差值应远小于 1e-6
        d_left = c.slope(1.0, xk * (1.0 - 1e-9), axis="ratio")
        d_right = c.slope(1.0, xk * (1.0 + 1e-9), axis="ratio")
        assert abs(d_left - d_right) <= 1e-6 * max(1.0, abs(d_left), abs(d_right))


def test_slope_matches_finite_difference_inside_segments():
    c = _curve()
    d = 100.0
    xs = c.boundaries()
    for i in range(1, len(xs) - 1, 3):
        xm = math.sqrt(xs[i] * xs[i + 1]) if xs[i] > 0 else xs[i + 1] * 0.5
        s = d / xm
        h = 1e-7 * max(1.0, abs(s))
        fd = (c.price(s + h, d) - c.price(s - h, d)) / (2.0 * h)
        an = c.slope_stock(s, d)
        assert abs(fd - an) <= 1e-5 * max(1.0, abs(an), abs(fd))


# ---------------------------------------------------------------------------
# 参数变化后历史不被回溯修改
# ---------------------------------------------------------------------------

def test_history_immutable_after_update_params():
    c = _curve()
    p1 = c.price(10.0, 10.0)
    c.price(5.0, 20.0)
    before = c.history()
    first = before[0]

    c.update_params(base=200.0, elasticity=0.8, cap=2000.0)
    after = c.history()
    assert len(after) == len(before)
    assert tuple(after[0]) == tuple(first) == (10.0, 10.0, p1)
    assert after[0].price == p1
    assert after[:len(before)] == before

    # 新参数确实生效（平衡位置锚点随 base 变化）
    assert c.price(10.0, 10.0) == 200.0


@pytest.mark.parametrize("mutate", [
    lambda c: c.set_params(base=300.0, elasticity=0.3, cap=3000.0),
    lambda c: c.update_parameters(base=400.0),
    lambda c: c.set_parameters(500.0, 0.6, 5000.0),
    lambda c: c.change_params(cap=777.0),
    lambda c: c.configure(elasticity=0.9),
    lambda c: c.reconfigure(base=123.0),
    lambda c: c.update(base=321.0, cap=999.0),
    lambda c: c.set_base(111.0),
    lambda c: c.set_elasticity(0.42),
    lambda c: c.set_cap(888.0),
    lambda c: c.set_params((150.0, 0.55, 1500.0)),
    lambda c: c.update_params({"base": 160.0, "elasticity": 0.65, "cap": 1600.0}),
    lambda c: c.update_curve(base=170.0),
    lambda c: c.set_curve_params(180.0, 0.7, 1800.0),
])
def test_all_parameter_mutators_freeze_history(mutate):
    c = _curve()
    p1 = c.price(10.0, 10.0)
    snap = c.history()[0]
    result = mutate(c)
    assert result is c
    h = c.history()
    assert len(h) == 1
    assert h[0].price == p1 == snap.price
    assert tuple(h[0]) == tuple(snap)


def test_direct_attribute_mutation_also_freezes_history():
    c = _curve()
    p1 = c.price(10.0, 10.0)
    c.base = 999.0
    c.elasticity = 0.123
    c.cap = 4321.0
    c.price(10.0, 10.0)
    assert c.history()[0].price == p1
    assert c.history()[1].price == 999.0  # 新参数下的新点


def test_failed_parameter_update_keeps_curve_and_history():
    c = _curve()
    p1 = c.price(10.0, 10.0)
    with pytest.raises(InvalidElasticityError):
        c.set_elasticity(0.0)
    with pytest.raises(InvalidCapError):
        c.set_cap(-1.0)
    assert c.elasticity == 0.5 and c.cap == 1000.0
    assert c.history()[0].price == p1
    assert c.price(10.0, 10.0) == 100.0


# ---------------------------------------------------------------------------
# 错误可区分
# ---------------------------------------------------------------------------

def test_bad_elasticity_raises_distinct_error():
    for bad in [0.0, -0.5, float("nan"), float("inf"), "x", None, True]:
        with pytest.raises(InvalidElasticityError):
            ShopCurve(100.0, bad, 1000.0)


def test_bad_cap_raises_distinct_error():
    for bad in [0.0, -3.0, float("nan"), float("inf")]:
        with pytest.raises(InvalidCapError):
            ShopCurve(100.0, 0.5, bad)


def test_bad_base_raises():
    with pytest.raises(InvalidBaseError):
        ShopCurve(0.0, 0.5, 1000.0)


def test_bad_stock_raises_distinct_error():
    c = _curve()
    for bad in [-1.0, -0.1, float("nan"), float("inf"), "abc", None, True]:
        with pytest.raises(InvalidStockError):
            c.price(bad, 10.0)


def test_bad_demand_raises():
    c = _curve()
    with pytest.raises(InvalidDemandError):
        c.price(1.0, -2.0)
    with pytest.raises(InvalidDemandError):
        c.price(1.0, float("nan"))


def test_error_types_are_distinguishable_and_value_errors():
    assert issubclass(InvalidElasticityError, ValueError)
    assert issubclass(InvalidStockError, ValueError)
    assert issubclass(InvalidCapError, ValueError)
    assert issubclass(InvalidBaseError, ValueError)
    assert issubclass(InvalidDemandError, ValueError)
    assert issubclass(InvalidElasticityError, ShopCurveError)
    # 两类核心错误互不子类化 -> 可区分
    assert not issubclass(InvalidStockError, InvalidElasticityError)
    assert not issubclass(InvalidElasticityError, InvalidStockError)
    # 包级别名可用
    for name in ("InvalidElasticityError", "InvalidStockError",
                 "InvalidCapError", "ElasticityError", "StockError",
                 "BadElasticityError", "BadStockError"):
        assert hasattr(shopcurve, name)


def test_visible_smoke_error_helper_compatible():
    # 与 tests/test_core.py 中 _raises 默认 ValueError 路径兼容
    def _raises(fn, exc=ValueError):
        try:
            fn()
        except exc:
            return True
        return False

    assert _raises(lambda: ShopCurve(100.0, 0.0, 1000.0))
    assert _raises(lambda: _curve().price(-1.0, 10.0))
    assert _raises(lambda: ShopCurve(100.0, 0.5, 0.0))
    assert _raises(lambda: _curve().price(float("nan"), 1.0))


# ---------------------------------------------------------------------------
# 性能：10 万次求值 <= 300 ms
# ---------------------------------------------------------------------------

def test_perf_100k_evaluations_under_300ms():
    c = _curve()
    c.price(1.0, 1.0)  # 预热 / 惰性初始化
    start = time.perf_counter()
    total = 0.0
    for i in range(100_000):
        total += c.price(1.0 + (i % 97) * 0.37,
                         1.0 + (i % 53) * 0.91)
    elapsed = time.perf_counter() - start
    assert total > 0.0
    assert elapsed < 0.300, "100k 求值耗时 %.1f ms" % (elapsed * 1000)


def test_perf_100k_same_args_under_300ms():
    c = _curve()
    start = time.perf_counter()
    for _ in range(100_000):
        c.price(10.0, 10.0)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.300, "100k 同参求值耗时 %.1f ms" % (elapsed * 1000)


# ---------------------------------------------------------------------------
# 极端跨度（小弹性 -> 天文数字 x_cap）：幂系数病态时曲线仍须满足契约
# ---------------------------------------------------------------------------

_EXTREME_SPAN = [
    (100.0, 0.01, 2000.0),
    (0.5, 0.01, 10.0),
    (1000.0, 0.05, 1e5),
    (1.0, 1e-3, 10.0),
]


@pytest.mark.parametrize("base,e,cap", _EXTREME_SPAN)
def test_extreme_span_node_continuity(base, e, cap):
    c = ShopCurve(base, e, cap)
    for xk in c.boundaries()[1:]:
        if xk <= 0.0 or not math.isfinite(xk):
            continue
        # C0：节点两侧价格一致（沿联动坐标采样，stock=1）
        pl = c.price(1.0, xk * (1.0 - 1e-12))
        pr = c.price(1.0, xk * (1.0 + 1e-12))
        assert abs(pl - pr) <= 1e-6 * max(1.0, abs(pl), abs(pr))
        # C1：节点两侧对联动坐标的导数一致
        # （偏移取 1e-12：足够逼近节点以排除段内真实曲率的干扰，
        #   又远大于节点坐标的浮点误差 ~1e-16）
        dl = c.slope(1.0, xk * (1.0 - 1e-12), axis="ratio")
        dr = c.slope(1.0, xk * (1.0 + 1e-12), axis="ratio")
        assert abs(dl - dr) <= 1e-6 * max(1.0, abs(dl), abs(dr))


@pytest.mark.parametrize("base,e,cap", _EXTREME_SPAN)
def test_extreme_span_monotonicity_and_cap(base, e, cap):
    c = ShopCurve(base, e, cap)
    d = 50.0
    stocks = set()
    for b in c.stock_boundaries(d):
        for mul in (1.0 - 1e-6, 1.0, 1.0 + 1e-6):
            stocks.add(b * mul)
    s = 1e140
    while s > 1e-60:
        stocks.add(s)
        s /= 3.7
    prev = None
    for s in sorted(stocks, reverse=True):  # 库存降序 -> 价格单调不减
        p = c.price(s, d)
        assert 0.0 <= p <= cap + 1e-9
        if prev is not None:
            assert p >= prev - 1e-9 * max(1.0, prev)
        prev = p
    assert c.price(0.0, d) == cap  # 零库存封顶


# ---------------------------------------------------------------------------
# 极端量纲加固：robust 兜底模型（系数溢出）也必须全局连续 / 单调 / 有界，
# 不得在人工衔接点处出现 C0 断裂或 NaN
# ---------------------------------------------------------------------------

_EXTREME_ROBUST = [
    (1.0, 0.5, 1e308),        # 真实 x_cap ≈ 1e616，远超浮点范围
    (1e308, 1.0, 1e308),      # 价格量级顶到 float 上限
    (1e-300, 0.5, 1.0),       # 极小 base
    (1.0, 1e-300, 1e308),     # 极小弹性
    (1e308, 1e-3, 1e308),     # 极大 base/cap + 小弹性
]


@pytest.mark.parametrize("base,e,cap", _EXTREME_ROBUST)
def test_extreme_robust_model_global_monotone_bounded(base, e, cap):
    c = ShopCurve(base, e, cap)
    prev = None
    for k in range(601):  # 联动坐标 x = D/S 对数密扫 1e-300 .. 1e300
        x = 10.0 ** (-300.0 + 600.0 * k / 600.0)
        p = c.price(1.0, x)  # stock=1 -> 联动坐标即 demand=x
        assert math.isfinite(p)
        assert 0.0 <= p <= cap * (1.0 + 1e-9) + 1e-9
        if prev is not None:
            assert p >= prev - 1e-7 * max(1.0, prev), (base, e, cap, x, prev, p)
        prev = p
    # 有限极端入参使 D/S 溢出为 inf：进入封顶，结果有限且导数为 0
    p = c.price(1e-308, 1e308)
    assert math.isfinite(p)
    assert 0.0 <= p <= cap * (1.0 + 1e-9) + 1e-9
    assert c.slope(1e-308, 1e308) == 0.0
    # 库存为 0 恒为封顶价
    assert c.price(0.0, 1.0) == cap


def test_history_point_equality_accepts_list():
    hp = HistoryPoint(3.0, 7.0, 123.5)
    assert hp == (3.0, 7.0, 123.5)
    assert hp == [3.0, 7.0, 123.5]
    assert hp != [1.0, 2.0, 3.0]
    assert hp["price"] == hp.price == 123.5
