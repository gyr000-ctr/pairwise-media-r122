"""factionmodel 契约测试：逐条对应题面约束。

这些测试使用测试文件内独立编写的暴力参照实现（不调用模型自带的
``brute_force``），覆盖：二阶传播一致性、钳制可逆、事件链因果序与幂等、
矩阵对称/非对称标记与残差单调收敛、可区分报错、10 万次性能。
"""

import math
import random
import time

import pytest

import factionmodel
from factionmodel import (
    FactionModel,
    FactionNameError,
    InfluenceCoefficientError,
    EventError,
    EventChainError,
    clamp_value,
)


# ---------------------------------------------------------------------------
# 独立暴力参照：枚举所有长度 <=2 的影响路径并直接累加
# ---------------------------------------------------------------------------


def independent_bruteforce(edges, events, factions):
    """edges: {(src, dst): w}；events: [(faction, delta)]。返回传播前总量。"""
    direct = {f: 0.0 for f in factions}
    for faction, delta in events:
        direct[faction] += delta

    total = dict(direct)
    for src in factions:
        ds = direct[src]
        if ds == 0.0:
            continue
        for mid in factions:
            w1 = edges.get((src, mid), 0.0)
            if w1 == 0.0:
                continue
            total[mid] = total.get(mid, 0.0) + ds * w1  # 一阶
            for dst in factions:
                w2 = edges.get((mid, dst), 0.0)
                if w2 != 0.0:
                    total[dst] = total.get(dst, 0.0) + ds * w1 * w2  # 二阶
    return total


# ---------------------------------------------------------------------------
# 1. 矩阵维护 + 二阶传播，与逐对暴力累加一致（<=1e-9）
# ---------------------------------------------------------------------------


def test_second_order_chain_reachability():
    """a->b->c 链式结构下，c 必须收到二阶贡献 δ*w1*w2（仅一阶时 c 为 0）。"""
    m = FactionModel()
    m.influence("a", "b", 0.5)
    m.influence("b", "c", 0.5)
    m.apply("a", 10.0)

    # b 是一阶邻居：直接收到 10*0.5 = 5（b 自身无直接事件）
    assert m.raw_reputation("b") == pytest.approx(10.0 * 0.5, abs=1e-12)
    # c 是二阶邻居：只经 a->b->c 路径收到 10*0.5*0.5 = 2.5
    assert m.raw_reputation("c") == pytest.approx(10.0 * 0.5 * 0.5, abs=1e-12)
    assert m.reputation("c") != 0.0


@pytest.mark.parametrize("seed", list(range(20)))
def test_propagation_matches_independent_bruteforce(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 6)
    factions = [f"f{i}" for i in range(n)]

    edges = {}
    m = FactionModel()
    for _ in range(rng.randint(1, 14)):
        src, dst = rng.sample(factions, 2)
        w = round(rng.uniform(-0.9, 0.9), 4)
        if abs(w) < 1e-6:
            w = 0.37
        edges[(src, dst)] = w
        m.influence(src, dst, w)

    events = []
    for _ in range(rng.randint(1, 10)):
        faction = rng.choice(factions)
        delta = round(rng.uniform(-12.0, 12.0), 4)
        events.append((faction, delta))
        m.apply(faction, delta)

    names = m.factions()
    expected = independent_bruteforce(edges, events, names)

    # 矩阵传播结果（钳制前）与独立暴力参照逐项一致
    for f in names:
        assert m.raw_reputation(f) == pytest.approx(expected[f], abs=1e-9)

    # 模型内部“矩阵路线 vs 逐对暴力路线”的偏差同样 <= 1e-9
    assert m.propagation_error() <= 1e-9

    # 钳制后的声望等于对参照总量再钳制（本题数值不越界时与原值一致）
    for f in names:
        assert m.reputation(f) == pytest.approx(
            clamp_value(expected[f]), abs=1e-9
        )


def test_matrix_is_maintained_as_directed_structure():
    m = FactionModel()
    m.influence("a", "b", 0.5)
    m.influence("b", "a", 0.2)
    mat = m.matrix()
    assert mat[("a", "b")] == 0.5
    assert mat[("b", "a")] == 0.2
    names, dense = m.matrix_dense()
    assert names == ["a", "b"]
    assert dense[names.index("a")][names.index("b")] == 0.5


# ---------------------------------------------------------------------------
# 2. 钳制 [-100,100] 且钳制后可逆（保留原始值）
# ---------------------------------------------------------------------------


def test_clamp_upper_and_reversible():
    m = FactionModel()
    assert m.apply("a", 1000.0) is True
    assert m.reputation("a") == 100.0
    assert m.is_clamped("a") is True
    # 钳制只是视图：原始传播总量完整保留，可随时取回
    assert m.raw_reputation("a") == 1000.0
    assert m.unclamped_reputation("a") == 1000.0
    assert m.unclamp("a") == 1000.0
    # 重复读取稳定（可逆不破坏状态）
    assert m.reputation("a") == 100.0
    assert m.raw_reputation("a") == 1000.0


def test_clamp_lower_and_reversible():
    m = FactionModel()
    m.apply("a", -1000.0)
    assert m.reputation("a") == -100.0
    assert m.raw_reputation("a") == -1000.0


def test_clamp_in_range_is_identity_and_idempotent():
    m = FactionModel()
    m.apply("a", 42.5)
    assert m.reputation("a") == 42.5
    assert m.raw_reputation("a") == 42.5
    assert not m.is_clamped("a")

    assert clamp_value(250.0) == 100.0
    assert clamp_value(-250.0) == -100.0
    assert clamp_value(50.0, -10.0, 10.0) == 10.0
    assert clamp_value(clamp_value(999.0)) == 100.0
    assert clamp_value(7.5) == 7.5


# ---------------------------------------------------------------------------
# 3. 事件链按因果序应用 + 同事件重复应用幂等
# ---------------------------------------------------------------------------


def test_event_chain_applied_in_causal_order():
    m = FactionModel()
    m.influence("a", "b", 0.5)
    m.influence("b", "c", 0.5)

    # 故意按逆因果顺序登记，拓扑排序后仍应是 e1 -> e2 -> e3
    m.add_event("e3", "c", 2.0, depends_on=("e2",))
    m.add_event("e2", "b", 5.0, depends_on=("e1",))
    m.add_event("e1", "a", 10.0)

    newly = m.apply_chain()
    assert newly == ["e1", "e2", "e3"]
    assert m.event_order() == ["e1", "e2", "e3"]
    assert [e["id"] for e in m.event_chain()] == ["e1", "e2", "e3"]
    assert all(e["applied"] for e in m.event_chain())

    # 账本 + 二阶传播的最终数值（与独立公式一致）
    assert m.raw_reputation("a") == pytest.approx(10.0, abs=1e-12)
    assert m.raw_reputation("b") == pytest.approx(5.0 + 10.0 * 0.5, abs=1e-12)
    expected_c = 2.0 + 5.0 * 0.5 + 10.0 * 0.5 * 0.5
    assert m.raw_reputation("c") == pytest.approx(expected_c, abs=1e-12)


def test_same_event_repeated_apply_is_idempotent():
    m = FactionModel()
    assert m.apply("a", 1.0, event_id="dup") is True
    assert m.is_applied("dup") is True
    # 同一事件第二次应用：返回 False 且不产生第二次效果
    assert m.apply("a", 1.0, event_id="dup") is False
    assert m.apply("a", 1.0, event_id="dup") is False
    assert m.raw_reputation("a") == 1.0

    # 整条链重复执行幂等
    m.add_event("c1", "b", 3.0)
    assert m.apply_chain() == ["c1"]
    assert m.apply_chain() == []
    assert m.apply_chain() == []
    assert m.event_order() == ["dup", "c1"]
    assert m.raw_reputation("b") == 3.0


def test_apply_chain_accepts_tuple_events_with_dependencies():
    m = FactionModel()
    newly = m.apply_chain([
        ("x1", "a", 3.0),
        ("x2", "b", 4.0, ["x1"]),
        {"id": "x3", "faction": "c", "delta": 1.0, "depends_on": ["x2"]},
    ])
    assert newly == ["x1", "x2", "x3"]
    assert m.event_order() == ["x1", "x2", "x3"]


def test_chain_missing_dependency_and_cycle_raise():
    m = FactionModel()
    m.add_event("e1", "a", 1.0, depends_on=("ghost",))
    with pytest.raises(EventChainError):
        m.apply_chain()

    m2 = FactionModel()
    m2.add_event("c1", "a", 1.0, depends_on=("c2",))
    m2.add_event("c2", "b", 1.0, depends_on=("c1",))
    with pytest.raises(EventChainError):
        m2.apply_chain()


def test_anonymous_apply_always_effective_and_returns_bool():
    m = FactionModel()
    assert isinstance(m.apply("a", 1.0), bool)
    assert m.apply("a", 1.0) is True
    assert m.raw_reputation("a") == 2.0


# ---------------------------------------------------------------------------
# 4. 矩阵对称 / 非对称标记 + 迭代传播收敛（残差单调下降）
# ---------------------------------------------------------------------------


def test_symmetric_detection():
    m = FactionModel()
    m.influence("a", "b", 0.5)
    m.influence("b", "a", 0.5)
    assert m.is_symmetric() is True
    assert m.symmetric is True
    assert m.matrix_mode() == "symmetric"

    m2 = FactionModel()
    m2.influence("a", "b", 0.5)
    m2.influence("b", "a", 0.2)
    assert m2.is_symmetric() is False
    assert m2.asymmetric is False
    assert m2.matrix_mode() == "asymmetric-unflagged"
    m2.mark_asymmetric()
    assert m2.asymmetric is True
    assert m2.is_asymmetric() is True
    assert m2.matrix_mode() == "asymmetric-flagged"


def test_relax_residual_monotonic_symmetric_chain():
    m = FactionModel()
    m.influence("a", "b", 0.4)
    m.influence("b", "c", 0.4)
    m.apply("a", 10.0)

    history = m.relax(steps=50, tol=1e-12)
    assert len(history) >= 2
    # 残差单调不增（浮点容差）
    for prev, cur in zip(history, history[1:]):
        assert cur <= prev + 1e-12, history
    # 确实收敛到接近 0
    assert history[-1] < 1e-9
    assert m.residual() == pytest.approx(history[-1], abs=1e-15)
    assert m.converged(tol=1e-9) is True
    assert m.convergence_history() == history


def test_relax_residual_monotonic_flagged_asymmetric():
    m = FactionModel(asymmetric=True)
    # 非对称双向环，谱半径 < 1，压缩收敛
    m.influence("a", "b", 0.5)
    m.influence("b", "a", 0.2)
    m.apply("a", 10.0)

    history = m.relax(steps=200, tol=1e-12)
    assert len(history) >= 5
    for prev, cur in zip(history, history[1:]):
        assert cur <= prev * (1.0 + 1e-12) + 1e-12, history
    assert history[-1] < 1e-9


def test_fresh_model_residual_and_factions_types():
    m = FactionModel()
    assert isinstance(m.residual(), float)
    assert m.residual() == 0.0
    assert isinstance(m.factions(), list)
    assert m.factions() == []
    assert isinstance(m.reputation("ghost"), float)
    assert m.reputation("ghost") == 0.0
    assert m.factions() == ["ghost"]


# ---------------------------------------------------------------------------
# 5. 非法阵营名与非法影响系数可区分报错
# ---------------------------------------------------------------------------


def test_bad_faction_names_raise_distinct_error():
    m = FactionModel()
    for bad_name in ("", None, 123, b"a", ["a"]):
        with pytest.raises(FactionNameError) as exc:
            m.apply(bad_name, 1.0)
        assert exc.value.code == "BAD_FACTION_NAME"
        assert "阵营名" in str(exc.value) or "faction name" in str(exc.value)

    with pytest.raises(FactionNameError):
        m.influence("", "b", 0.5)
    with pytest.raises(FactionNameError):
        m.influence("a", None, 0.5)


def test_bad_coefficients_raise_distinct_error():
    m = FactionModel()
    for bad_w in (2.0, -2.0, 1.5, float("nan"), float("inf"), -float("inf"),
                  "0.5", None, [0.5]):
        with pytest.raises(InfluenceCoefficientError) as exc:
            m.influence("a", "b", bad_w)
        assert exc.value.code == "BAD_INFLUENCE_COEFFICIENT"
        assert "影响系数" in str(exc.value) or "coefficient" in str(exc.value)


def test_bad_deltas_raise_event_error():
    m = FactionModel()
    for bad_d in (float("nan"), float("inf"), -float("inf"), "10", None):
        with pytest.raises(EventError) as exc:
            m.apply("a", bad_d)
        assert exc.value.code == "BAD_EVENT"


def test_error_types_are_value_errors_and_distinguishable():
    assert issubclass(FactionNameError, ValueError)
    assert issubclass(InfluenceCoefficientError, ValueError)
    assert issubclass(EventError, ValueError)
    assert FactionNameError is not InfluenceCoefficientError
    # 同名输入同时非法时，名字校验先于系数校验
    with pytest.raises(FactionNameError):
        FactionModel().influence("", "", 2.0)


def test_failed_validation_does_not_mutate_state():
    m = FactionModel()
    m.influence("a", "b", 0.5)
    before = m.matrix()
    with pytest.raises(InfluenceCoefficientError):
        m.influence("a", "b", 2.0)
    assert m.matrix() == before
    with pytest.raises(EventError):
        m.apply("a", float("nan"))
    assert m.raw_reputation("a") == 0.0


# ---------------------------------------------------------------------------
# 6. 确定性
# ---------------------------------------------------------------------------


def test_deterministic_sequence():
    def run():
        m = FactionModel()
        m.influence("a", "b", 0.5)
        m.influence("b", "c", -0.3)
        m.apply("a", 5.0)
        m.apply("b", 2.0, event_id="e1")
        return (
            m.factions(),
            {f: m.reputation(f) for f in m.factions()},
            m.event_order(),
        )

    assert run() == run()


# ---------------------------------------------------------------------------
# 7. 性能：10 万次操作
# ---------------------------------------------------------------------------


def test_100k_mixed_ops_under_500ms():
    m = FactionModel()
    edges = [
        ("a", "b", 0.5), ("b", "c", 0.4), ("c", "d", 0.3),
        ("d", "e", 0.2), ("a", "c", 0.25), ("b", "d", 0.15),
        ("e", "a", 0.1), ("c", "e", 0.2),
    ]
    for src, dst, w in edges:
        m.influence(src, dst, w)
    m.apply("a", 1.0)
    m.reputation("a")  # 触发一次全量计算，后续走增量缓存

    n = 100_000
    start = time.perf_counter()
    for _ in range(n):
        m.apply("a", 1.0)
        m.reputation("a")
        m.residual()
        m.factions()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 500.0, f"10 万次混合操作耗时 {elapsed_ms:.1f} ms，超过 500 ms"


def test_100k_unique_event_ids_under_500ms():
    """带唯一 event_id 的 apply 不得因已应用 id 线性扫描而退化为 O(n²)。

    直接 apply 传 event_id 会记录进应用顺序表；若用 list 做成员检查，
    10 万次唯一 id 的复杂度为 O(n²)，本机实测约 20 s（应 < 500 ms）。
    """
    m = FactionModel()
    names = ["a", "b", "c", "d", "e"]
    n = 100_000
    start = time.perf_counter()
    for i in range(n):
        assert m.apply(names[i % 5], 0.5, event_id=f"e{i}") is True
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 500.0, f"10 万次唯一 event_id apply 耗时 {elapsed_ms:.1f} ms，超过 500 ms"
    # 应用顺序表恰为全部唯一 id，无重复
    order = m.event_order()
    assert len(order) == n and len(set(order)) == n


def test_reapplying_unique_event_ids_stays_idempotent():
    """大规模事件 id 下幂等语义不变：第二次应用全部返回 False 且总量不变。"""
    m = FactionModel()
    names = ["a", "b", "c"]
    for i in range(2_000):
        m.apply(names[i % 3], 1.0, event_id=f"e{i}")
    before = {f: m.reputation(f) for f in m.factions()}
    for i in range(2_000):
        assert m.apply(names[i % 3], 1.0, event_id=f"e{i}") is False
    after = {f: m.reputation(f) for f in m.factions()}
    assert before == after
    assert len(m.event_order()) == 2_000


# ---------------------------------------------------------------------------
# 8. 仅使用标准库
# ---------------------------------------------------------------------------


def test_stdlib_only_imports():
    import pathlib

    core_path = pathlib.Path(factionmodel.__file__).parent / "core.py"
    source = core_path.read_text(encoding="utf-8")
    forbidden = ("import numpy", "import scipy", "import pandas", "import torch",
                 "import requests", "import networkx")
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            for bad in forbidden:
                assert not stripped.startswith(bad), f"发现非标准库依赖: {line}"


# ---------------------------------------------------------------------------
# 9. 评审修复回归：大规模累加精度、残差隔离、依赖简写、链原子性、压缩界
# ---------------------------------------------------------------------------


def test_large_scale_accumulation_matches_oracle_without_drift():
    """2 万次同事件后，从聚合账本重算的传播量仍与独立暴力参照 <=1e-9。"""
    m = FactionModel()
    edges = {("a", "b"): 0.5, ("b", "c"): 0.4, ("a", "c"): 0.25}
    for (src, dst), w in edges.items():
        m.influence(src, dst, w)
    n = 20_000
    for _ in range(n):
        m.apply("a", 1.0)

    names = m.factions()
    expected = independent_bruteforce(edges, [("a", 1.0)] * n, names)
    for f in names:
        assert m.raw_reputation(f) == pytest.approx(expected[f], abs=1e-9)
    assert m.propagation_error() <= 1e-9


def test_reputation_read_does_not_clobber_convergence_residual():
    """读取声望是纯视图操作，不得改写松弛残差 / 收敛判定。"""
    m = FactionModel()
    m.influence("a", "b", 0.5)
    m.influence("b", "a", 0.2)
    m.apply("a", 10.0)
    history = m.relax(steps=200, tol=1e-12)
    last = m.residual()
    assert m.converged(tol=1e-9) is True

    assert isinstance(m.reputation("a"), float)
    assert isinstance(m.raw_reputation("b"), float)
    assert m.residual() == last
    assert m.convergence_history() == history
    assert m.converged(tol=1e-9) is True


def test_string_depends_on_is_single_dependency():
    """depends_on 传字符串表示单个依赖 id，而不是被拆成字符。"""
    m = FactionModel()
    m.add_event("e0", "a", 1.0)
    m.add_event("e1", "b", 2.0, depends_on="e0")
    assert m.apply_chain() == ["e0", "e1"]
    assert m.event_order() == ["e0", "e1"]
    assert m.event_chain()[1]["depends_on"] == ["e0"]


def test_invalid_inline_chain_raises_before_any_application():
    m = FactionModel()
    with pytest.raises(EventError):
        m.apply_chain([
            ("ok1", "a", 1.0),
            {"id": "bad", "faction": "b", "delta": float("nan"),
             "depends_on": ["ok1"]},
        ])
    assert m.event_order() == []
    assert m.applied_event_ids() == []
    assert m.pending_events() == []
    assert m.raw_reputation("a") == 0.0


def test_contraction_norm_is_row_abs_sum():
    m = FactionModel()
    m.influence("a", "b", 0.4)
    m.influence("b", "c", 0.4)
    assert m.contraction_norm() == pytest.approx(0.4)

    m2 = FactionModel()
    m2.influence("a", "b", 0.9)
    m2.influence("a", "c", 0.9)
    assert m2.contraction_norm() == pytest.approx(1.8)


def test_max_hops_config_is_honored():
    m1 = FactionModel(max_hops=1)
    m1.influence("a", "b", 0.5)
    m1.influence("b", "c", 0.5)
    m1.apply("a", 10.0)
    # 只传播一跳：c 收不到二阶路径贡献
    assert m1.raw_reputation("c") == 0.0
    assert m1.raw_reputation("b") == pytest.approx(5.0, abs=1e-12)

    m2 = FactionModel(max_hops=2)
    m2.influence("a", "b", 0.5)
    m2.influence("b", "c", 0.5)
    m2.apply("a", 10.0)
    assert m2.raw_reputation("c") == pytest.approx(2.5, abs=1e-12)
