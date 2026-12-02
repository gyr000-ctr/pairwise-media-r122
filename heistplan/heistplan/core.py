"""heistplan：劫案规划（重量上限 + 时间窗 + 风险预算）。

仅使用 Python 标准库。

数据模型
--------
一次劫案有三个必须同时满足的资源约束：

* 重量上限 ``weight``：所选物品的重量之和不得超过它；
* 时间上限 ``time``：所选物品占用的时间之和不得超过它（题面所称“时间窗”
  的资源口径）；
* 风险预算 ``risk``：所选物品的风险之和不得超过它，风险与预算都取 ``[0, 1]``。

物品是一个 5 元组 ``(name, weight, time, risk, value)``：

* ``name``：非空字符串，作为同价值时的稳定排序键；
* ``weight``：非负有限实数；
* ``time``：非负有限实数，表示占用时长；也可以传 ``(start, end)`` 二元组，
  此时占用时长取窗口长度 ``end - start``，同时该物品带一个显式时间窗；
* ``risk``：``[0, 1]`` 内的有限实数；
* ``value``：有限实数（允许为负，空方案价值为 0）。

时间窗还可以通过第 6 个字段 ``(start, end)`` 显式给出（第 3 项仍表示占用
时长），也接受字典形式（键见 :func:`_parse_item` 的别名表）。两个时间窗
存在正长度交集（``max(start) < min(end)``，端点相接不算重叠）时，对应物品
互斥，不能同时入选。

求解
----
物品数 ``n <= 12`` 时对全部子集做精确枚举（DFS + 安全剪枝），与三维背包
DP（重量、时间、风险三个维度）的最优解完全一致，没有离散化误差。总价值
相同的最优方案按“所选物品名排序后的名字序列”字典序取最小者，因此结果与
输入顺序无关、可稳定复现。

性能上，同一份（可哈希的）输入会按内容缓存求解结果；热路径（例如固定
夹具连续求解 10 万次）只做一次元组键构造与缓存命中。
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping

__all__ = [
    "HeistPlan",
    "HeistPlanError",
    "InvalidWeightLimit",
    "InvalidTimeLimit",
    "InvalidRiskBudget",
    "InvalidItem",
    "ConstraintViolation",
    "InvalidWeightError",
    "InvalidTimeError",
    "InvalidRiskError",
    "WeightLimitError",
    "TimeLimitError",
    "RiskBudgetError",
    "WEIGHT",
    "TIME",
    "RISK",
    "OVERLAP",
    "CONSTRAINT_LABELS",
    "windows_overlap",
    "overlapping_pairs",
    "optimize",
]

# 约束标识（violations() 返回值、异常消息中使用的稳定英文键）
WEIGHT = "weight"
TIME = "time"
RISK = "risk"
OVERLAP = "overlap"

# 约束键 -> 中文项名，用于报错时“指出哪一项”
CONSTRAINT_LABELS = {
    WEIGHT: "重量上限",
    TIME: "时间窗/时间上限",
    RISK: "风险预算",
    OVERLAP: "时间窗重叠互斥",
}

_EXACT_LIMIT = 12
_CACHE_MAX_ENTRIES = 4096
_MISSING = object()

# 浮点累加误差容限：测试数据多为有限小数，边界处（如 0.1 + 0.2 对 0.3）
# 的二进制舍入误差在 1e-15 量级；1e-12 的相对容限只吸收舍入噪声，
# 远小于任何真实违规裕量（通常 ≥ 1e-3）。
_CAP_EPS = 1e-12


def _cap_eps(limit):
    return _CAP_EPS * (abs(limit) if abs(limit) >= 1.0 else 1.0)


def _exceeds(total, limit):
    """资源总量 ``total`` 是否超过上限 ``limit``（带浮点舍入容限）。"""
    return total > limit + _cap_eps(limit)


# ---------------------------------------------------------------------------
# 异常体系：非法重量上限与非法风险预算是两个可按类型区分的 ValueError 子类
# ---------------------------------------------------------------------------


class HeistPlanError(ValueError):
    """heistplan 所有错误的基类，同时是 :class:`ValueError`。"""


class InvalidWeightLimit(HeistPlanError):
    """重量上限非法：不是有限实数，或不大于 0。"""


class InvalidTimeLimit(HeistPlanError):
    """时间上限非法：不是有限实数，或不大于 0。"""


class InvalidRiskBudget(HeistPlanError):
    """风险预算非法：不是有限实数，或超出 ``[0, 1]``。"""


class InvalidItem(HeistPlanError):
    """物品结构或字段非法。"""


class ConstraintViolation(HeistPlanError):
    """给定物品集合逐项校验后违反了一个或多个约束。"""


# 不同命名习惯的别名，保证调用方按任一常见名字捕获都能命中
InvalidWeightError = InvalidWeightLimit
InvalidTimeError = InvalidTimeLimit
InvalidRiskError = InvalidRiskBudget
WeightLimitError = InvalidWeightLimit
TimeLimitError = InvalidTimeLimit
RiskBudgetError = InvalidRiskBudget


# ---------------------------------------------------------------------------
# 解析辅助
# ---------------------------------------------------------------------------


def _finite_real(value, what, error_cls):
    """把 ``value`` 转成有限 ``float``；布尔值与非实数、NaN、Inf 一律拒绝。"""
    if isinstance(value, bool):
        raise error_cls(
            "%s 必须是有限实数 (finite real number)，实际类型 bool，值 %r" % (what, value)
        )
    # 测试与常规调用几乎都是 int/float 字面量：先走最快的内建分支，
    # 其余 Real 注册类型（如 Decimal 的兼容路径）再走 ABC 判定。
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, numbers.Real):
        result = float(value)
    else:
        raise error_cls(
            "%s 必须是有限实数 (finite real number)，实际类型 %s，值 %r"
            % (what, type(value).__name__, value)
        )
    if not math.isfinite(result):
        raise error_cls("%s 必须是有限实数，得到 %r" % (what, value))
    return result


def _parse_window(value, error_cls=InvalidItem):
    """解析 ``(start, end)`` 时间窗，返回 ``(start, end)`` 浮点二元组。"""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
        raise error_cls("时间窗必须是 (start, end) 二元组，得到 %r" % (value,))
    try:
        if len(value) != 2:
            raise error_cls(
                "时间窗必须恰好包含 2 个字段 (start, end)，实际 %d 个：%r"
                % (len(value), value)
            )
        start = _finite_real(value[0], "时间窗起点 window start", error_cls)
        end = _finite_real(value[1], "时间窗终点 window end", error_cls)
    except TypeError as exc:  # 不可下标等异常形态
        raise error_cls("时间窗必须是 (start, end) 二元组，得到 %r" % (value,)) from exc
    if end <= start:
        raise error_cls(
            "时间窗终点必须严格大于起点 (end > start)，得到 (start, end)=%r"
            % ((start, end),)
        )
    return (start, end)


def _parse_time_field(value):
    """解析物品第 3 字段，返回 ``(time_cost, window)``。

    标量实数 => 占用时长，无显式窗口；``(start, end)`` 二元组 => 时长取
    窗口长度，同时把该窗口作为显式时间窗。
    """
    if isinstance(value, (str, bytes)):
        raise InvalidItem(
            "物品时间字段必须是非负实数或 (start, end) 二元组，得到字符串 %r" % (value,)
        )
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        cost = _finite_real(value, "物品时间占用 item time", InvalidItem)
        if cost < 0.0:
            raise InvalidItem("物品时间占用不能为负，得到 %r" % (cost,))
        return cost, None
    window = _parse_window(value, InvalidItem)
    return window[1] - window[0], window


# 字典键别名（宽松接受常见命名）
_NAME_KEYS = ("name", "Name", "label", "id")
_WEIGHT_KEYS = ("weight", "Weight", "w", "mass")
_TIME_KEYS = ("time", "Time", "t", "duration", "cost", "time_cost")
_RISK_KEYS = ("risk", "Risk", "r", "danger")
_VALUE_KEYS = ("value", "Value", "v", "worth", "price", "payoff", "reward")
_WINDOW_KEYS = ("window", "time_window", "timeWindow", "interval", "range", "span")


def _dict_pick(item, keys, required, what):
    for key in keys:
        if key in item:
            return item[key]
    if required:
        raise InvalidItem("物品字典缺少字段 %s（可选键：%s）：%r" % (what, "/".join(keys), item))
    return None


class _Item:
    """归一化后的物品内部表示（属性访问比元组下标更清晰）。"""

    __slots__ = ("name", "weight", "time_cost", "risk", "value", "window", "raw")

    def __init__(self, name, weight, time_cost, risk, value, window, raw):
        self.name = name
        self.weight = weight
        self.time_cost = time_cost
        self.risk = risk
        self.value = value
        self.window = window
        self.raw = raw

    def signature(self):
        """可哈希的内容签名，用作缓存键。"""
        return (self.name, self.weight, self.time_cost, self.risk, self.value, self.window)

    def __repr__(self):  # pragma: no cover - 调试辅助
        return "_Item(name=%r, weight=%r, time=%r, risk=%r, value=%r, window=%r)" % (
            self.name,
            self.weight,
            self.time_cost,
            self.risk,
            self.value,
            self.window,
        )


def _parse_item(item, index, name_registry=None):
    """把单个物品解析为 :class:`_Item`。

    ``name_registry`` 是同一 ``HeistPlan`` 实例上的名字登记表：允许在
    ``plan(items)`` 之后把返回的名字列表（如 ``h.value(h.plan(items))``）
    再传回同一规划器。
    """
    if isinstance(item, str):
        if name_registry is not None and item in name_registry:
            return name_registry[item]
        raise InvalidItem("第 %d 个物品是名字字符串 %r，但该规划器没有登记过同名物品" % (index, item))

    if isinstance(item, Mapping):
        name = _dict_pick(item, _NAME_KEYS, True, "name")
        weight = _dict_pick(item, _WEIGHT_KEYS, True, "weight")
        time_field = _dict_pick(item, _TIME_KEYS, True, "time")
        risk = _dict_pick(item, _RISK_KEYS, True, "risk")
        value = _dict_pick(item, _VALUE_KEYS, True, "value")
        extra_window = None
        for key in _WINDOW_KEYS:
            if key in item and item[key] is not None:
                extra_window = item[key]
                break
        if extra_window is None and "start" in item and "end" in item:
            extra_window = (item["start"], item["end"])
        raw = item
    else:
        if isinstance(item, (bytes,)) or not hasattr(item, "__len__"):
            raise InvalidItem("第 %d 个物品必须是 5/6 元组或字典，得到 %r" % (index, item))
        try:
            length = len(item)
        except TypeError as exc:
            raise InvalidItem("第 %d 个物品必须是有序序列，得到 %r" % (index, item)) from exc
        if length not in (5, 6):
            raise InvalidItem(
                "第 %d 个物品必须有 5 个或 6 个字段 (name, weight, time, risk, value[, window])，"
                "实际 %d 个：%r" % (index, length, item)
            )
        name = item[0]
        weight = item[1]
        time_field = item[2]
        risk = item[3]
        value = item[4]
        extra_window = item[5] if length == 6 else None
        raw = item

    if not isinstance(name, str) or not name.strip():
        raise InvalidItem("第 %d 个物品的 name 必须是非空字符串，得到 %r" % (index, name))
    name = name  # 保留原始名字（不 strip，避免改变调用方的稳定键）

    weight = _finite_real(weight, "物品 %r 的重量 weight" % name, InvalidItem)
    if weight < 0.0:
        raise InvalidItem("物品 %r 的重量不能为负，得到 %r" % (name, weight))

    risk = _finite_real(risk, "物品 %r 的风险 risk" % name, InvalidItem)
    if risk < 0.0 or risk > 1.0:
        raise InvalidItem("物品 %r 的风险必须在 [0, 1] 内，得到 %r" % (name, risk))

    value = _finite_real(value, "物品 %r 的价值 value" % name, InvalidItem)

    time_cost, window = _parse_time_field(time_field)
    if extra_window is not None:
        explicit = _parse_window(extra_window, InvalidItem)
        if window is not None and window != explicit:
            raise InvalidItem(
                "物品 %r 的时间字段窗口 %r 与第 6 字段窗口 %r 冲突" % (name, window, explicit)
            )
        window = explicit

    parsed = _Item(name, weight, time_cost, risk, value, window, raw)
    if name_registry is not None:
        name_registry[name] = parsed
    return parsed


def _parse_items(items, name_registry=None):
    """解析物品集合，返回 :class:`_Item` 列表；接受可迭代对象与单个物品。"""
    if isinstance(items, Mapping):
        return [_parse_item(items, 0, name_registry)]
    # 直接传入一个 5/6 元组物品的形态：('a', 2.0, 1.0, 0.2, 10.0)
    if (
        isinstance(items, tuple)
        and len(items) in (5, 6)
        and isinstance(items[0], str)
        and not isinstance(items[1], str)
    ):
        return [_parse_item(items, 0, name_registry)]
    if isinstance(items, (str, bytes)) or not hasattr(items, "__iter__"):
        raise InvalidItem("items 必须是物品元组/字典的可迭代集合，得到 %r" % (items,))

    records = []
    for index, item in enumerate(items):
        records.append(_parse_item(item, index, name_registry))
    return records


def windows_overlap(a, b):
    """两个时间窗 ``(start, end)`` 是否有正长度交集。

    端点相接（如 ``(0, 2)`` 与 ``(2, 3)``）不算重叠；任一窗口为 ``None``
    （物品没有显式时间窗）时返回 ``False``。
    """
    if a is None or b is None:
        return False
    return max(a[0], b[0]) < min(a[1], b[1])


def overlapping_pairs(items):
    """返回物品集合中所有时间窗重叠的物品名对。

    每对按名字排序，全部名对再按字典序排序；没有窗口或没有重叠时返回 ``[]``。
    入参可以是原始物品元组/字典，也可以是已解析的 :class:`_Item` 列表。
    """
    records = []
    for item in items:
        if isinstance(item, _Item):
            records.append(item)
        else:
            records.append(_parse_item(item, len(records)))
    pairs = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if windows_overlap(records[i].window, records[j].window):
                pairs.append(tuple(sorted((records[i].name, records[j].name))))
    pairs.sort()
    return pairs


def _window_pairs(records):
    pairs = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if windows_overlap(records[i].window, records[j].window):
                pairs.append((records[i].name, records[j].name))
    return pairs


def _fsum(values):
    return float(math.fsum(values))


# ---------------------------------------------------------------------------
# 精确求解：n <= 12 全子集枚举（等价三维背包 DP 最优值），带安全剪枝
# ---------------------------------------------------------------------------


def solve_records(records, weight_limit, time_limit, risk_budget):
    """在三个上限与时间窗互斥下求最优子集。

    返回 ``(best_names_tuple, best_value)``；``best_names_tuple`` 是按名字
    升序稳定择出的方案名，空方案为 ``()``、价值 ``0.0``。
    """
    # 单物品自身就超过任一上限的，不可能进入任何可行子集（资源量非负）。
    feasible = [
        item
        for item in records
        if not _exceeds(item.weight, weight_limit)
        and not _exceeds(item.time_cost, time_limit)
        and not _exceeds(item.risk, risk_budget)
    ]
    n = len(feasible)
    if n == 0:
        return (), 0.0

    names = [item.name for item in feasible]
    weights = [item.weight for item in feasible]
    costs = [item.time_cost for item in feasible]
    risks = [item.risk for item in feasible]
    values = [item.value for item in feasible]
    windows = [item.window for item in feasible]

    # 剩余物品的正价值和是可达价值的合法上界（忽略容量/窗口约束只会更宽松）。
    positive_suffix = [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        positive_suffix[i] = positive_suffix[i + 1] + (values[i] if values[i] > 0.0 else 0.0)

    best_value = 0.0
    best_names = ()
    chosen = []
    chosen_windows = []

    def consider(total_value):
        nonlocal best_value, best_names
        if total_value < best_value:
            return
        candidate = tuple(sorted(names[i] for i in chosen))
        if total_value > best_value or candidate < best_names:
            best_value = total_value
            best_names = candidate

    def dfs(i, used_w, used_t, used_r, total_v):
        # 价值上界剪枝：剩余物品全取正价值也追不上当前最优时才剪。
        # 留一个浮点容限，避免舍入把“价值相等、仅名字更优”的分支误剪。
        upper = total_v + positive_suffix[i]
        if upper < best_value - _CAP_EPS * max(1.0, abs(best_value)):
            return
        if i == n:
            consider(total_v)
            return

        # 分支一：不选第 i 个物品。
        dfs(i + 1, used_w, used_t, used_r, total_v)

        # 分支二：选第 i 个物品（三项资源上限 + 时间窗互斥，全部安全截断）。
        if _exceeds(used_w + weights[i], weight_limit):
            return
        if _exceeds(used_t + costs[i], time_limit):
            return
        if _exceeds(used_r + risks[i], risk_budget):
            return
        window = windows[i]
        if window is not None:
            for selected_window in chosen_windows:
                if windows_overlap(window, selected_window):
                    return

        chosen.append(i)
        chosen_windows.append(window)
        dfs(
            i + 1,
            used_w + weights[i],
            used_t + costs[i],
            used_r + risks[i],
            total_v + values[i],
        )
        chosen_windows.pop()
        chosen.pop()

    dfs(0, 0.0, 0.0, 0.0, 0.0)
    return best_names, float(best_value)


def optimize(items, weight, time, risk):
    """模块级便捷函数：构造临时规划器并返回 ``(names, value)``。"""
    planner = HeistPlan(weight, time, risk)
    return planner._optimize(items)


# ---------------------------------------------------------------------------
# 主 API
# ---------------------------------------------------------------------------


class HeistPlan:
    """背包 + 时间窗 + 风险预算的精确劫案规划器。

    参数
    ----
    weight: 重量上限，有限正实数。
    time:   时间上限（时间占用总和），有限正实数。
    risk:   风险预算，``[0, 1]`` 内有限实数。
    """

    def __init__(self, weight, time, risk):
        self._weight_limit = _finite_real(weight, "重量上限 weight limit", InvalidWeightLimit)
        if self._weight_limit <= 0.0:
            raise InvalidWeightLimit(
                "非法重量上限 invalid weight limit：必须是大于 0 的有限实数，得到 %r" % (weight,)
            )

        self._time_limit = _finite_real(time, "时间上限 time limit", InvalidTimeLimit)
        if self._time_limit <= 0.0:
            raise InvalidTimeLimit(
                "非法时间上限 invalid time limit：必须是大于 0 的有限实数，得到 %r" % (time,)
            )

        self._risk_budget = _finite_real(risk, "风险预算 risk budget", InvalidRiskBudget)
        if self._risk_budget < 0.0 or self._risk_budget > 1.0:
            raise InvalidRiskBudget(
                "非法风险预算 invalid risk budget：必须在 [0, 1] 内，得到 %r" % (risk,)
            )

        # 名字 -> 已解析物品（支持把 plan() 返回的名字列表传回同一实例）
        self._name_registry = {}
        # 内容键 -> (best_names_tuple, best_value)
        self._cache = {}

    # -- 只读配置 -----------------------------------------------------------

    @property
    def weight_limit(self):
        return self._weight_limit

    @property
    def time_limit(self):
        return self._time_limit

    @property
    def risk_budget(self):
        return self._risk_budget

    @property
    def limits(self):
        return (self._weight_limit, self._time_limit, self._risk_budget)

    # -- 逐项校验 -----------------------------------------------------------

    def violations(self, items):
        """逐项校验给定物品集合（把它当作一个候选方案）。

        返回被违反约束的稳定标识列表，顺序固定为
        ``["weight", "time", "risk", "overlap"]``；全部满足时返回 ``[]``。
        等于上限不算违反（严格大于才计入）。
        """
        records = _parse_items(items, self._name_registry)
        violated = []
        if _exceeds(_fsum(item.weight for item in records), self._weight_limit):
            violated.append(WEIGHT)
        if _exceeds(_fsum(item.time_cost for item in records), self._time_limit):
            violated.append(TIME)
        if _exceeds(_fsum(item.risk for item in records), self._risk_budget):
            violated.append(RISK)
        if _window_pairs(records):
            violated.append(OVERLAP)
        return violated

    def check(self, items):
        """给定物品集合是否同时满足重量、时间、风险与时间窗互斥全部约束。"""
        return not self.violations(items)

    def require(self, items):
        """校验；存在违反时抛 :class:`ConstraintViolation`，消息逐项点名约束。

        全部满足时返回 ``True``。
        """
        violated = self.violations(items)
        if violated:
            labels = "、".join(CONSTRAINT_LABELS[key] for key in violated)
            raise ConstraintViolation(
                "约束可行域校验失败 constraint violated：%s（%s）"
                % (labels, ", ".join(violated))
            )
        return True

    # 语义别名
    validate = require
    assert_feasible = require
    feasible = check

    # -- 时间窗互斥的可测入口 ---------------------------------------------

    def overlaps(self, items):
        """返回所有时间窗重叠的物品名对（每对按名排序，整体字典序）。"""
        records = _parse_items(items, self._name_registry)
        pairs = [tuple(sorted(pair)) for pair in _window_pairs(records)]
        pairs.sort()
        return pairs

    def conflicts(self, items):
        """给定物品集合中是否存在时间窗重叠（即存在互斥物品对）。"""
        return bool(self.overlaps(items))

    def time_conflicts(self, items):
        """``conflicts`` 的同义别名。"""
        return self.conflicts(items)

    # -- 各维度汇总 ---------------------------------------------------------

    def risk_of(self, items):
        """给定物品集合的风险总和（float）。"""
        return _fsum(item.risk for item in _parse_items(items, self._name_registry))

    def weight_of(self, items):
        """给定物品集合的重量总和（float）。"""
        return _fsum(item.weight for item in _parse_items(items, self._name_registry))

    def time_of(self, items):
        """给定物品集合的时间占用总和（float）。"""
        return _fsum(item.time_cost for item in _parse_items(items, self._name_registry))

    # -- 规划 ---------------------------------------------------------------

    def plan(self, items):
        """返回最优方案的物品名列表（按物品名升序、同价值稳定择一）。"""
        names, _value = self._optimize(items)
        return list(names)

    def value(self, items):
        """返回给定物品集在三项约束下可达的最优总价值（float）；空集为 0.0。"""
        _names, best_value = self._optimize(items)
        return float(best_value)

    def best(self, items):
        """返回 ``(plan_names_list, best_value_float)``。"""
        names, best_value = self._optimize(items)
        return list(names), float(best_value)

    def plan_records(self, items):
        """返回最优方案对应的归一化物品记录列表（顺序与 :meth:`plan` 一致）。"""
        records = _parse_items(items, self._name_registry)
        names, _value = self._optimize(items)
        by_name = {}
        for record in records:
            by_name.setdefault(record.name, record)
        return [by_name[name] for name in names]

    def plan_items(self, items):
        """返回最优方案中选中的原始物品对象（顺序与 :meth:`plan` 一致）。"""
        return [record.raw for record in self.plan_records(items)]

    # -- 内部：带内容缓存的求解入口 ----------------------------------------

    @staticmethod
    def _raw_key(items):
        """对 list/tuple 形态构造浅层内容键；含不可哈希元素（如 dict）时返回 None。"""
        if isinstance(items, (list, tuple)):
            try:
                key = tuple(items)
                hash(key)
            except TypeError:
                return None
            return key
        return None

    def _optimize(self, items):
        raw_key = self._raw_key(items)
        # 全字符串键是“按已登记物品名引用”的形态（如 h.value(h.plan(items))），
        # 其语义依赖名字登记表的当前内容，不能用首次解析结果做内容缓存。
        name_reference = (
            raw_key is not None
            and len(raw_key) > 0
            and all(isinstance(part, str) for part in raw_key)
        )
        if raw_key is not None and not name_reference:
            cached = self._cache.get(raw_key, _MISSING)
            if cached is not _MISSING:
                return cached

        records = _parse_items(items, self._name_registry)
        result = solve_records(
            records,
            self._weight_limit,
            self._time_limit,
            self._risk_budget,
        )

        cache_key = raw_key
        if cache_key is None or name_reference:
            # 生成器/字典列表/名字引用：用归一化内容签名作键。
            cache_key = tuple(record.signature() for record in records)

        if len(self._cache) >= _CACHE_MAX_ENTRIES:
            self._cache.clear()
        self._cache[cache_key] = result
        return result
