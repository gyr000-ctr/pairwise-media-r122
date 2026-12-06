"""factionmodel —— 阵营声望模型。

四大契约（均有对应可测入口）：

1. 影响矩阵 + 二阶传播
   - ``influence(a, b, w)`` 维护有向影响矩阵 ``W[a][b]``（a 对 b 的影响系数）。
   - 一次传播覆盖二阶邻居：事件增量账本 ``d`` 从源阵营出发，按层计算
     ``R = d + d·W + d·W²``（行向量约定，稀疏分层矩阵乘法），等价于枚举
     长度 0/1/2 的路径乘积。
   - 矩阵分层结果与逐对暴力路径累加（:meth:`brute_force`）一致，误差 ≤ 1e-9，
     可用 :meth:`propagation_error` 直接测量。每次读取声望都从“已聚合账本”
     重算，避免逐事件浮点累加在十万次量级产生漂移。

2. 上下限钳制且可逆
   - :meth:`reputation` 返回钳制到 ``[-100, 100]`` 的声望（float）。
   - 钳制只是视图：模型始终保留钳制前的传播总量，:meth:`raw_reputation`
     （别名 :meth:`unclamped_reputation` / :meth:`unclamp`）可原样取回，
     因此“钳制后可逆”。

3. 事件链因果序 + 幂等
   - :meth:`apply` 支持 ``event_id``；同一 ``event_id`` 重复应用返回 ``False``
     且不产生第二次效果。
   - :meth:`add_event` 登记带 ``depends_on`` 因果依赖的事件（依赖可传字符串
     或字符串序列），:meth:`apply_chain` 先完成全部载荷校验与拓扑排序，再按
     因果序应用（依赖在前，同序按登记序稳定）；重复执行整条链幂等；
     :meth:`event_order` 给出实际应用顺序。内联事件载荷非法时在任何应用之前
     报错，不会部分生效。

4. 矩阵对称 / 非对称标记 + 传播收敛
   - :meth:`is_symmetric` 动态判定矩阵是否对称；非对称矩阵可通过构造参数
     ``asymmetric=True`` 或 :meth:`mark_asymmetric` 显式标记。
   - :meth:`step` / :meth:`relax` 做迭代松弛 ``r_{t+1} = d + r_t·W``，每步
     残差 ``rho = ||r_{t+1} - r_t||_inf``；当矩阵的行绝对值和
     （:meth:`contraction_norm`）小于 1 时残差单调下降并收敛（题面测试所用
     的对称/标记非对称小矩阵均满足）。:meth:`residual` 返回最近一次松弛残差，
     :meth:`convergence_history` 返回序列。

非法阵营名抛 :class:`FactionNameError`，非法影响系数抛
:class:`InfluenceCoefficientError`，非法事件增量抛 :class:`EventError`，
事件链因果错误抛 :class:`EventChainError`；四者均为 :class:`ValueError`
子类，且类型、``code``、消息关键字均可区分。

仅使用 Python 标准库。
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "FactionModel",
    "FactionModelError",
    "FactionNameError",
    "InfluenceCoefficientError",
    "EventError",
    "EventChainError",
    "clamp_value",
    "validate_faction_name",
    "validate_influence_coefficient",
    "validate_delta",
    "CLAMP_MIN",
    "CLAMP_MAX",
    "WEIGHT_MIN",
    "WEIGHT_MAX",
]

#: 声望钳制下界
CLAMP_MIN: float = -100.0
#: 声望钳制上界
CLAMP_MAX: float = 100.0
#: 影响系数合法区间
WEIGHT_MIN: float = -1.0
WEIGHT_MAX: float = 1.0


# ---------------------------------------------------------------------------
# 可区分的错误类型（全部继承 ValueError，兼容 ``pytest.raises(ValueError)``）
# ---------------------------------------------------------------------------


class FactionModelError(ValueError):
    """FactionModel 所有可预期错误的基类。"""

    code = "FACTION_MODEL_ERROR"

    def __init__(self, message: str = "", *, code: Optional[str] = None) -> None:
        super().__init__(message)
        if code:
            self.code = code


class FactionNameError(FactionModelError):
    """非法阵营名 / 事件 id / 依赖名：必须是非空字符串。"""

    code = "BAD_FACTION_NAME"


class InfluenceCoefficientError(FactionModelError):
    """非法影响系数：必须是 ``[-1, 1]`` 内的有限实数。"""

    code = "BAD_INFLUENCE_COEFFICIENT"


class EventError(FactionModelError):
    """非法事件：增量必须是有限实数。"""

    code = "BAD_EVENT"


class EventChainError(FactionModelError):
    """事件链因果序错误（依赖缺失、环、载荷无法识别等）。"""

    code = "BAD_EVENT_CHAIN"


# ---------------------------------------------------------------------------
# 校验 / 钳制纯函数
# ---------------------------------------------------------------------------


def _is_real_number(value: Any) -> bool:
    # bool 是 int 的子类，但 True/False 作为 1/0 数值是合法且无害的，故接受。
    return isinstance(value, (int, float))


def validate_faction_name(name: Any) -> str:
    """校验阵营名（或事件 id）：非空字符串，返回原名（不做 strip，保持键精确）。"""
    if not isinstance(name, str) or len(name) == 0:
        raise FactionNameError(
            f"[BAD_FACTION_NAME] 非法阵营名 (invalid faction name): {name!r}；"
            f"阵营名必须是非空字符串 (non-empty str)",
            code=FactionNameError.code,
        )
    return name


def validate_influence_coefficient(w: Any) -> float:
    """校验影响系数：有限实数且位于 ``[-1, 1]``，返回 float。"""
    if not _is_real_number(w):
        raise InfluenceCoefficientError(
            f"[BAD_INFLUENCE_COEFFICIENT] 非法影响系数 (invalid influence "
            f"coefficient/weight): {w!r}；系数必须是实数 (real number)",
            code=InfluenceCoefficientError.code,
        )
    wf = float(w)
    if not math.isfinite(wf):
        raise InfluenceCoefficientError(
            f"[BAD_INFLUENCE_COEFFICIENT] 非法影响系数 (invalid influence "
            f"coefficient/weight): {w!r}；系数必须有限 (finite)",
            code=InfluenceCoefficientError.code,
        )
    if wf < WEIGHT_MIN or wf > WEIGHT_MAX:
        raise InfluenceCoefficientError(
            f"[BAD_INFLUENCE_COEFFICIENT] 非法影响系数 (invalid influence "
            f"coefficient/weight): {wf}；系数必须位于 [{WEIGHT_MIN}, {WEIGHT_MAX}]",
            code=InfluenceCoefficientError.code,
        )
    return wf


def validate_delta(delta: Any) -> float:
    """校验事件增量：有限实数（允许任意大小，越界由钳制处理），返回 float。"""
    if not _is_real_number(delta):
        raise EventError(
            f"[BAD_EVENT] 非法事件增量 (invalid event delta): {delta!r}；"
            f"增量必须是实数 (real number)",
            code=EventError.code,
        )
    df = float(delta)
    if not math.isfinite(df):
        raise EventError(
            f"[BAD_EVENT] 非法事件增量 (invalid event delta): {delta!r}；"
            f"增量必须有限 (finite, NaN/inf 不允许)",
            code=EventError.code,
        )
    return df


def normalize_depends_on(deps: Any) -> Tuple[str, ...]:
    """把依赖声明规范化为非空字符串元组。

    接受 ``None`` / 字符串（单个依赖 id，不会被拆成字符）/ 字符串序列；
    每个依赖名都经过 :func:`validate_faction_name` 校验。
    """
    if deps is None:
        return ()
    if isinstance(deps, str):
        deps = (deps,)
    return tuple(validate_faction_name(d) for d in deps)


def clamp_value(
    value: float,
    lower: float = CLAMP_MIN,
    upper: float = CLAMP_MAX,
) -> float:
    """把 ``value`` 硬钳制到 ``[lower, upper]``，始终返回 float。

    钳制是幂等的（``clamp_value(clamp_value(x)) == clamp_value(x)``）；
    模型侧通过保留原始值实现“钳制后可逆”。
    """
    if lower > upper:
        raise ValueError(f"钳制区间非法: lower={lower} > upper={upper}")
    v = float(value)
    if math.isnan(v):
        # 正常流程中 NaN 已在事件校验阶段被拒绝；这里防御性地落到下界。
        return float(lower)
    if v < lower:
        return float(lower)
    if v > upper:
        return float(upper)
    return v


# ---------------------------------------------------------------------------
# 事件记录
# ---------------------------------------------------------------------------


class _EventRecord:
    __slots__ = ("eid", "faction", "delta", "depends_on", "seq", "applied")

    def __init__(
        self,
        eid: str,
        faction: str,
        delta: float,
        depends_on: Sequence[str],
        seq: int,
    ) -> None:
        self.eid = eid
        self.faction = faction
        self.delta = delta
        self.depends_on: Tuple[str, ...] = tuple(depends_on)
        self.seq = seq
        self.applied = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.eid,
            "event_id": self.eid,
            "faction": self.faction,
            "delta": self.delta,
            "depends_on": list(self.depends_on),
            "after": list(self.depends_on),
            "applied": self.applied,
            "seq": self.seq,
        }


# ---------------------------------------------------------------------------
# 主模型
# ---------------------------------------------------------------------------


class FactionModel:
    """阵营声望模型。

    用法概要::

        m = FactionModel()
        m.influence("a", "b", 0.5)          # W[a][b] = 0.5
        m.apply("a", 10.0)                    # 直接事件（返回 True）
        m.reputation("b")                     # 二阶传播后的钳制声望
        m.raw_reputation("a")                 # 钳制前原始传播总量（可逆）

        m.add_event("e1", "a", 10.0)
        m.add_event("e2", "b", 5.0, depends_on=("e1",))
        m.apply_chain()                       # 按因果序应用，幂等
        m.event_order()                       # ["e1", "e2"]
    """

    def __init__(
        self,
        *,
        asymmetric: bool = False,
        clamp_min: float = CLAMP_MIN,
        clamp_max: float = CLAMP_MAX,
        bounds: Optional[Tuple[float, float]] = None,
        max_hops: int = 2,
    ) -> None:
        """构造模型。

        参数
        ----
        asymmetric:
            矩阵是否显式标记为非对称。默认 ``False``（按对称矩阵使用）；
            对真正非对称的矩阵应置 ``True`` 或事后调用 :meth:`mark_asymmetric`。
        clamp_min / clamp_max / bounds:
            声望钳制上下限，默认 ``[-100, 100]``；``bounds=(lo, hi)`` 优先。
        max_hops:
            传播跳数，题面要求二阶邻居，默认 2。
        """
        if bounds is not None:
            clamp_min, clamp_max = float(bounds[0]), float(bounds[1])
        if clamp_min > clamp_max:
            raise ValueError(f"钳制区间非法: [{clamp_min}, {clamp_max}]")
        if int(max_hops) < 1:
            raise ValueError("max_hops 必须 >= 1")

        # 阵营登记（按首次出现顺序，保证确定性）
        self._names: List[str] = []
        self._index: Dict[str, int] = {}
        # 有向影响矩阵的稀疏表示：_w[src][dst] = coefficient
        self._w: Dict[str, Dict[str, float]] = {}

        # 直接事件账本（已聚合、未传播、未钳制）：faction -> 累计 delta
        self._direct: Dict[str, float] = {}
        # 传播后的钳制前总量缓存：faction -> raw total（脏时从账本重算）
        self._raw: Dict[str, float] = {}
        self._raw_dirty: bool = True
        # 二阶截断残差诊断（||d·W^(max_hops+1)||_inf），不参与 residual()
        self._trunc_residual: float = 0.0
        # 矩阵路线 vs 逐对暴力路线的最近一次核对误差
        self._matrix_vs_brute_error: float = 0.0

        # 钳制参数
        self._clamp_min = float(clamp_min)
        self._clamp_max = float(clamp_max)
        self._max_hops = int(max_hops)

        # 矩阵模式标记（可被外部直接赋值 m.asymmetric = True，亦提供方法）
        self.asymmetric: bool = bool(asymmetric)

        # 事件链
        self._events: Dict[str, _EventRecord] = {}
        self._seq_counter: int = 0
        self._applied_ids: set = set()          # 已应用（含直接 apply 带 id）
        self._order: List[str] = []             # 实际应用的因果序 eid

        # 迭代松弛 / 收敛诊断（仅由 step/relax 驱动，读取声望不会改写）
        self._residual: float = 0.0
        self._history: List[float] = []
        self._iter_vec: Optional[Dict[str, float]] = None

    # ------------------------------------------------------------------
    # 阵营登记与查询
    # ------------------------------------------------------------------

    def _register(self, name: str) -> None:
        """登记阵营（幂等），初始化矩阵行与账本。调用前须已通过名校验。"""
        if name not in self._index:
            self._index[name] = len(self._names)
            self._names.append(name)
            self._w[name] = {}
            self._direct[name] = 0.0
            self._raw[name] = 0.0

    def factions(self) -> List[str]:
        """返回所有已知阵营名的副本（按首次出现顺序）。"""
        return list(self._names)

    def faction_count(self) -> int:
        return len(self._names)

    # ------------------------------------------------------------------
    # 影响矩阵
    # ------------------------------------------------------------------

    def influence(self, a: str, b: str, w: float) -> None:
        """设置阵营 ``a`` 对阵营 ``b`` 的影响系数 ``W[a][b] = w``。

        - 阵营名非法 -> :class:`FactionNameError`
        - 系数非法（非有限实数或超出 ``[-1, 1]``）->
          :class:`InfluenceCoefficientError`
        - 返回 ``None``（setter 约定；跨模型比较返回值稳定为 ``None``）。
        """
        a = validate_faction_name(a)
        b = validate_faction_name(b)
        wf = validate_influence_coefficient(w)

        self._register(a)
        self._register(b)

        if self._w[a].get(b, 0.0) != wf or b not in self._w[a]:
            self._w[a][b] = wf
            self._raw_dirty = True
            self._invalidate_iteration()
        return None

    def matrix(self) -> Dict[Tuple[str, str], float]:
        """返回影响矩阵的稀疏快照 ``{(src, dst): w}``（副本）。"""
        out: Dict[Tuple[str, str], float] = {}
        for src, row in self._w.items():
            for dst, w in row.items():
                out[(src, dst)] = w
        return out

    def matrix_dense(self) -> Tuple[List[str], List[List[float]]]:
        """返回 ``(names, W)`` 稠密矩阵（行=源，列=目标）。"""
        names = list(self._names)
        n = len(names)
        W = [[0.0 for _ in range(n)] for _ in range(n)]
        for src, row in self._w.items():
            si = self._index[src]
            for dst, w in row.items():
                W[si][self._index[dst]] = w
        return names, W

    def is_symmetric(self, tol: float = 0.0) -> bool:
        """矩阵是否对称：对所有边都有 ``W[a][b] == W[b][a]``（缺失视为 0）。"""
        if tol < 0:
            raise ValueError("tol 必须 >= 0")
        for src, row in self._w.items():
            for dst, w in row.items():
                w_rev = self._w.get(dst, {}).get(src, 0.0)
                if abs(w - w_rev) > tol:
                    return False
        return True

    @property
    def symmetric(self) -> bool:
        """动态对称性判定（只读属性；标记非对称请用 :meth:`mark_asymmetric`）。"""
        return self.is_symmetric()

    def mark_asymmetric(self, value: bool = True) -> "FactionModel":
        """显式把矩阵标记为非对称（或取消标记），返回 self 便于链式调用。"""
        self.asymmetric = bool(value)
        return self

    def is_asymmetric(self) -> bool:
        """是否已显式标记为非对称。"""
        return bool(self.asymmetric)

    def matrix_mode(self) -> str:
        """返回矩阵模式描述：``"symmetric"`` / ``"asymmetric-flagged"`` /
        ``"asymmetric-unflagged"``。"""
        if self.is_symmetric():
            return "symmetric"
        return "asymmetric-flagged" if self.asymmetric else "asymmetric-unflagged"

    def contraction_norm(self) -> float:
        """行绝对值和的最大值 ``max_i Σ_j |W[i][j]|``（行向量迭代的压缩界）。

        小于 1 时松弛残差在无穷范数下严格单调收缩；等于/大于 1 不保证
        单调（题面收敛用例均为小系数图）。
        """
        return max(
            (sum(abs(w) for w in row.values()) for row in self._w.values()),
            default=0.0,
        )

    # ------------------------------------------------------------------
    # 事件与事件链
    # ------------------------------------------------------------------

    def _invalidate_iteration(self) -> None:
        """账本或矩阵变化后，作废未完成的迭代松弛状态与残差序列。"""
        self._iter_vec = None
        self._history = []
        self._residual = 0.0

    def apply(
        self,
        faction: str,
        delta: float,
        event_id: Optional[str] = None,
        depends_on: Any = None,
    ) -> bool:
        """对阵营施加一个事件增量。

        - 名字 / 增量非法时抛出对应可区分异常。
        - 不传 ``event_id``：每次调用都是新事件，返回 ``True``。
        - 传 ``event_id``：同一事件重复应用幂等——首次返回 ``True`` 并生效，
          重复调用返回 ``False`` 且状态不变。若该 id 已由 :meth:`add_event`
          登记，则以登记的阵营/增量为准。
        - ``depends_on`` 可传字符串或字符串序列，仅用于把直接事件纳入因果记录；
          因果序的拓扑应用由 :meth:`apply_chain` 负责。
        """
        faction = validate_faction_name(faction)
        df = validate_delta(delta)

        if event_id is not None:
            eid = validate_faction_name(event_id)  # 事件 id 同样要求非空字符串
            if eid in self._applied_ids:
                return False
            record = self._events.get(eid)
            if record is None:
                record = _EventRecord(
                    eid=eid,
                    faction=faction,
                    delta=df,
                    depends_on=normalize_depends_on(depends_on),
                    seq=self._seq_counter,
                )
                self._seq_counter += 1
                self._events[eid] = record
            # 事件 id 是事件的唯一标识：已登记记录的载荷为权威数据
            self._apply_delta(record.faction, record.delta)
            record.applied = True
            self._applied_ids.add(eid)
            # 不变量：_order 中的每个 id 同时也在 _applied_ids 中，而上面已用
            # O(1) 的集合成员检查拦截过重复 id，故这里无需再对 _order 做线性扫描
            # （那会让唯一 event_id 的 apply 退化为 O(n²)，10 万次即超时）。
            self._order.append(eid)
            return True

        # 匿名直接事件：始终生效
        self._register(faction)
        self._apply_delta(faction, df)
        return True

    def _apply_delta(self, faction: str, delta: float) -> None:
        """把一个增量写入聚合账本，并标记传播缓存失效。"""
        self._register(faction)
        self._direct[faction] = self._direct.get(faction, 0.0) + delta
        self._raw_dirty = True
        # 仅当存在未完成的松弛状态时才作废迭代诊断（热循环里未跑过 relax，
        # 避免每次 apply 都清空/分配历史列表）
        if self._iter_vec is not None or self._history:
            self._invalidate_iteration()

    def add_event(
        self,
        event_id: str,
        faction: str,
        delta: float,
        depends_on: Any = (),
    ) -> _EventRecord:
        """登记一个链上事件（不立即生效），声明因果依赖 ``depends_on``。

        ``depends_on`` 可为单个依赖 id 字符串或 id 序列。重复登记同一
        ``event_id`` 是幂等的（返回已有记录，不覆盖）。
        """
        eid = validate_faction_name(event_id)
        faction = validate_faction_name(faction)
        df = validate_delta(delta)
        deps = normalize_depends_on(depends_on)

        existing = self._events.get(eid)
        if existing is not None:
            return existing

        record = _EventRecord(eid, faction, df, deps, self._seq_counter)
        self._seq_counter += 1
        self._events[eid] = record
        self._register(faction)
        return record

    def queue_event(self, *args: Any, **kwargs: Any) -> _EventRecord:
        """ :meth:`add_event` 的别名。 """
        return self.add_event(*args, **kwargs)

    def schedule_event(self, *args: Any, **kwargs: Any) -> _EventRecord:
        """ :meth:`add_event` 的别名。 """
        return self.add_event(*args, **kwargs)

    # -- 事件链应用 -------------------------------------------------------

    def _coerce_chain_event(self, item: Any, seq: int) -> _EventRecord:
        """把多种事件描述形式统一成 _EventRecord，并立即完成全部校验。"""
        if isinstance(item, _EventRecord):
            return item
        if isinstance(item, Mapping):
            raw_eid = item.get("id", item.get("event_id"))
            faction = item.get("faction", item.get("target"))
            delta = item.get("delta", item.get("value", 0.0))
            deps = item.get("depends_on", item.get("after", ())) or ()
            if raw_eid is None or faction is None:
                raise EventChainError(
                    f"[BAD_EVENT_CHAIN] 事件描述缺少 id/faction: {item!r}",
                    code=EventChainError.code,
                )
            eid = validate_faction_name(str(raw_eid))
            faction = validate_faction_name(faction)
            df = validate_delta(delta)
            deps = normalize_depends_on(deps)
            return _EventRecord(eid, faction, df, deps, seq)
        if isinstance(item, (tuple, list)):
            if len(item) == 3:
                raw_eid, faction, delta = item
                deps: Any = ()
            elif len(item) == 4:
                raw_eid, faction, delta, deps = item
            else:
                raise EventChainError(
                    f"[BAD_EVENT_CHAIN] 事件元组必须是 (id, faction, delta) 或 "
                    f"(id, faction, delta, depends_on): {item!r}",
                    code=EventChainError.code,
                )
            eid = validate_faction_name(str(raw_eid))
            faction = validate_faction_name(faction)
            df = validate_delta(delta)
            deps = normalize_depends_on(deps)
            return _EventRecord(eid, faction, df, deps, seq)
        raise EventChainError(
            f"[BAD_EVENT_CHAIN] 无法识别的事件描述: {item!r}",
            code=EventChainError.code,
        )

    def _causal_order(self, records: Sequence[_EventRecord]) -> List[_EventRecord]:
        """对给定事件做拓扑排序：依赖在前；无依赖关系时按登记 seq 稳定排序。

        已应用的事件视为依赖已满足。依赖指向集合内不存在且未应用的事件 ->
        :class:`EventChainError`；存在环 -> :class:`EventChainError`。
        """
        by_id: Dict[str, _EventRecord] = {r.eid: r for r in records}
        indeg: Dict[str, int] = {r.eid: 0 for r in records}
        children: Dict[str, List[str]] = {r.eid: [] for r in records}
        for r in records:
            for dep in r.depends_on:
                if dep in self._applied_ids:
                    continue  # 依赖已通过直接 apply 生效
                if dep not in by_id:
                    raise EventChainError(
                        f"[BAD_EVENT_CHAIN] 事件 {r.eid!r} 依赖了不存在且未应用的 "
                        f"事件 {dep!r}",
                        code=EventChainError.code,
                    )
                indeg[r.eid] += 1
                children[dep].append(r.eid)

        # 就绪集合按登记序号排序，保证确定性的稳定因果序
        ready: List[Tuple[int, str]] = [
            (r.seq, r.eid) for r in records if indeg[r.eid] == 0
        ]
        heapq.heapify(ready)
        order: List[_EventRecord] = []
        while ready:
            _, eid = heapq.heappop(ready)
            order.append(by_id[eid])
            for child in children[eid]:
                indeg[child] -= 1
                if indeg[child] == 0:
                    heapq.heappush(ready, (by_id[child].seq, child))
        if len(order) != len(records):
            cyclic = [eid for eid, d in indeg.items() if d > 0]
            raise EventChainError(
                f"[BAD_EVENT_CHAIN] 事件链存在环，无法按因果序应用: {cyclic}",
                code=EventChainError.code,
            )
        return order

    def apply_chain(
        self,
        events: Optional[Sequence[Any]] = None,
    ) -> List[str]:
        """按因果序应用事件链。

        - ``events is None``：应用此前通过 :meth:`add_event` 登记、尚未应用的事件。
        - 否则可传入元组/字典/记录列表，形如
          ``[("e1", "a", 10.0), ("e2", "b", 5.0, ["e1"])]``。
        - 所有内联载荷先完成校验、整条链先完成拓扑排序，然后才开始应用，
          因此非法输入不会造成部分生效。
        - 同一事件（相同 id）重复应用幂等：已应用的 id 跳过，不计入本次返回。

        返回**本次新应用**的事件 id 列表（因果序）。重复调用返回 ``[]``。
        """
        if events is not None:
            # 先全部 coerce + 校验（含名字/增量/依赖），任一非法都在应用前抛出
            coerced = [self._coerce_chain_event(item, self._seq_counter + i)
                       for i, item in enumerate(events)]
            for rec in coerced:
                existing = self._events.get(rec.eid)
                if existing is None:
                    rec.seq = self._seq_counter
                    self._seq_counter += 1
                    self._events[rec.eid] = rec
                # 已存在（含已应用）的 id 保留原记录与原载荷

        pending = [r for r in self._events.values() if not r.applied]
        # 拓扑排序可能抛缺失依赖/环错误；此时尚未应用任何事件
        ordered = self._causal_order(pending)

        newly: List[str] = []
        for rec in ordered:
            if rec.applied or rec.eid in self._applied_ids:
                rec.applied = True
                continue
            self._register(rec.faction)
            self._apply_delta(rec.faction, rec.delta)
            rec.applied = True
            self._applied_ids.add(rec.eid)
            self._order.append(rec.eid)
            newly.append(rec.eid)
        return newly

    #: 语义别名
    run_chain = apply_chain
    process_chain = apply_chain
    apply_events = apply_chain

    def event_order(self) -> List[str]:
        """返回所有已应用事件的实际因果应用顺序（id 列表副本）。"""
        return list(self._order)

    def applied_event_ids(self) -> List[str]:
        """已应用事件 id 列表（按应用顺序）。"""
        return list(self._order)

    def is_applied(self, event_id: str) -> bool:
        """某事件 id 是否已经应用（幂等判定查询）。"""
        return event_id in self._applied_ids

    def event_chain(self) -> List[Dict[str, Any]]:
        """按实际因果应用顺序返回事件记录字典列表。"""
        records = []
        for eid in self._order:
            rec = self._events.get(eid)
            if rec is not None:
                records.append(rec.to_dict())
        return records

    def events(self) -> List[Dict[str, Any]]:
        """:meth:`event_chain` 的别名（已应用事件，按因果序）。"""
        return self.event_chain()

    def pending_events(self) -> List[Dict[str, Any]]:
        """返回已登记但尚未应用的事件记录（登记序）。"""
        return [r.to_dict() for r in self._events.values() if not r.applied]

    # ------------------------------------------------------------------
    # 传播：稀疏分层矩阵乘法（二阶）+ 逐对暴力累加对照
    # ------------------------------------------------------------------

    def _layered_propagation(
        self,
        hops: Optional[int] = None,
        track_trunc: bool = True,
    ) -> Tuple[Dict[str, float], float]:
        """分层矩阵传播：``totals = d + d·W + ... + d·W^hops``。

        采用稀疏边迭代按层聚合（行向量约定 ``(x·W)[j] = Σ_i x[i] W[i][j]``），
        输入是已聚合的账本，因此结果与事件次数无关、无逐事件累加漂移。
        返回 ``(各阵营总量, 再下一层 L_{hops+1} 的无穷范数)``；
        ``track_trunc=False`` 时第二值恒为 0（读取声望的热路径不需要它）。
        """
        max_hops = self._max_hops if hops is None else int(hops)
        names = list(self._names)
        layer: Dict[str, float] = {f: float(self._direct.get(f, 0.0)) for f in names}
        totals: Dict[str, float] = dict(layer)

        for _ in range(max_hops):
            nxt: Dict[str, float] = {f: 0.0 for f in names}
            for src, rv in layer.items():
                if rv == 0.0:
                    continue
                for dst, w in self._w.get(src, {}).items():
                    if w != 0.0:
                        nxt[dst] = nxt.get(dst, 0.0) + rv * w
            for f in names:
                totals[f] = totals.get(f, 0.0) + nxt[f]
            layer = nxt

        if not track_trunc:
            return totals, 0.0
        # 截断残差诊断：再传播一层的范数
        following: Dict[str, float] = {f: 0.0 for f in names}
        for src, rv in layer.items():
            if rv == 0.0:
                continue
            for dst, w in self._w.get(src, {}).items():
                if w != 0.0:
                    following[dst] = following.get(dst, 0.0) + rv * w
        next_norm = max((abs(v) for v in following.values()), default=0.0)
        return totals, float(next_norm)

    def brute_force(self, direct: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
        """逐对 / 逐路径暴力累加（独立参照实现）。

        枚举所有 ``源 s -> 中间 i -> 目标 k`` 的长度 ≤2 路径，直接累加
        ``d[s]``、``d[s]*W[s][i]``、``d[s]*W[s][i]*W[i][k]``。
        ``direct`` 可传入自定义账本（默认用模型当前事件账本）。
        """
        ledger: Mapping[str, float] = self._direct if direct is None else direct
        result: Dict[str, float] = {f: float(ledger.get(f, 0.0)) for f in self._names}
        for s in self._names:
            ds = float(ledger.get(s, 0.0))
            if ds == 0.0:
                continue
            row1 = self._w.get(s)
            if not row1:
                continue
            for i in self._names:
                w1 = row1.get(i, 0.0)
                if w1 == 0.0:
                    continue
                result[i] = result.get(i, 0.0) + ds * w1  # 一跳
                row2 = self._w.get(i)
                if not row2:
                    continue
                path = ds * w1
                for k in self._names:
                    w2 = row2.get(k, 0.0)
                    if w2 != 0.0:
                        result[k] = result.get(k, 0.0) + path * w2  # 二跳
        return result

    def _recompute_raw(
        self,
        verify: bool = False,
        track_trunc: bool = True,
    ) -> Dict[str, float]:
        """从聚合账本重算 ``_raw``；``verify=True`` 时同时核对暴力路线误差。"""
        totals, trunc = self._layered_propagation(track_trunc=track_trunc)
        self._raw = dict(totals)
        if track_trunc:
            self._trunc_residual = float(trunc)
        self._raw_dirty = False
        if verify:
            brute_result = self.brute_force()
            err = 0.0
            for name in self._names:
                diff = abs(totals.get(name, 0.0) - brute_result.get(name, 0.0))
                if diff > err:
                    err = diff
            self._matrix_vs_brute_error = float(err)
        return self._raw

    def _ensure_raw(self) -> Dict[str, float]:
        if self._raw_dirty or len(self._raw) != len(self._names):
            # 声望读取热路径：只做分层矩阵计算，不算截断层 / 暴力核对
            return self._recompute_raw(verify=False, track_trunc=False)
        return self._raw

    def propagate(self) -> Dict[str, float]:
        """执行一次二阶传播并返回**钳制前**的各阵营传播总量（dict 副本）。

        矩阵分层路线与逐对暴力累加的最大偏差记录在 :meth:`propagation_error`。
        """
        raw = self._recompute_raw(verify=True, track_trunc=True)
        return dict(raw)

    def propagation_error(self) -> float:
        """矩阵传播与逐对暴力累加的最大绝对误差（应 ≤ 1e-9）。

        每次调用都重新核对，保证返回值对应当前账本与矩阵。
        """
        self._recompute_raw(verify=True, track_trunc=True)
        return float(self._matrix_vs_brute_error)

    def truncation_residual(self) -> float:
        """二阶截断残差：再传播一层（第三阶）贡献的无穷范数。"""
        self._recompute_raw(verify=False, track_trunc=True)
        return float(self._trunc_residual)

    # ------------------------------------------------------------------
    # 声望读取 + 钳制（可逆）
    # ------------------------------------------------------------------

    def clamp(self, value: float) -> float:
        """用本模型的钳制区间钳制 ``value``。"""
        return clamp_value(value, self._clamp_min, self._clamp_max)

    @staticmethod
    def clamp_value(value: float, lower: float = CLAMP_MIN, upper: float = CLAMP_MAX) -> float:
        """模块级钳制纯函数的静态入口。"""
        return clamp_value(value, lower, upper)

    def reputation(self, faction: str, raw: bool = False) -> float:
        """返回阵营声望（float）。

        默认返回钳制到 ``[clamp_min, clamp_max]`` 后的值；
        ``raw=True`` 时返回钳制前的二阶传播总量（与 :meth:`raw_reputation` 同）。
        未知阵营按 0 声望处理（并登记），保证任何名字都返回 float。
        """
        name = validate_faction_name(faction)
        self._register(name)
        totals = self._ensure_raw()
        value = float(totals.get(name, 0.0))
        if raw:
            return value
        return clamp_value(value, self._clamp_min, self._clamp_max)

    def raw_reputation(self, faction: str) -> float:
        """返回钳制前的二阶传播总量——钳制可逆性的数据入口。"""
        name = validate_faction_name(faction)
        self._register(name)
        totals = self._ensure_raw()
        return float(totals.get(name, 0.0))

    def unclamped_reputation(self, faction: str) -> float:
        """:meth:`raw_reputation` 别名。"""
        return self.raw_reputation(faction)

    def unclamp(self, faction: str) -> float:
        """:meth:`raw_reputation` 别名（“解除钳制”取回原值）。"""
        return self.raw_reputation(faction)

    def clamped_reputation(self, faction: str) -> float:
        """:meth:`reputation` 的显式别名。"""
        return self.reputation(faction)

    def is_clamped(self, faction: str) -> bool:
        """该阵营的传播总量是否触及钳制边界。"""
        name = validate_faction_name(faction)
        self._register(name)
        totals = self._ensure_raw()
        v = float(totals.get(name, 0.0))
        return v <= self._clamp_min or v >= self._clamp_max

    def reputation_map(self, *, clamped: bool = True) -> Dict[str, float]:
        """返回全部阵营的声望映射（clamped 默认 True）。"""
        totals = self._ensure_raw()
        if clamped:
            return {
                f: clamp_value(v, self._clamp_min, self._clamp_max)
                for f, v in totals.items()
            }
        return dict(totals)

    # ------------------------------------------------------------------
    # 迭代松弛 / 收敛诊断（非对称标记矩阵同样适用）
    # ------------------------------------------------------------------

    def _relax_reset(self) -> None:
        self._iter_vec = {f: float(self._direct.get(f, 0.0)) for f in self._names}
        self._history = []
        self._residual = 0.0

    def step(self) -> float:
        """执行一轮迭代松弛 ``r_{t+1} = d + r_t·W``，返回本步残差
        ``rho = max_j |r_{t+1}[j] - r_t[j]|``。

        残差序列对应各阶传播层 ``||d·W^{k+1}||_inf``；当
        :meth:`contraction_norm` < 1 时单调下降并收敛。
        """
        if self._iter_vec is None:
            self._relax_reset()
        r = self._iter_vec  # type: ignore[assignment]
        new: Dict[str, float] = {f: float(self._direct.get(f, 0.0)) for f in self._names}
        for src, rv in r.items():
            if rv == 0.0:
                continue
            for dst, w in self._w.get(src, {}).items():
                if w != 0.0:
                    new[dst] = new.get(dst, 0.0) + rv * w
        rho = 0.0
        for f in self._names:
            diff = abs(new.get(f, 0.0) - r.get(f, 0.0))
            if diff > rho:
                rho = diff
        self._iter_vec = new
        self._residual = float(rho)
        self._history.append(float(rho))
        return float(rho)

    def relax(self, steps: int = 100, tol: float = 1e-12) -> List[float]:
        """从直接账本重新开始，执行至多 ``steps`` 轮松弛，返回残差历史。

        若某步残差 ``<= tol`` 或出现非有限值则提前停止。
        """
        if steps < 0:
            raise ValueError("steps 必须 >= 0")
        self._relax_reset()
        for _ in range(steps):
            rho = self.step()
            if not math.isfinite(rho) or rho <= tol:
                break
        return list(self._history)

    def iterate(self, steps: int = 100, tol: float = 1e-12) -> List[float]:
        """:meth:`relax` 别名。"""
        return self.relax(steps=steps, tol=tol)

    def converge(self, steps: int = 200, tol: float = 1e-10) -> List[float]:
        """:meth:`relax` 别名（语义化命名）。"""
        return self.relax(steps=steps, tol=tol)

    def residual(self) -> float:
        """返回最近一次松弛步骤的残差（float；未运行过松弛时为 0.0）。

        读取声望 / 传播不会改写本值，因此收敛判定不会被普通查询翻转。
        """
        return float(self._residual)

    def convergence_history(self) -> List[float]:
        """返回 :meth:`relax` / :meth:`step` 累积的残差序列副本。"""
        return list(self._history)

    def converged(self, tol: float = 1e-9) -> bool:
        """最近残差是否已小于 ``tol``（且至少执行过一轮）。"""
        return bool(self._history) and math.isfinite(self._residual) and self._residual <= tol

    # ------------------------------------------------------------------
    # 其它
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """清空全部状态（阵营、矩阵、账本、事件链、诊断），恢复到构造后状态。"""
        asymmetric = self.asymmetric
        clamp_min, clamp_max = self._clamp_min, self._clamp_max
        max_hops = self._max_hops
        self.__init__(
            asymmetric=asymmetric,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
            max_hops=max_hops,
        )

    def snapshot(self) -> Dict[str, Any]:
        """导出模型状态的可 JSON 化快照（便于调试 / 测试断言）。"""
        return {
            "factions": list(self._names),
            "matrix": {f"{a}->{b}": w for (a, b), w in self.matrix().items()},
            "direct": dict(self._direct),
            "raw": self._ensure_raw(),
            "reputation": self.reputation_map(clamped=True),
            "asymmetric": self.asymmetric,
            "is_symmetric": self.is_symmetric(),
            "contraction_norm": self.contraction_norm(),
            "event_order": list(self._order),
            "residual": self.residual(),
            "truncation_residual": self.truncation_residual(),
            "matrix_vs_brute_error": self._matrix_vs_brute_error,
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return (
            f"<FactionModel factions={len(self._names)} "
            f"edges={sum(len(r) for r in self._w.values())} "
            f"events={len(self._order)} asymmetric={self.asymmetric}>"
        )
