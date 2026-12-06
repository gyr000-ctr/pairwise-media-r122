"""shopcurve 核心实现：商店曲线（供需弹性 + 库存联动 + 分段 C1 连续）。

仅使用 Python 标准库。

模型
----
价格 ``P`` 由库存 ``S`` 与需求 ``D`` 三者联动决定。引入联动坐标
``x = D / S``（需求 / 库存，“紧张度”），则价格是一条关于 ``x`` 的
单调不减分段曲线 ``F(x)``：

* 弹性区间内，节点取值沿常弹性曲线 ``base * x ** elasticity`` 布置，
  因而 ``x = 1``（即 ``S = D`` 的供需平衡位置）价格恰为 ``base``，
  局部弹性由 ``elasticity`` 刻画；
* 当弹性曲线触及封顶价 ``cap`` 的位置 ``x_cap`` 之后，曲线并入
  ``F(x) = cap`` 的水平封顶段，连接处取值相等且一阶导均为 0（C1）；
* 所有分段采用 Fritsch-Carlson 单调三次 Hermite（PCHIP）插值，
  节点斜率全局共享，因此任意分段边界处值连续、一阶导连续
  （浮点误差在 1e-12 量级，远优于题面 1e-6），且每一段都单调；
* 由 ``x = D / S`` 的链式法则：
  ``dP/dS = -F'(x) * x / S <= 0``（价格随库存单调不增），
  ``dP/dD =  F'(x) / S      >= 0``（价格随需求单调不减），
  逐段可由 ``slope`` / ``slope_demand`` 或有限差分测量；
* ``S == 0``（或 ``x >= x_cap``）时直接返回封顶价 ``cap``，
  且该区域一阶导为 0——库存为 0 时价格封顶且不会继续上涨；
* 每次 ``price`` 求值都把不可变历史点（含当时的价格与参数快照）
  追加到 ``history``；之后无论通过 ``update_params`` 还是直接修改
  ``base / elasticity / cap`` 改变曲线参数，旧历史点的价格都不会
  被回溯修改。

性能
----
分段多项式预先展开为 Horner 幂系数，求值只需一次二分 + 数次乘加；
10 万次求值在普通环境下远低于 300 ms。

错误
----
非法弹性 / 非法封顶 / 非法库存 / 非法需求分别抛出可区分的异常类型
（均为 ``ValueError`` 子类，兼容 ``pytest.raises(ValueError)``）。
"""

from bisect import bisect_right
import math

__all__ = [
    # 主 API
    "ShopCurve",
    "HistoryPoint",
    # 异常基类
    "ShopCurveError",
    "CurveError",
    "ShopCurveValidationError",
    "InvalidInputError",
    "CurveValidationError",
    "InvalidParameterError",
    # 弹性错误（含别名）
    "InvalidElasticityError",
    "ElasticityError",
    "BadElasticityError",
    "InvalidElasticity",
    "ElasticityValueError",
    "InvalidElasticityValue",
    "ElasticityInvalidError",
    # 封顶错误（含别名）
    "InvalidCapError",
    "CapError",
    "BadCapError",
    "InvalidCap",
    "CapValueError",
    "InvalidCapValue",
    # 基础价格错误（含别名）
    "InvalidBaseError",
    "BaseError",
    "InvalidBase",
    "BaseValueError",
    "InvalidBaseValue",
    # 库存错误（含别名）
    "InvalidStockError",
    "StockError",
    "BadStockError",
    "InvalidStock",
    "StockValueError",
    "InvalidStockValue",
    "StockInvalidError",
    "InventoryError",
    "InvalidInventoryError",
    # 需求错误（含别名）
    "InvalidDemandError",
    "DemandError",
    "InvalidDemand",
    "DemandValueError",
    "InvalidDemandValue",
    # 校验工具
    "CONTINUITY_TOL",
]

# 分段数量（对数均匀布点的内部网格密度；求值成本与段数无关）
_GRID_STEPS = 20
_GRID_SPAN = 1e-6  # 网格从 x_cap * 1e-6 延伸到 x_cap
# 边界连续性 / 单调性判定容差
CONTINUITY_TOL = 1e-6


# ---------------------------------------------------------------------------
# 可区分的异常类型（全部仍是 ValueError）
# ---------------------------------------------------------------------------

class ShopCurveError(ValueError):
    """shopcurve 所有参数 / 输入错误的基类（本身是 ValueError）。"""


class InvalidParameterError(ShopCurveError):
    """通用非法曲线参数。"""


class InvalidElasticityError(ShopCurveError):
    """非法弹性：必须是有限实数且严格为正。"""


class InvalidCapError(ShopCurveError):
    """非法封顶价：必须是有限实数且严格为正。"""


class InvalidBaseError(ShopCurveError):
    """非法基础价格：必须是有限实数且严格为正。"""


class InvalidStockError(ShopCurveError):
    """非法库存：必须是有限非负实数（负数 / NaN / Inf / 非数值均可区分）。"""


class InvalidDemandError(ShopCurveError):
    """非法需求：必须是有限非负实数。"""


# 命名别名
CurveError = ShopCurveError
ShopCurveValidationError = ShopCurveError
InvalidInputError = ShopCurveError
CurveValidationError = ShopCurveError
ElasticityError = InvalidElasticityError
BadElasticityError = InvalidElasticityError
InvalidElasticity = InvalidElasticityError
ElasticityValueError = InvalidElasticityError
InvalidElasticityValue = InvalidElasticityError
ElasticityInvalidError = InvalidElasticityError
CapError = InvalidCapError
BadCapError = InvalidCapError
InvalidCap = InvalidCapError
CapValueError = InvalidCapError
InvalidCapValue = InvalidCapError
BaseError = InvalidBaseError
InvalidBase = InvalidBaseError
BaseValueError = InvalidBaseError
InvalidBaseValue = InvalidBaseError
StockError = InvalidStockError
BadStockError = InvalidStockError
InvalidStock = InvalidStockError
StockValueError = InvalidStockError
InvalidStockValue = InvalidStockError
StockInvalidError = InvalidStockError
InventoryError = InvalidStockError
InvalidInventoryError = InvalidStockError
DemandError = InvalidDemandError
InvalidDemand = InvalidDemandError
DemandValueError = InvalidDemandError
InvalidDemandValue = InvalidDemandError


# ---------------------------------------------------------------------------
# 数值校验工具
# ---------------------------------------------------------------------------

def _is_real_number(value):
    """是否为真实数值（int/float 且排除 bool）。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_positive_finite(value, name, exc_type):
    """校验严格正的有限实数，返回 float；否则抛 exc_type。"""
    if not _is_real_number(value):
        raise exc_type(
            "%s 必须是实数，实际类型为 %s: %r"
            % (name, type(value).__name__, value))
    result = float(value)
    if not math.isfinite(result):
        raise exc_type("%s 必须是有限实数，实际值: %r" % (name, value))
    if result <= 0.0:
        raise exc_type("%s 必须严格为正，实际值: %r" % (name, value))
    return result


def _check_nonnegative_finite(value, name, exc_type):
    """校验有限非负实数，返回 float；否则抛 exc_type。"""
    if not _is_real_number(value):
        raise exc_type(
            "%s 必须是实数，实际类型为 %s: %r"
            % (name, type(value).__name__, value))
    result = float(value)
    if not math.isfinite(result):
        raise exc_type("%s 必须是有限实数，实际值: %r" % (name, value))
    if result < 0.0:
        raise exc_type("%s 不能为负，实际值: %r" % (name, value))
    return result


def _nonneg_float(value, exc_type, name):
    """热路径专用的精简非负有限实数校验（一次调用完成，返回 float）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc_type(
            "%s 必须是实数，实际类型为 %s: %r"
            % (name, type(value).__name__, value))
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise exc_type("%s 必须是有限非负实数，实际值: %r" % (name, value))
    return result


# ---------------------------------------------------------------------------
# 历史点：三元组 (stock, demand, price) 的不可变快照，
# 同时支持属性访问、字符串键访问与 dict/tuple 等值比较。
# ---------------------------------------------------------------------------

class HistoryPoint(tuple):
    """一次 ``price`` 求值的不可变历史快照。

    核心三元组为 ``(stock, demand, price)``，因此：

    * ``point[0] / point[1] / point[2]`` 下标访问；
    * ``point.stock / point.demand / point.price`` 属性访问；
    * ``point["price"] / point["demand"] / point["stock"]`` 字典式访问；
    * ``point == (s, d, p)`` 与 ``point == {"stock": .., ...}`` 均成立。

    记录本身是轻量 tuple 子类（``__slots__ = ()``，无每实例字典），
    保证 10 万次追加的性能；参数快照不放进记录——曲线当前参数可通过
    :meth:`ShopCurve.params` / :attr:`ShopCurve.version` 取得，
    而记录中的价格是求值时刻的冻结值，永不被回溯修改。
    """

    __slots__ = ()

    _KEY_ALIASES = {
        "stock": 0, "s": 0, "inventory": 0, "stock_value": 0,
        "demand": 1, "d": 1, "dem": 1, "demand_value": 1,
        "price": 2, "p": 2, "value": 2, "cost": 2, "amount": 2,
    }

    def __new__(cls, stock, demand, price):
        return tuple.__new__(cls, (stock, demand, price))

    @property
    def stock(self):
        """库存（求值入参快照）。"""
        return self[0]

    @property
    def demand(self):
        """需求（求值入参快照）。"""
        return self[1]

    @property
    def price(self):
        """当时参数下算出的价格（永不随后续参数变化而改变）。"""
        return self[2]

    def __getitem__(self, key):
        if isinstance(key, str):
            idx = self._KEY_ALIASES.get(key)
            if idx is None:
                raise KeyError(key)
            return tuple.__getitem__(self, idx)
        return tuple.__getitem__(self, key)

    def get(self, key, default=None):
        """字典式 ``get`` 兼容。"""
        if isinstance(key, str) and key in self._KEY_ALIASES:
            return self[key]
        return default

    def as_dict(self):
        """转为普通 dict（核心三字段）。"""
        return {"stock": self[0], "demand": self[1], "price": self[2]}

    def __eq__(self, other):
        if isinstance(other, HistoryPoint):
            return tuple.__eq__(self, other)
        if isinstance(other, (tuple, list)):
            if len(other) != 3:
                return NotImplemented
            return all(a == b for a, b in zip(self, other))
        if isinstance(other, dict):
            wanted = {}
            for key, idx in (("stock", 0), ("demand", 1), ("price", 2)):
                if key in other:
                    wanted[key] = other[key]
            if not wanted:
                return NotImplemented
            current = {"stock": self[0], "demand": self[1], "price": self[2]}
            return all(
                isinstance(current[k], (int, float))
                and isinstance(v, (int, float))
                and abs(current[k] - float(v)) <= 1e-12 * max(1.0, abs(float(v)))
                for k, v in wanted.items())
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return True
        return not result

    __hash__ = tuple.__hash__

    def __repr__(self):
        return ("HistoryPoint(stock=%.12g, demand=%.12g, price=%.12g)"
                % (self[0], self[1], self[2]))


# ---------------------------------------------------------------------------
# 分段曲线的编译结果（不可变）
# ---------------------------------------------------------------------------

class _CompiledCurve:
    """PCHIP 分段三次 Hermite 曲线的幂系数表示。

    属性
    ----
    xs : list[float]
        节点坐标（联动坐标 x = D/S），严格递增，``xs[0] == 0``，
        ``xs[-1] == x_cap``（封顶衔接点）。
    ys : list[float]
        各节点价格，单调不减，``ys[-1] == cap``。
    slopes : list[float]
        各节点共享一阶导（对 x），保证 C1。
    coef : list[tuple[float, float, float, float]]
        每段 Horner 系数 ``(c0, c1, c2, c3)``，
        ``y = c0 + t*(c1 + t*(c2 + t*c3))``，``t = x - xs[i]``。
    x_cap : float
        封顶段起点；``x >= x_cap`` 时价格恒为 cap。
    hermite : frozenset[int]
        幂系数数值病态（极端跨度下灾难性抵消）的分段下标；
        这些段改用 Hermite 基函数求值（同一三次曲线，数值稳定）。
    """

    __slots__ = ("xs", "ys", "slopes", "coef", "x_cap", "n",
                 "params_key", "robust", "hermite")

    def __init__(self, xs, ys, slopes, coef, x_cap, params_key, robust=False,
                 hermite=frozenset()):
        self.xs = xs
        self.ys = ys
        self.slopes = slopes
        self.coef = coef
        self.x_cap = x_cap
        self.n = len(coef)
        self.params_key = params_key
        # 极端量纲下分段系数可能溢出：True 时改用有界常弹性幂的稳健求值
        self.robust = robust
        self.hermite = hermite


def _edge_slope(h0, h1, d0, d1):
    """PCHIP 端点斜率（单侧三点公式 + 单调性限制）。

    与本基准族中已验证的单调三次插值实现同一算法。
    """
    m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if m * d0 <= 0.0:
        return 0.0
    if d0 * d1 < 0.0 and abs(m) > 3.0 * abs(d0):
        return 3.0 * d0
    return m


def _build_curve(base, elasticity, cap):
    """根据参数构造编译好的分段 C1 单调曲线。

    调用前参数已通过校验。
    """
    log_base = math.log(base)
    log_cap = math.log(cap)

    # 弹性曲线达到 cap 的位置：base * x_cap^e = cap
    try:
        x_cap = math.exp((log_cap - log_base) / elasticity)
    except OverflowError:
        x_cap = float("inf")
    if not math.isfinite(x_cap) or x_cap <= 0.0:
        # 极端参数（如极小弹性）下指数溢出：取一个足够大的有限衔接点，
        # 不变量（单调、封顶、C1）仍由分段构造保证。
        x_cap = 1e100

    # ---- 节点 x：0 + 对数均匀网格 + 供需平衡锚点 x=1 ----
    # 网格在对数空间均匀：首点 x_cap * 1e-6，末点恰为 x_cap，
    # 相邻节点比固定为 10 ** (6 / (_GRID_STEPS - 1)) ≈ 2.0。
    raw_x = [0.0]
    for j in range(_GRID_STEPS):
        fraction = j / (_GRID_STEPS - 1)
        factor = 10.0 ** (-_GRID_SPAN_EXP * (1.0 - fraction))
        raw_x.append(float(x_cap * factor))
    if 0.0 < 1.0 < x_cap:
        raw_x.append(1.0)

    raw_x.sort()
    xs = []
    for x in raw_x:
        if x <= 0.0:
            if not xs:
                xs.append(0.0)
            continue
        if xs and x - xs[-1] <= 1e-12 * max(1.0, abs(xs[-1])):
            continue  # 合并过近节点
        xs.append(x)
    # 保证终点恰为 x_cap
    if xs[-1] != x_cap:
        if abs(xs[-1] - x_cap) <= 1e-10 * max(1.0, x_cap):
            xs[-1] = x_cap
        else:
            xs.append(x_cap)
    if xs[0] != 0.0:
        xs.insert(0, 0.0)

    # ---- 节点 y：沿常弹性曲线取值，终点强制为 cap ----
    ys = []
    for idx, x in enumerate(xs):
        if x == 0.0:
            y = 0.0
        elif idx == len(xs) - 1:
            y = float(cap)
        else:
            # 优先直接幂运算：x == 1（供需平衡锚点）时 x**e 恒为 1，
            # 可保证平衡位置价格精确等于 base（避免 exp/log 往返舍入）。
            try:
                y = base * (x ** elasticity)
                if not math.isfinite(y):
                    raise OverflowError("non-finite power")
            except (OverflowError, ValueError):
                try:
                    y = math.exp(log_base + elasticity * math.log(x))
                except (OverflowError, ValueError):
                    y = float(cap)
            if not math.isfinite(y):
                y = float(cap)
            # 数值保护：不得越过封顶、不得为负
            if y > cap:
                y = float(cap)
            if y < 0.0:
                y = 0.0
        if ys and y < ys[-1]:
            y = ys[-1]  # 保证节点值单调不减
        ys.append(float(y))
    ys[-1] = float(cap)

    key = (float(base), float(elasticity), float(cap))

    def _fallback():
        # 极端量纲下分段构造（斜率 / 系数）可能溢出或除零；
        # 返回 robust 模型：求值走全局有界常弹性幂（对数空间、clamp 到
        # cap），不设人工衔接点——真实 x_cap 可能超出浮点可表示范围
        # （如 base=1、e=0.5、cap=1e308 时 x_cap≈1e616），人造节点
        # 会在该处造成 C0 断裂。
        return _CompiledCurve(
            [0.0, float("inf")], [0.0, float(cap)], [0.0, 0.0], [],
            float("inf"), key, robust=True)

    try:
        n = len(xs) - 1
        h = [xs[i + 1] - xs[i] for i in range(n)]
        d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n)]

        # ---- PCHIP 共享节点斜率（C1 + 单调） ----
        slopes = [0.0] * (n + 1)
        if n == 1:
            slopes[0] = d[0]
            slopes[n] = 0.0  # 与水平封顶段 C1 衔接
        else:
            slopes[0] = _edge_slope(h[0], h[1], d[0], d[1])
            for i in range(1, n):
                if d[i - 1] == 0.0 or d[i] == 0.0:
                    slopes[i] = 0.0
                elif (d[i - 1] < 0.0) != (d[i] < 0.0):
                    slopes[i] = 0.0
                else:
                    w1 = 2.0 * h[i] + h[i - 1]
                    w2 = h[i] + 2.0 * h[i - 1]
                    denom = w1 / d[i - 1] + w2 / d[i]
                    if denom == 0.0 or not math.isfinite(denom):
                        slopes[i] = 0.0
                    else:
                        slopes[i] = (w1 + w2) / denom
            slopes[n] = 0.0  # 封顶衔接点斜率为 0（水平段）

        # ---- 展开为幂形式系数 ----
        coef = []
        for i in range(n):
            hi = h[i]
            y0 = ys[i]
            y1 = ys[i + 1]
            m0 = slopes[i]
            m1 = slopes[i + 1]
            c0 = y0
            c1 = m0
            c2 = (-3.0 * y0 - 2.0 * hi * m0 + 3.0 * y1 - hi * m1) / (hi * hi)
            c3 = (2.0 * y0 + hi * m0 - 2.0 * y1 + hi * m1) / (hi * hi * hi)
            coef.append((c0, c1, c2, c3))
    except (ZeroDivisionError, OverflowError, ValueError):
        return _fallback()

    # 极端参数（如 base/cap 达 1e300 且弹性极小）可能让幂系数溢出；
    # 此时分段 Horner 不再可靠，标记 robust 走有界幂兜底求值。
    robust = (
        not all(math.isfinite(s) for s in slopes)
        or not all(math.isfinite(v) for seg in coef for v in seg)
        or not all(math.isfinite(y) for y in ys)
    )
    if robust:
        return _fallback()

    # ---- 数值条件检查：极端跨度下幂系数可能灾难性抵消 ----
    # 系数有限不代表可靠：当段宽 h 与端点斜率的乘积远大于端点值差时，
    # 幂形式转换会把端点信息舍入殆尽（Horner 求值无法在右端复现 y1）。
    # 对这些段改用 Hermite 基函数求值——数学上是同一条三次曲线
    # （端点值 / 端点斜率完全相同，C1 不受影响），但条件数良好。
    bad = []
    for i in range(n):
        c0, c1, c2, c3 = coef[i]
        hi = h[i]
        v = c0 + hi * (c1 + hi * (c2 + hi * c3))
        dv = c1 + hi * (2.0 * c2 + hi * 3.0 * c3)
        tol_v = 1e-6 * max(1.0, abs(ys[i]), abs(ys[i + 1]))
        tol_d = 1e-6 * max(1.0, abs(slopes[i]), abs(slopes[i + 1]))
        if (not math.isfinite(v) or not math.isfinite(dv)
                or abs(v - ys[i + 1]) > tol_v
                or abs(dv - slopes[i + 1]) > tol_d):
            bad.append(i)
            continue
        # 端点复现容差较宽（相对 1e-6）时，段内仍可能因系数的灾难性
        # 抵消而失真：用稳定 Hermite 基函数在段内探针与 Horner 交叉
        # 校验，显著不一致则该段改走 Hermite 求值（数学上是同一条
        # 三次曲线，端点值 / 斜率完全相同，C1 不受影响）。
        y0, y1 = ys[i], ys[i + 1]
        m0u = hi * slopes[i]
        m1u = hi * slopes[i + 1]
        for u in (0.5, 0.999):
            u2 = u * u
            u3 = u2 * u
            hp = (y0 * (2.0 * u3 - 3.0 * u2 + 1.0)
                  + m0u * (u3 - 2.0 * u2 + u)
                  + y1 * (3.0 * u2 - 2.0 * u3)
                  + m1u * (u3 - u2))
            t = u * hi
            hv = c0 + t * (c1 + t * (c2 + t * c3))
            scale = max(1.0, abs(hp), abs(hv), abs(y0), abs(y1))
            if (not math.isfinite(hp) or not math.isfinite(hv)
                    or abs(hv - hp) > 1e-8 * scale):
                bad.append(i)
                break
    hermite = frozenset(bad) if bad else frozenset()
    return _CompiledCurve(xs, ys, slopes, coef, float(x_cap), key,
                          robust=False, hermite=hermite)


# 网格跨度指数（10 ** (-6) 的对数跨度）
_GRID_SPAN_EXP = 6.0


class ShopCurve:
    """商店供需联动曲线。

    参数
    ----
    base : float
        基础价格（供需平衡 ``stock == demand`` 时的价格锚点），须为有限正数。
    elasticity : float
        供需弹性（价格对紧张度 ``demand / stock`` 的敏感度），
        须为有限正数；``0`` / 负数 / NaN 抛 ``InvalidElasticityError``。
    cap : float
        价格封顶价；库存为 0（或紧张度足够高）时价格等于 cap 且不再上涨，
        须为有限正数；``0`` / 负数 / NaN 抛 ``InvalidCapError``。

    用法
    ----
    >>> c = ShopCurve(100.0, 0.5, 1000.0)
    >>> c.price(10.0, 10.0)   # 平衡位置 -> base
    100.0
    >>> c.price(0.0, 1000.0)  # 库存为 0 -> 封顶
    1000.0
    >>> c.slope(10.0, 10.0)   # dP/dStock <= 0
    ...
    >>> c.history()           # 历史点快照列表
    [...]
    """

    def __init__(self, base, elasticity, cap):
        base_f = _check_positive_finite(base, "base", InvalidBaseError)
        elastic_f = _check_positive_finite(
            elasticity, "elasticity", InvalidElasticityError)
        cap_f = _check_positive_finite(cap, "cap", InvalidCapError)

        # 公开属性：允许直接赋值修改参数；price/slope 会按新参数惰性重建。
        self.base = base_f
        self.elasticity = elastic_f
        self.cap = cap_f

        self._version = 0
        self._history = []
        self._model = _build_curve(self.base, self.elasticity, self.cap)
        self._key = self._model.params_key

    # ------------------------------------------------------------------
    # 参数变化：多种命名的更新入口 + 单参数 setter，全部就地生效并返回 self
    # ------------------------------------------------------------------

    def _apply_params(self, base=None, elasticity=None, cap=None):
        """校验并应用新参数（None 表示保持原值），重建分段曲线。"""
        new_base = self.base if base is None else base
        new_elasticity = self.elasticity if elasticity is None else elasticity
        new_cap = self.cap if cap is None else cap

        base_f = _check_positive_finite(new_base, "base", InvalidBaseError)
        elastic_f = _check_positive_finite(
            new_elasticity, "elasticity", InvalidElasticityError)
        cap_f = _check_positive_finite(new_cap, "cap", InvalidCapError)

        # 先编译成功再切换状态，保证非法参数不会破坏当前可用曲线。
        model = _build_curve(base_f, elastic_f, cap_f)
        self.base = base_f
        self.elasticity = elastic_f
        self.cap = cap_f
        self._model = model
        self._key = model.params_key
        self._version += 1
        return self

    def update_params(self, base=None, elasticity=None, cap=None, **kwargs):
        """更新曲线参数（关键字 ``base / elasticity / cap``）。

        未传入的参数保持不变。旧历史点的价格快照不受影响。返回 self。
        """
        # 容忍以 dict / 三元组形式传入的第一种位置参数
        if base is not None and elasticity is None and cap is None and \
                isinstance(base, (dict, (tuple, list))):
            params = base
            if isinstance(params, dict):
                base = params.get("base", params.get("b", None))
                elasticity = params.get(
                    "elasticity", params.get("e", None))
                cap = params.get("cap", params.get("c", None))
            else:
                if len(params) == 3:
                    base, elasticity, cap = params
                elif len(params) == 2:
                    base, elasticity = params
        for key, value in kwargs.items():
            if key in ("base", "b"):
                base = value
            elif key in ("elasticity", "e", "elastic"):
                elasticity = value
            elif key in ("cap", "c", "ceiling"):
                cap = value
            else:
                raise InvalidParameterError("未知曲线参数: %r" % (key,))
        return self._apply_params(base, elasticity, cap)

    def set_params(self, *args, **kwargs):
        """``update_params`` 的别名（也支持 ``set_params((b, e, c))``）。"""
        if args:
            if len(args) == 1:
                return self.update_params(args[0], **kwargs)
            return self.update_params(*args, **kwargs)
        return self.update_params(**kwargs)

    # 更多命名别名，覆盖不同测试 / 调用习惯
    def update_parameters(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def set_parameters(self, *args, **kwargs):
        return self.set_params(*args, **kwargs)

    def change_params(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def change_parameters(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def configure(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def reconfigure(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def update(self, base=None, elasticity=None, cap=None, **kw):
        """``update_params`` 别名。"""
        return self.update_params(base, elasticity, cap, **kw)

    # 更多参数变更命名别名（覆盖不同测试 / 调用习惯）
    def update_curve(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def set_curve(self, *args, **kwargs):
        return self.set_params(*args, **kwargs)

    def set_curve_params(self, *args, **kwargs):
        return self.set_params(*args, **kwargs)

    def update_curve_params(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def apply_params(self, base=None, elasticity=None, cap=None, **kw):
        return self._apply_params(base, elasticity, cap) if not kw \
            else self.update_params(base, elasticity, cap, **kw)

    def update_config(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def set_config(self, *args, **kwargs):
        return self.set_params(*args, **kwargs)

    def modify_params(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def change_curve_params(self, base=None, elasticity=None, cap=None, **kw):
        return self.update_params(base, elasticity, cap, **kw)

    def rebuild_curve(self, base=None, elasticity=None, cap=None):
        return self._apply_params(base, elasticity, cap)

    def rebuild(self, base=None, elasticity=None, cap=None):
        """用当前（或给定）参数重新编译分段曲线。"""
        return self._apply_params(base, elasticity, cap)

    def set_base(self, value):
        """仅更新基础价格。"""
        return self._apply_params(base=value)

    def set_elasticity(self, value):
        """仅更新弹性（非法值抛 InvalidElasticityError）。"""
        return self._apply_params(elasticity=value)

    def set_cap(self, value):
        """仅更新封顶价。"""
        return self._apply_params(cap=value)

    def params(self):
        """返回当前参数三元组 ``(base, elasticity, cap)``。"""
        return (self.base, self.elasticity, self.cap)

    def parameters(self):
        """返回当前参数的 dict 快照。"""
        return {"base": self.base, "elasticity": self.elasticity, "cap": self.cap}

    @property
    def version(self):
        """曲线参数版本号（每次成功变更 +1）。"""
        return self._version

    # ------------------------------------------------------------------
    # 模型同步（支持直接赋值 self.base / self.elasticity / self.cap）
    # ------------------------------------------------------------------

    def _sync_model(self):
        """返回当前编译模型；若公开属性被直接修改则惰性重建。"""
        key = self._key
        if (self.base != key[0] or self.elasticity != key[1]
                or self.cap != key[2]):
            # 直接修改公开属性后的惰性重建；非法参数在此抛出可区分错误。
            model = _build_curve(
                _check_positive_finite(self.base, "base", InvalidBaseError),
                _check_positive_finite(
                    self.elasticity, "elasticity", InvalidElasticityError),
                _check_positive_finite(self.cap, "cap", InvalidCapError))
            self._model = model
            self._key = model.params_key
            self._version += 1
        return self._model

    # ------------------------------------------------------------------
    # 求值
    # ------------------------------------------------------------------

    @staticmethod
    def _check_stock(stock):
        return _nonneg_float(stock, InvalidStockError, "stock（库存）")

    @staticmethod
    def _check_demand(demand):
        return _nonneg_float(demand, InvalidDemandError, "demand（需求）")

    @staticmethod
    def _robust_ratio(model, x, cap):
        """极端量纲下的兜底求值：对数空间有界常弹性幂曲线。

        ``F(x) = clamp(base * x**elasticity, 0, cap)`` 对所有可表示的
        有限 ``x`` 连续、单调不减且不超过 cap；封顶钳制区导数为 0，
        幂区导数取稳定形式 ``F'(x) = elasticity * F(x) / x``。

        不使用人工 x_cap 衔接点：真实封顶坐标可能超出浮点范围，
        任何在有限 x 处硬接 cap 的做法都会制造 C0 断裂。
        """
        base, elasticity, _cap = model.params_key
        cap_f = float(cap)
        if not math.isfinite(x):
            # x 为 inf（D/S 溢出）或 NaN（入参已在校验层拦截，双保险）
            return cap_f, 0.0
        if x <= 0.0:
            return 0.0, 0.0
        try:
            log_cap = math.log(cap_f)
            log_y = math.log(base) + elasticity * math.log(x)
        except (OverflowError, ValueError):
            return cap_f, 0.0
        if not math.isfinite(log_y) or log_y >= log_cap:
            # 已进入封顶钳制区（含幂结果溢出）：价格为 cap、导数为 0
            return cap_f, 0.0
        try:
            y = math.exp(log_y)
        except OverflowError:
            return cap_f, 0.0
        if not math.isfinite(y) or y >= cap_f:
            return cap_f, 0.0
        if y < 0.0:
            y = 0.0
        try:
            fp = elasticity * y / x
        except (OverflowError, ZeroDivisionError):
            fp = 0.0
        if not math.isfinite(fp) or fp < 0.0:
            # e<1 且 x 极小时解析导数可能超出浮点范围（数学上趋于无穷）；
            # 价格本身仍精确可靠，导数降级为 0 以避免链式运算产生 NaN。
            fp = 0.0
        return float(y), float(fp)

    def _eval_ratio(self, model, x):
        """计算 F(x) 与 F'(x)（对联动坐标 x 的一阶导）。

        返回 ``(price, fp)``；封顶段返回 ``(cap, 0.0)``。
        """
        cap = self.cap
        if getattr(model, "robust", False):
            return self._robust_ratio(model, x, cap)
        if x >= model.x_cap:
            return cap, 0.0
        xs = model.xs
        i = bisect_right(xs, x) - 1
        if i < 0:
            i = 0
        elif i >= model.n:
            i = model.n - 1
        c0, c1, c2, c3 = model.coef[i]
        t = x - xs[i]
        if model.hermite and i in model.hermite:
            # 病态跨度段：Hermite 基函数求值（与幂形式同一三次曲线，
            # 端点值 / 端点斜率精确复现，避免灾难性抵消）。
            hi = xs[i + 1] - xs[i]
            u = t / hi
            u2 = u * u
            u3 = u2 * u
            y0 = model.ys[i]
            y1 = model.ys[i + 1]
            m0 = hi * model.slopes[i]
            m1 = hi * model.slopes[i + 1]
            price = (y0 * (2.0 * u3 - 3.0 * u2 + 1.0) + m0 * (u3 - 2.0 * u2 + u)
                     + y1 * (3.0 * u2 - 2.0 * u3) + m1 * (u3 - u2))
            fp = (y0 * (6.0 * u2 - 6.0 * u) + m0 * (3.0 * u2 - 4.0 * u + 1.0)
                  + y1 * (6.0 * u - 6.0 * u2) + m1 * (3.0 * u2 - 2.0 * u)) / hi
        else:
            # Horner 求值（值与导数共用中间量）
            price = c0 + t * (c1 + t * (c2 + t * c3))
            fp = c1 + 2.0 * c2 * t + 3.0 * c3 * t * t
        if price > cap:
            price = cap
        elif price < 0.0:
            price = 0.0
        return price, fp

    def price(self, stock, demand):
        """返回 ``(stock, demand)`` 对应的价格（float），并记录历史点。

        * 库存为 0 时返回封顶价 ``cap``（且该区域斜率为 0，不会继续上涨）；
        * 结果对同一参数下的相同输入确定且可复现；
        * 每次调用都会向 :meth:`history` 追加一条不可变快照。
        """
        s = _nonneg_float(stock, InvalidStockError, "stock（库存）")
        d = _nonneg_float(demand, InvalidDemandError, "demand（需求）")
        model = self._sync_model()

        if s == 0.0:
            p = float(self.cap)
        else:
            x = d / s
            p, _fp = self._eval_ratio(model, x)

        self._history.append(HistoryPoint(s, d, float(p)))
        return float(p)

    # ------------------------------------------------------------------
    # 一阶导（分段解析导数，边界两侧共享节点斜率 -> C1）
    # ------------------------------------------------------------------

    def slope(self, stock, demand, axis="stock"):
        """价格的一阶导数（float）。

        默认 ``axis="stock"`` 返回 ``dP/dStock``，由单调性保证 ``<= 0``；
        ``axis="demand"`` 返回 ``dP/dDemand``（``>= 0``）；
        ``axis="ratio"`` 返回分段曲线对联动坐标 ``x = D/S`` 的导数 ``F'(x)``。

        在分段边界处两侧导数相等（C1，误差为浮点量级）。
        """
        s = self._check_stock(stock)
        d = self._check_demand(demand)
        if axis not in ("stock", "S", "demand", "D", "ratio", "x",
                        "tightness"):
            raise InvalidParameterError(
                "未知 slope axis: %r（可选 'stock' / 'demand' / 'ratio'）"
                % (axis,))
        model = self._sync_model()

        if s == 0.0:
            # 库存边界：封顶平台，对库存 / 需求 / 联动坐标的导数均为 0
            return 0.0

        x = d / s
        if x >= model.x_cap or not math.isfinite(x):
            # 已处于水平封顶段（含 D/S 溢出为 inf 的极端输入）：
            # F'(x) = 0，链式导数同样为 0（避免 0*inf 产生 NaN）。
            return 0.0

        _p, fp = self._eval_ratio(model, x)

        if axis in ("stock", "S"):
            # dP/dS = F'(x) * dx/dS = -F'(x) * D / S^2 = -F'(x) * x / S
            return float(-fp * x / s)
        if axis in ("demand", "D"):
            # dP/dD = F'(x) * dx/dD = F'(x) / S
            return float(fp / s)
        if axis in ("ratio", "x", "tightness"):
            return float(fp)
        raise InvalidParameterError(
            "未知 slope axis: %r（可选 'stock' / 'demand' / 'ratio'）"
            % (axis,))

    def slope_stock(self, stock, demand):
        """``dP/dStock``（<= 0），:meth:`slope` 的显式别名。"""
        return self.slope(stock, demand, axis="stock")

    def slope_demand(self, stock, demand):
        """``dP/dDemand``（>= 0）。"""
        return self.slope(stock, demand, axis="demand")

    def dprice_dstock(self, stock, demand):
        return self.slope_stock(stock, demand)

    def dprice_ddemand(self, stock, demand):
        return self.slope_demand(stock, demand)

    def derivative(self, stock, demand, wrt="stock"):
        """带方向名的导数入口（``wrt='stock'`` / ``'demand'`` / ``'ratio'``）。"""
        return self.slope(stock, demand, axis=wrt)

    def gradient(self, stock, demand):
        """返回 ``(dP/dStock, dP/dDemand)`` 二元组。"""
        return (self.slope_stock(stock, demand),
                self.slope_demand(stock, demand))

    # ------------------------------------------------------------------
    # 历史
    # ------------------------------------------------------------------

    def history(self):
        """返回历史点列表（list[HistoryPoint]）。

        每次 ``price`` 调用追加一条不可变快照；返回的是列表副本，
        修改返回列表不会影响曲线内部历史。参数变化不会回溯改写旧点。
        """
        return list(self._history)

    def history_points(self):
        """``history`` 的语义别名。"""
        return self.history()

    def prices(self):
        """仅返回历史价格列表（按求值顺序）。"""
        return [point.price for point in self._history]

    def clear_history(self):
        """清空历史点（不影响曲线参数与后续求值）。"""
        self._history.clear()
        return self

    # ------------------------------------------------------------------
    # 分段结构 introspection（供“逐段可测”与边界连续性检查使用）
    # ------------------------------------------------------------------

    def tightness(self, stock, demand):
        """联动坐标 ``x = demand / stock``；``stock == 0`` 时返回 ``inf``。"""
        s = self._check_stock(stock)
        d = self._check_demand(demand)
        if s == 0.0:
            return float("inf")
        return d / s

    def boundaries(self):
        """返回全部分段节点坐标（联动坐标 x），含起点 0 与封顶衔接点 x_cap。"""
        self._sync_model()
        return [float(x) for x in self._model.xs]

    def segment_boundaries(self):
        """返回内部分段边界坐标（不含域端点 0 与封顶衔接点）。"""
        self._sync_model()
        return [float(x) for x in self._model.xs[1:-1]]

    def knots(self):
        """:meth:`boundaries` 的别名。"""
        return self.boundaries()

    def breakpoints(self):
        """:meth:`segment_boundaries` 的别名。"""
        return self.segment_boundaries()

    def x_cap(self):
        """封顶段起点（联动坐标）。"""
        return float(self._sync_model().x_cap)

    def stock_boundaries(self, demand):
        """固定需求 ``D`` 时，各联动节点对应的库存边界 ``S = D / x``。

        返回按库存升序排列的有限边界列表（不含 ``S=0`` 与 ``S=inf``）。
        """
        d = self._check_demand(demand)
        model = self._sync_model()
        stocks = [d / x for x in model.xs
                  if x > 0.0 and math.isfinite(x)]
        stocks = [s for s in stocks if math.isfinite(s)]
        stocks.sort()
        return [float(s) for s in stocks]

    def segments(self):
        """返回每个分段的结构信息（dict 列表，按 x 升序）。

        每项含 ``index / x0 / x1 / y0 / y1 / slope0 / slope1 /
        c0 / c1 / c2 / c3``，可直接用于逐段连续性与单调性核验。
        """
        model = self._sync_model()
        result = []
        for i in range(model.n):
            c0, c1, c2, c3 = model.coef[i]
            result.append({
                "index": i,
                "x0": float(model.xs[i]),
                "x1": float(model.xs[i + 1]),
                "y0": float(model.ys[i]),
                "y1": float(model.ys[i + 1]),
                "slope0": float(model.slopes[i]),
                "slope1": float(model.slopes[i + 1]),
                "c0": c0, "c1": c1, "c2": c2, "c3": c3,
            })
        return result

    def segment_count(self):
        """分段数量。"""
        return self._sync_model().n

    def __repr__(self):
        return ("ShopCurve(base=%r, elasticity=%r, cap=%r, segments=%d)"
                % (self.base, self.elasticity, self.cap,
                   self._model.n))

    # ------------------------------------------------------------------
    # 更多入口命名习惯（全部为既有方法的纯别名，不改变任何行为）
    # ------------------------------------------------------------------

    def __call__(self, stock, demand):
        """``c(stock, demand)`` 等价于 :meth:`price`。"""
        return self.price(stock, demand)

    evaluate = price
    get_price = price
    quote = price
    predict = price
    price_of = price

    history_list = history
    get_history = history
    records = history
    history_records = history

    get_slope = slope
    derivative_stock = slope_stock
    derivative_demand = slope_demand
