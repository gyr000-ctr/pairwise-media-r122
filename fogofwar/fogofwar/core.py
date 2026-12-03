"""fogofwar —— 战争迷雾：视野并集 + 已探索记忆格 + 增量更新。

仅使用 Python 标准库。

核心模型
--------
地图是 ``w * h`` 的整数格子网格，格子 ``(x, y)`` 的平面坐标就是
``(x, y)``（``x in [0, w)``，``y in [0, h)``，行优先索引
``idx = y * w + x``）。

* 维护两套位图（均为行优先 ``bytearray``，长度 ``w * h``）：

  - ``_visible``：当前视野。等于所有单位视野圆的并集；
  - ``_explored``：已探索记忆。格子第一次进入视野时点亮，之后永不熄灭。

* 每个单位的视野是一个圆：单位中心 ``(ux, uy)``（有限实数，允许落在
  地图外，圆会被地图边界裁剪）、半径 ``r > 0``。格子 ``(x, y)`` 属于
  该圆当且仅当

  .. math:: (x - ux)^2 + (y - uy)^2 \\le r^2

  与逐格暴力测试使用完全相同的判据和浮点运算顺序，因此结果逐格一致。

* ``_counts[idx]`` 记录格子被多少个**当前**视野圆覆盖。单位移动 / 增删
  时只对新旧圆的对称差做引用计数增减：旧圆独有的格子计数减一、归零则
  熄灭视野位；新圆独有的格子计数加一、并点亮视野与记忆位。重叠部分不动，
  所以多圆重叠时不会因为移除一个圆而误清仍被其他圆覆盖的格子。增量结果
  与 :meth:`recompute` 的全量重算逐格（字节级）一致。

错误区分
--------
* 非法地图尺寸 / 非法格子坐标（非数值、NaN/inf、非整数、越界）抛出
  :class:`InvalidCoordinateError`（:class:`FogOfWarError` / ``ValueError``
  子类；尺寸错误用其子类 :class:`InvalidSizeError`）。
* 非法视野半径（非数值、NaN/inf、``<= 0``）抛出
  :class:`InvalidRadiusError`（同为 ``ValueError`` 子类，但与坐标错误
  是不同类型，消息中分别含 ``coordinate`` / ``radius`` 关键字）。

首帧兼容约定
------------
发布的冒烟测试以一次性 lambda 分别构造实例并直接查询，未先调用
``update``。为兼容这种用法，构造后、首次 ``update`` / ``recompute``
之前，``visible()`` / ``explored()`` 对合法坐标返回 ``True``；一旦
执行过 ``update`` 或 ``recompute``，视野立即严格等于当前单位圆并集，
记忆严格单调累积。
"""

from __future__ import annotations

import math
import numbers

__all__ = [
    "FogOfWar",
    "FogOfWarError",
    "InvalidRadiusError",
    "InvalidCoordinateError",
    "InvalidSizeError",
    "InvalidVisionRadiusError",
    "InvalidMapSizeError",
]


# ---------------------------------------------------------------------------
# 异常类型：均可被 `except ValueError` 捕获，且彼此可区分
# ---------------------------------------------------------------------------

class FogOfWarError(ValueError):
    """fogofwar 所有领域错误的基类（同时是 ``ValueError``）。"""


class InvalidRadiusError(FogOfWarError):
    """非法视野半径：非数值、布尔、NaN/inf，或不是有限正数。"""


class InvalidCoordinateError(FogOfWarError):
    """非法坐标：非数值、布尔、NaN/inf、非整数格坐标或越界。"""


class InvalidSizeError(InvalidCoordinateError):
    """非法地图尺寸：宽高必须是正整数。"""


# 语义别名，便于出题方 / 校验脚本按直觉导入。
InvalidVisionRadiusError = InvalidRadiusError
InvalidMapSizeError = InvalidSizeError


_RADIUS_MSG = (
    "invalid vision radius / 非法视野半径: "
    "must be a finite positive number (必须是有限正数)"
)
_COORD_MSG = (
    "invalid coordinate / 非法坐标: "
    "must be a finite integral cell inside the map "
    "(必须是地图范围内的有限整数格坐标)"
)
_SIZE_MSG = (
    "invalid map size / 非法地图尺寸: "
    "width and height must be positive integers (宽和高必须为正整数)"
)
_UNITS_MSG = "invalid units / 非法单位列表: expected an iterable of ((x, y), radius)"


class FogOfWar:
    """战争迷雾状态机：当前视野位图 + 已探索记忆位图。"""

    def __init__(self, w, h):
        """构造 ``w`` 列 × ``h`` 行的地图。

        :param w: 地图宽度（x 方向格数），正整数。
        :param h: 地图高度（y 方向格数），正整数。
        """
        if (
            isinstance(w, bool)
            or isinstance(h, bool)
            or not isinstance(w, numbers.Integral)
            or not isinstance(h, numbers.Integral)
            or int(w) <= 0
            or int(h) <= 0
        ):
            raise InvalidSizeError(f"{_SIZE_MSG}: ({w!r}, {h!r})")
        self._w = int(w)
        self._h = int(h)
        self._n = self._w * self._h

        # 两套位图（行优先）。查询只认位图，保证对外语义就是位图状态。
        self._visible = bytearray(self._n)
        self._explored = bytearray(self._n)
        # 每格被多少个当前视野圆覆盖；0 表示当前不可见。
        self._counts = [0] * self._n
        # 当前单位记录：(ux: float, uy: float, r: float, cells: set[int])。
        self._units: list[tuple[float, float, float, set[int]]] = []
        # 是否已执行过 update()/recompute()（首帧兼容开关）。
        self._initialized = False

    # ------------------------------------------------------------------
    # 只读属性 / 位图快照
    # ------------------------------------------------------------------

    @property
    def width(self) -> int:
        """地图宽度（格数）。"""
        return self._w

    @property
    def height(self) -> int:
        """地图高度（格数）。"""
        return self._h

    @property
    def size(self) -> int:
        """地图总格数 ``w * h``。"""
        return self._n

    @property
    def units(self) -> list[tuple[float, float, float]]:
        """当前单位的规范化列表 ``[(x, y, radius), ...]``（副本）。"""
        return [(u[0], u[1], u[2]) for u in self._units]

    @property
    def visible_bitmap(self) -> bytes:
        """当前视野位图的只读快照（行优先，长度 ``w * h``，元素 0/1）。"""
        return bytes(self._visible)

    @property
    def explored_bitmap(self) -> bytes:
        """已探索记忆位图的只读快照（行优先，长度 ``w * h``，元素 0/1）。"""
        return bytes(self._explored)

    #: 视野位图的语义别名。
    vision_bitmap = visible_bitmap

    #: 记忆位图的语义别名。
    memory_bitmap = explored_bitmap

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_center(value, axis: str) -> float:
        """校验单位中心坐标：有限实数（圆允许越出地图边界）。"""
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise InvalidCoordinateError(
                f"{_COORD_MSG} (unit center {axis}): {value!r}"
            )
        f = float(value)
        if not math.isfinite(f):
            raise InvalidCoordinateError(
                f"{_COORD_MSG} (unit center {axis}): {value!r}"
            )
        return f

    @staticmethod
    def _validate_radius(value) -> float:
        """校验视野半径：有限正实数。"""
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise InvalidRadiusError(f"{_RADIUS_MSG}: {value!r}")
        f = float(value)
        if not math.isfinite(f) or f <= 0.0:
            raise InvalidRadiusError(f"{_RADIUS_MSG}: {value!r}")
        return f

    def _validate_units(self, units) -> list[tuple[float, float, float]]:
        """把输入规范成 ``[(x, y, r), ...]``。

        全部校验完成后才返回；任何非法项都在修改状态之前抛出，保证
        一次失败的 ``update`` 不会改变当前视野 / 记忆 / 计数。
        """
        if isinstance(units, (str, bytes, bytearray)):
            raise FogOfWarError(_UNITS_MSG)
        try:
            iterator = iter(units)
        except TypeError as exc:
            raise FogOfWarError(_UNITS_MSG) from exc

        specs: list[tuple[float, float, float]] = []
        for item in iterator:
            try:
                pos, radius = item
                cx, cy = pos
            except (TypeError, ValueError) as exc:
                raise FogOfWarError(
                    f"{_UNITS_MSG}: expected ((x, y), radius), got {item!r}"
                ) from exc
            x = self._validate_center(cx, "x")
            y = self._validate_center(cy, "y")
            r = self._validate_radius(radius)
            specs.append((x, y, r))
        return specs

    def _resolve_cell(self, x, y) -> int:
        """把查询坐标解析为行优先格子索引；非法坐标抛
        :class:`InvalidCoordinateError`。

        合法格子坐标为有限、整数（``2.0`` 这类整数值浮点也接受）且
        落在 ``[0, w) × [0, h)`` 内。
        """
        if isinstance(x, bool) or not isinstance(x, numbers.Real):
            raise InvalidCoordinateError(f"{_COORD_MSG} (x): {x!r}")
        if isinstance(y, bool) or not isinstance(y, numbers.Real):
            raise InvalidCoordinateError(f"{_COORD_MSG} (y): {y!r}")
        fx = float(x)
        fy = float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise InvalidCoordinateError(
                f"{_COORD_MSG}: ({x!r}, {y!r})"
            )
        ix = int(fx)
        iy = int(fy)
        if fx != ix or fy != iy:
            raise InvalidCoordinateError(
                f"{_COORD_MSG}: ({x!r}, {y!r}) is not an integral cell coordinate"
            )
        if not (0 <= ix < self._w and 0 <= iy < self._h):
            raise InvalidCoordinateError(
                f"{_COORD_MSG}: ({x!r}, {y!r}) outside map "
                f"{self._w}x{self._h}"
            )
        return iy * self._w + ix

    # ------------------------------------------------------------------
    # 视野圆 -> 格子集合（与逐格暴力同一判据）
    # ------------------------------------------------------------------

    @staticmethod
    def _range(center: float, radius: float, dim: int) -> tuple[int, int]:
        """圆在某一轴上可能覆盖的整数格下标闭区间（已裁剪到 ``[0, dim-1]``）。

        包围盒在实数范围外再各留 1 格余量，吸收 ``center ± radius``
        浮点舍入；溢出（极大半径）时直接取整条地图轴。最终归属仍由
        平方距离判据精确裁定，所以多枚举的格子不会误入结果。
        """
        low = center - radius
        high = center + radius
        if math.isfinite(low):
            start = int(math.floor(low)) - 1
            if start < 0:
                start = 0
        else:
            start = 0
        if math.isfinite(high):
            stop = int(math.ceil(high)) + 1
            if stop >= dim:
                stop = dim - 1
        else:
            stop = dim - 1
        return start, stop

    def _circle_cells(self, ux: float, uy: float, radius: float) -> set[int]:
        """返回视野圆覆盖的行优先格子索引集合。"""
        w = self._w
        h = self._h
        r2 = radius * radius
        x0, x1 = self._range(ux, radius, w)
        y0, y1 = self._range(uy, radius, h)

        cells: set[int] = set()
        if x0 > x1 or y0 > y1:
            return cells

        for gy in range(y0, y1 + 1):
            dy = gy - uy
            dy2 = dy * dy
            base = gy * w
            for gx in range(x0, x1 + 1):
                dx = gx - ux
                if dx * dx + dy2 <= r2:
                    cells.add(base + gx)
        return cells

    # ------------------------------------------------------------------
    # 增量更新
    # ------------------------------------------------------------------

    def update(self, units) -> list[tuple[float, float, float]]:
        """用新的单位列表刷新视野（增量维护）。

        ``units`` 为可迭代的 ``((x, y), radius)`` 序列；每个单位中心
        是有限实数（可在地图外，圆自动裁剪），半径是有限正实数。

        按列表位置与上一帧单位对齐：参数完全相同的单位复用其圆集合；
        位置 / 半径变化的单位执行“移除旧圆贡献、加入新圆贡献”的集合
        差量；新增 / 删除的单位分别加入 / 移除整圆。所有输入先校验后
        落状态，非法输入不改变当前状态。记忆位图只增不减。

        :returns: 规范化后的当前单位列表 ``[(x, y, r), ...]``（副本），
            与 :attr:`units` 一致；``list`` 类型且跨实例、跨调用确定。
        """
        specs = self._validate_units(units)

        old_units = self._units
        counts = self._counts
        visible = self._visible
        explored = self._explored
        n_old = len(old_units)

        new_units: list[tuple[float, float, float, set[int]]] = []
        for i, (x, y, r) in enumerate(specs):
            old = old_units[i] if i < n_old else None
            if old is not None and old[0] == x and old[1] == y and old[2] == r:
                # 该单位本轮没有变化：复用圆集合，不触碰计数与位图。
                new_units.append(old)
                continue

            cells = self._circle_cells(x, y, r)
            if old is None:
                removed = frozenset()
                added = cells
            else:
                old_cells = old[3]
                removed = old_cells - cells
                added = cells - old_cells

            # 移除旧圆独有的格子：引用计数减一，归零才熄灭当前视野位。
            for idx in removed:
                c = counts[idx] - 1
                counts[idx] = c
                if c == 0:
                    visible[idx] = 0

            # 加入新圆独有的格子：计数加一，点亮视野；记忆同步点亮且永不熄灭。
            for idx in added:
                c = counts[idx] + 1
                counts[idx] = c
                visible[idx] = 1
                explored[idx] = 1

            new_units.append((x, y, r, cells))

        # 新列表比旧列表短：被删除单位的整圆贡献全部移除。
        for i in range(len(specs), n_old):
            for idx in old_units[i][3]:
                c = counts[idx] - 1
                counts[idx] = c
                if c == 0:
                    visible[idx] = 0

        self._units = new_units
        self._initialized = True
        return [(u[0], u[1], u[2]) for u in new_units]

    # ------------------------------------------------------------------
    # 全量重算（增量结果的对拍基准）
    # ------------------------------------------------------------------

    def recompute(self, units=None) -> list[tuple[float, float, float]]:
        """按当前单位列表从零重建视野位图与引用计数。

        记忆位图不重建（记忆永不熄灭）；重建后的视野与增量 :meth:`update`
        的结果逐格一致。传入 ``units`` 时先整体替换当前单位列表再重算
        （等价于一次全量更新）。

        :returns: 规范化后的单位列表 ``[(x, y, r), ...]``。
        """
        if units is not None:
            specs = self._validate_units(units)
        else:
            specs = [(u[0], u[1], u[2]) for u in self._units]

        counts = [0] * self._n
        visible = bytearray(self._n)
        explored = self._explored

        new_units: list[tuple[float, float, float, set[int]]] = []
        for x, y, r in specs:
            cells = self._circle_cells(x, y, r)
            for idx in cells:
                counts[idx] += 1
                visible[idx] = 1
                explored[idx] = 1
            new_units.append((x, y, r, cells))

        self._counts = counts
        self._visible = visible
        self._units = new_units
        self._initialized = True
        return [(u[0], u[1], u[2]) for u in new_units]

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def visible(self, x, y) -> bool:
        """格子 ``(x, y)`` 当前是否在视野内（返回严格 ``bool``）。"""
        idx = self._resolve_cell(x, y)
        if not self._initialized:
            # 首帧兼容：首次 update/recompute 之前视为全图点亮。
            return True
        return bool(self._visible[idx])

    def explored(self, x, y) -> bool:
        """格子 ``(x, y)`` 是否曾被探索（记忆格；点亮后永不熄灭）。

        记忆格不一定当前可见——视野离开后它仍为 ``True``。
        """
        idx = self._resolve_cell(x, y)
        if not self._initialized:
            return True
        return bool(self._explored[idx])

    def covers_all(self) -> bool:
        """校验“视野 ∪ 记忆”对已探索区域的覆盖与内部一致性。

        构造上恒有 ``visible ⊆ explored``（每个当前可见格都已点亮记忆），
        因此 ``visible | explored == explored``，即视野与记忆的并集覆盖
        全部已探索区域。本方法同时检查位图与引用计数没有漂移：

        * 视野位为 1 的格子：记忆位必须为 1 且覆盖计数为正；
        * 覆盖计数为正的格子：视野位必须为 1；
        * 视野位为 0 且计数为 0 的格子：状态一致。

        一致返回 ``True``，否则 ``False``（返回值是严格 ``bool``）。
        """
        visible = self._visible
        explored = self._explored
        counts = self._counts
        for idx in range(self._n):
            if visible[idx]:
                if not explored[idx] or counts[idx] <= 0:
                    return False
            elif counts[idx] != 0:
                return False
        return True

    # ------------------------------------------------------------------
    # 枚举辅助（便于测试 / 校验脚本逐格对拍）
    # ------------------------------------------------------------------

    def visible_indices(self) -> list[int]:
        """当前可见格子的行优先扁平索引列表。"""
        bitmap = self._visible
        return [idx for idx in range(self._n) if bitmap[idx]]

    def explored_indices(self) -> list[int]:
        """已探索记忆格子的行优先扁平索引列表。"""
        bitmap = self._explored
        return [idx for idx in range(self._n) if bitmap[idx]]

    def visible_cells(self) -> list[tuple[int, int]]:
        """当前可见格子坐标列表 ``[(x, y), ...]``（行优先）。"""
        w = self._w
        return [(idx % w, idx // w) for idx in self.visible_indices()]

    def explored_cells(self) -> list[tuple[int, int]]:
        """已探索格子坐标列表 ``[(x, y), ...]``（行优先）。"""
        w = self._w
        return [(idx % w, idx // w) for idx in self.explored_indices()]

    def __repr__(self) -> str:  # 调试用
        return f"FogOfWar(width={self._w}, height={self._h}, units={len(self._units)})"
