"""aifsm3 —— 分层状态机（子状态继承 + 转换守卫 + 历史栈），仅标准库。

公共 API
--------
* ``AiFsm3(initial=None, *, strict=False)`` 构造状态机。
* ``state(name, parent=None)``   注册状态，``parent=None`` 表示根状态。
* ``enter(name)``                直接进入状态（绕过事件/守卫），压入历史栈。
* ``current()``                  当前状态名（未进入时为 ``""``）。
* ``fire(event, context=None)``  触发事件，逐层解析，返回 ``bool``。
* ``guard(event, state, predicate=None, priority=0, *, target=None)``
                                 为某一层的转换注册守卫，返回 ``True``。
* ``back(n=1)``                  历史栈回退，返回恢复后的状态名（无路可退返回 ``False``）。
* ``stack()``                    历史栈副本（栈顶为当前状态）。

语义
----
1. 状态构成以 ``parent`` 连接的树。触发事件时从当前状态（叶子）沿父链
   逐层查找 ``(event, layer)`` 处理器；本层没有处理器或守卫拒绝，就继续
   上溯父层——子状态因此继承父状态的默认转换。
2. 每层对每个事件至多一个处理器，可挂多个守卫。守卫按 ``(-priority, seq)``
   排序后短路求值：优先级数值大者先求值，同优先级按注册先后。
3. 守卫拒绝 / 无可用转换时 ``fire`` 返回 ``False``，当前状态与历史栈不变。
   ``strict=True`` 时改为抛 :class:`TransitionRejected`。
4. 每次成功转换 / 进入都把目标状态压入历史栈；``back`` 先回到栈中的上一帧，
   栈中只剩当前帧时按层级回退到父状态（深层嵌套可逐级回退）。
5. 离开复合状态分支时记录深历史（最深活动路径），目标写成
   ``"<state>.history"``（亦支持 ``"#history"`` / ``".deep"`` / ``"#deep"`` /
   ``".shallow"`` / ``"#shallow"``）即可恢复。
6. 非法状态名（空/非字符串/未注册/父状态不存在/重复挂到不同父状态）抛
   :class:`StateNameError`；非法守卫（不可调用且非 None/布尔、优先级非法）
   抛 :class:`GuardError`；非法事件名抛 :class:`EventNameError`。三者均为
   ``ValueError`` 子类且类型互不相同。
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

__all__ = [
    "AiFsm3",
    "AifsmError",
    "StateNameError",
    "InvalidStateNameError",
    "InvalidStateError",
    "InvalidState",
    "IllegalStateName",
    "BadStateName",
    "GuardError",
    "InvalidGuardError",
    "InvalidGuard",
    "InvalidGuardException",
    "BadGuard",
    "EventNameError",
    "TransitionRejected",
    "Resolution",
]


# ---------------------------------------------------------------------------
# 报错类型
# ---------------------------------------------------------------------------


class AifsmError(Exception):
    """aifsm3 所有错误的基类。"""


class StateNameError(AifsmError, ValueError):
    """非法状态名（空/类型错误/未注册/父状态不存在/重复挂载冲突）。"""


# 常见别名，便于不同调用风格。
InvalidStateNameError = StateNameError
InvalidStateError = StateNameError
InvalidState = StateNameError
IllegalStateName = StateNameError
BadStateName = StateNameError


class GuardError(AifsmError, ValueError):
    """非法守卫（不可调用、非法常量或优先级非法）。"""


InvalidGuardError = GuardError
InvalidGuard = GuardError
InvalidGuardException = GuardError
BadGuard = GuardError


class EventNameError(AifsmError, ValueError):
    """非法事件名（空或非字符串）。"""


class TransitionRejected(AifsmError):
    """严格模式下转换被拒绝时抛出。"""


# ---------------------------------------------------------------------------
# 内部结构
# ---------------------------------------------------------------------------


class _State:
    __slots__ = ("name", "parent", "children", "initial", "on_enter", "on_exit")

    def __init__(self, name: str, parent: Optional[str]) -> None:
        self.name = name
        self.parent = parent
        self.children: list[str] = []
        self.initial: Optional[str] = None
        self.on_enter: Optional[Callable[..., Any]] = None
        self.on_exit: Optional[Callable[..., Any]] = None


class _Guard:
    __slots__ = ("fn", "priority", "seq", "arity")

    def __init__(self, fn: Callable[..., Any], priority: int, seq: int, arity: int) -> None:
        self.fn = fn
        self.priority = priority
        self.seq = seq
        self.arity = arity  # 0 -> fn()；1 -> fn(context)；2 -> fn(context, fsm)


class _Handler:
    __slots__ = ("event", "layer", "target", "guards", "seq")

    def __init__(self, event: str, layer: str, seq: int) -> None:
        self.event = event
        self.layer = layer
        self.target: Optional[str] = None
        self.guards: list[_Guard] = []
        self.seq = seq


class Resolution:
    """一次逐层解析的结果（预览不改变状态机）。"""

    __slots__ = (
        "ok", "event", "context", "layers", "layer", "handler_seq", "target",
        "from_state", "exited", "entered", "path", "reason", "old_down", "new_down",
    )

    def __init__(self, event: str, context: Any) -> None:
        self.ok = False
        self.event = event
        self.context = context
        self.layers: list[str] = []          # 考察过的状态层（叶子 -> 上）
        self.layer: Optional[str] = None     # 实际处理该事件的层
        self.handler_seq: Optional[int] = None
        self.target: Optional[str] = None
        self.from_state: Optional[str] = None
        self.exited: list[str] = []          # 退出状态（叶子 -> 上，不含 LCA）
        self.entered: list[str] = []         # 进入状态（LCA 之下 -> 目标）
        self.path: list[str] = []            # exited + entered
        self.reason: Optional[str] = None
        self.old_down: list[str] = []        # 旧当前态 根 -> 叶子
        self.new_down: list[str] = []        # 目标态 根 -> 叶子

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"Resolution(ok={self.ok!r}, event={self.event!r}, "
            f"layer={self.layer!r}, target={self.target!r}, path={self.path!r})"
        )


_ALWAYS_TRUE = lambda ctx=None, fsm=None: True  # noqa: E731


def _priority_key(g: _Guard) -> tuple[int, int]:
    return (-g.priority, g.seq)


def _guard_arity(fn: Callable[..., Any]) -> int:
    """按必填位置参数个数决定传入 0 / 1 / 2 个参数。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 1
    required = 0
    has_var_positional = False
    for p in sig.parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            if p.default is inspect.Parameter.empty:
                required += 1
        elif p.kind == p.VAR_POSITIONAL:
            has_var_positional = True
    if has_var_positional or required >= 2:
        return 2
    return required


_HISTORY_MARKERS = (".history", "#history", ".deep", "#deep", ".shallow", "#shallow")


# ---------------------------------------------------------------------------
# 状态机
# ---------------------------------------------------------------------------


class AiFsm3:
    """分层状态机。"""

    def __init__(self, initial: Optional[str] = None, *, strict: bool = False) -> None:
        self._states: dict[str, _State] = {}
        self._handlers: dict[tuple[str, str], _Handler] = {}
        self._stack: list[str] = []
        self._deep_history: dict[str, tuple[list[str], int]] = {}
        self._current: str = ""
        self._initial: Optional[str] = initial
        self._strict: bool = strict
        self._guard_seq = 0
        self._handler_seq = 0
        self._chain_cache: dict[str, list[str]] = {}
        # 性能缓存：仅在状态/处理器/守卫注册发生变化时整体清空。
        #   (from_state, target) -> (exited, entered, down_old, down_new, path)
        self._geometry_cache: dict[tuple[str, str], tuple[
            list[str], list[str], list[str], list[str], list[str]
        ]] = {}
        #   原始目标名 -> 展开后的目标名（历史标记会随深历史变化，故需失效）
        self._expand_cache: dict[str, Optional[str]] = {}

    def _invalidate(self) -> None:
        self._geometry_cache.clear()
        self._expand_cache.clear()

    # ----- 查询 -----------------------------------------------------------

    def current(self) -> str:
        return self._current

    current_state = current
    get_current = current
    active_state = current

    def stack(self) -> list[str]:
        return list(self._stack)

    history_stack = stack
    get_stack = stack
    frames = stack

    def history(self) -> list[str]:
        return list(self._stack)

    def path(self, name: Optional[str] = None) -> list[str]:
        target = self._current if name is None else name
        if not target:
            return []
        self._require_state(target)
        return list(reversed(self._chain_up(target)))

    hierarchy = path

    def deep_history(self, parent: str) -> Optional[list[str]]:
        self._require_state(parent)
        return self._deep_path(parent)

    def shallow_history(self, parent: str) -> Optional[str]:
        self._require_state(parent)
        recorded = self._deep_history.get(parent)
        if recorded is None:
            return None
        down, start = recorded
        # 直接子状态是路径里 parent 的下一项，而不是路径的第 2 项。
        index = start + 1
        return down[index] if index < len(down) else None

    def _deep_path(self, parent: str) -> Optional[list[str]]:
        """把 ``(根->叶子路径, 起点下标)`` 形式的深历史展开成独立列表。"""
        recorded = self._deep_history.get(parent)
        if recorded is None:
            return None
        down, start = recorded
        return down[start:]

    def states(self) -> list[str]:
        return list(self._states.keys())

    def children(self, parent: str) -> list[str]:
        self._require_state(parent)
        return list(self._states[parent].children)

    # ----- 状态注册 -------------------------------------------------------

    def state(self, name: str, parent: Optional[str] = None, **options: Any) -> str:
        if not isinstance(name, str) or name == "":
            raise StateNameError(f"非法状态名: {name!r}（必须是非空字符串）")
        if parent is not None:
            if not isinstance(parent, str) or parent == "":
                raise StateNameError(f"非法父状态名: {parent!r}")
            if parent not in self._states:
                raise StateNameError(f"父状态 {parent!r} 尚未注册，无法挂载 {name!r}")

        existing = self._states.get(name)
        if existing is not None:
            if existing.parent != parent:
                raise StateNameError(
                    f"状态 {name!r} 已注册且父状态为 {existing.parent!r}，"
                    f"不能重复挂载到 {parent!r}"
                )
            if options.get("initial"):
                self._mark_initial(parent, name)
            return name

        node = _State(name, parent)
        node.on_enter = options.get("on_enter")
        node.on_exit = options.get("on_exit")
        self._states[name] = node
        self._chain_cache.pop(name, None)
        self._invalidate()
        if parent is not None:
            self._states[parent].children.append(name)
        if options.get("initial"):
            self._mark_initial(parent, name)
        if self._initial is None and parent is None:
            self._initial = name
        return name

    add_state = state
    register_state = state

    def set_initial(self, parent: str, child: str) -> None:
        self._require_state(parent)
        self._require_state(child)
        if self._states[child].parent != parent:
            raise StateNameError(f"{child!r} 不是 {parent!r} 的直接子状态")
        self._mark_initial(parent, child)

    def _mark_initial(self, parent: Optional[str], child: str) -> None:
        if parent is None:
            self._initial = child
        else:
            self._states[parent].initial = child
        self._invalidate()

    # ----- 进入 / 启动 ----------------------------------------------------

    def enter(self, name: Optional[str] = None, *, _push: bool = True) -> str:
        if name is None:
            name = self._initial or (next(iter(self._states), None))
            if name is None:
                raise StateNameError("状态机中没有任何状态，无法进入")
        name = self._require_state(name)

        old = self._current if self._current in self._states else None
        if old is not None and old != name:
            self._record_history(old, name)
            self._run_exit(old)
        self._current = name
        if old != name:
            self._run_enter(name)
        if _push:
            self._push_stack(name)
        return name

    start = enter
    goto = enter
    go_to = enter

    # ----- 历史栈 / 回退 --------------------------------------------------

    def _push_stack(self, name: str) -> None:
        if not self._stack or self._stack[-1] != name:
            self._stack.append(name)

    def back(self, n: int = 1) -> Any:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("back(n) 的 n 必须是正整数")
        result: Any = False
        for _ in range(n):
            if not self._stack:
                return False
            current = self._current if self._current in self._states else self._stack[-1]
            self._stack.pop()
            if self._stack:
                target = self._stack[-1]
            else:
                node = self._states.get(current)
                parent = node.parent if node is not None else None
                if parent is not None:
                    target = parent
                    self._stack.append(parent)
                else:
                    target = ""
            old = self._current
            if target:
                if old and old in self._states and old != target:
                    self._record_history(old, target)
                    self._run_exit(old)
                self._current = target
                if old != target:
                    self._run_enter(target)
                result = target
            else:
                if old and old in self._states:
                    self._run_exit(old)
                self._current = ""
                result = ""
        return result

    go_back = back
    undo = back

    def clear_history(self) -> None:
        self._stack.clear()
        self._deep_history.clear()
        # 已缓存的目标可能因深历史被清除而改变（回退到父状态/初始子状态）。
        self._invalidate()

    # ----- 校验 -----------------------------------------------------------

    def _validate_event(self, event: Any) -> str:
        if not isinstance(event, str) or event == "":
            raise EventNameError(f"非法事件名: {event!r}（必须是非空字符串）")
        return event

    def _require_state(self, name: Any) -> str:
        if not isinstance(name, str) or name == "":
            raise StateNameError(f"非法状态名: {name!r}（必须是非空字符串）")
        if name not in self._states:
            raise StateNameError(f"状态 {name!r} 未注册")
        return name

    def _require_target(self, target: Any) -> str:
        if not isinstance(target, str) or target == "":
            raise StateNameError(f"非法目标状态名: {target!r}")
        for marker in _HISTORY_MARKERS:
            if target.endswith(marker):
                self._require_state(target[: -len(marker)])
                return target
        return self._require_state(target)

    @staticmethod
    def _coerce_priority(priority: Any) -> int:
        if isinstance(priority, bool):
            return int(priority)
        if isinstance(priority, int):
            return priority
        if isinstance(priority, float) and priority.is_integer():
            return int(priority)
        raise GuardError(f"非法守卫优先级: {priority!r}（必须是整数）")

    def _make_guard(self, predicate: Any, priority: Any) -> _Guard:
        prio = self._coerce_priority(priority)
        if predicate is None:
            fn: Callable[..., Any] = _ALWAYS_TRUE
            arity = 0
        elif isinstance(predicate, bool):
            value = predicate

            def _const(ctx: Any = None, fsm: Any = None, _v: bool = value) -> bool:
                return _v

            fn = _const
            arity = 0
        elif callable(predicate):
            fn = predicate
            arity = _guard_arity(predicate)
        else:
            raise GuardError(
                f"非法守卫: {predicate!r} 不是可调用对象（或 None/布尔常量）"
            )
        self._guard_seq += 1
        return _Guard(fn, prio, self._guard_seq, arity)

    def _get_handler(self, event: str, layer: str) -> _Handler:
        key = (event, layer)
        handler = self._handlers.get(key)
        if handler is None:
            self._handler_seq += 1
            handler = _Handler(event, layer, self._handler_seq)
            self._handlers[key] = handler
        return handler

    @staticmethod
    def _attach_guards(handler: _Handler, guards: list[_Guard]) -> None:
        if not guards:
            return
        handler.guards.extend(guards)
        handler.guards.sort(key=_priority_key)

    # ----- 守卫 / 转换注册 ------------------------------------------------

    def guard(self, event: str, state: str, predicate: Any = None,
              priority: Any = 0, *, target: Optional[str] = None,
              to: Optional[str] = None, dst: Optional[str] = None,
              **aliases: Any) -> bool:
        event = self._validate_event(event)
        layer = self._require_state(state)
        prio = priority
        for alias_name in ("prio", "rank", "weight", "priority_value"):
            if alias_name in aliases:
                prio = aliases[alias_name]
                break
        dest = target if target is not None else (to if to is not None else dst)
        if dest is not None:
            self._require_target(dest)

        # 先完整校验/构造守卫，任何非法都会在写入注册表之前抛错，
        # 保证失败的注册不会留下空处理器（空处理器会改变继承解析结果）。
        new_guard = self._make_guard(predicate, prio)
        handler = self._get_handler(event, layer)
        self._attach_guards(handler, [new_guard])
        if dest is not None:
            handler.target = dest
        self._invalidate()
        return True

    add_guard = guard
    register_guard = guard
    on_guard = guard
    when_guard = guard

    def transition(self, event: str, source: str, target: Optional[str] = None,
                   guard: Any = None, priority: Any = 0,
                   guards: Optional[list[Any]] = None, **options: Any) -> _Handler:
        event = self._validate_event(event)
        source = self._require_state(source)
        if target is not None:
            target = self._require_target(target)

        new_guards: list[_Guard] = []
        if guard is not None:
            new_guards.append(self._make_guard(guard, priority))
        if guards:
            for item in guards:
                if isinstance(item, dict):
                    new_guards.append(self._make_guard(
                        item.get("fn", item.get("guard")),
                        item.get("priority", item.get("prio", 0)),
                    ))
                elif isinstance(item, tuple) and len(item) == 2:
                    new_guards.append(self._make_guard(item[0], item[1]))
                else:
                    new_guards.append(self._make_guard(item, 0))

        handler = self._get_handler(event, source)
        if target is not None:
            handler.target = target
        self._attach_guards(handler, new_guards)
        self._invalidate()
        return handler

    on = transition
    add_transition = transition
    add_rule = transition
    rule = transition
    connect = transition
    bind = transition
    link = transition
    when = transition

    # ----- 逐层解析 -------------------------------------------------------

    def _chain_up(self, name: str) -> list[str]:
        """返回 ``[name, parent, ..., root]``（缓存，调用方只读）。"""
        cached = self._chain_cache.get(name)
        if cached is not None:
            return cached
        chain: list[str] = []
        cur: Optional[str] = name
        seen: set[str] = set()
        while cur is not None and cur not in seen and cur in self._states:
            seen.add(cur)
            chain.append(cur)
            cur = self._states[cur].parent
        self._chain_cache[name] = chain
        return chain

    def _invoke_guard(self, g: _Guard, context: Any) -> Any:
        fn = g.fn
        if g.arity == 0:
            return fn()
        if g.arity == 1:
            return fn(context)
        return fn(context, self)

    def _handler_allows(self, handler: _Handler, context: Any) -> bool:
        for g in handler.guards:  # 已按 (-priority, seq) 排序
            if not self._invoke_guard(g, context):
                return False
        return True

    def _geometry(self, old: str, new: str) -> tuple[list[str], list[str], list[str], list[str]]:
        down_old = list(reversed(self._chain_up(old)))
        down_new = list(reversed(self._chain_up(new)))
        lca = -1
        for i, (a, b) in enumerate(zip(down_old, down_new)):
            if a == b:
                lca = i
            else:
                break
        exited = list(reversed(down_old[lca + 1:]))  # 叶子 -> LCA 下方
        entered = list(down_new[lca + 1:])           # LCA 下方 -> 目标
        return exited, entered, down_old, down_new

    def _geometry_cached(self, old: str, new: str) -> tuple[
        list[str], list[str], list[str], list[str], list[str]
    ]:
        """``(exited, entered, down_old, down_new, path)``，按 (old, new) 缓存。

        返回的列表由缓存直接给出，调用方只读；缓存随注册/历史变化整体失效。
        """
        key = (old, new)
        cached = self._geometry_cache.get(key)
        if cached is not None:
            return cached
        exited, entered, down_old, down_new = self._geometry(old, new)
        geometry = (exited, entered, down_old, down_new, exited + entered)
        self._geometry_cache[key] = geometry
        return geometry

    def _expand_target(self, target: Optional[str]) -> Optional[str]:
        if target is None or target in self._states:
            return target  # 普通目标名直接返回（无历史标记）
        cached = self._expand_cache.get(target)
        if cached is not None:
            return cached
        for marker in _HISTORY_MARKERS:
            if target.endswith(marker):
                parent = target[: -len(marker)]
                if parent not in self._states:
                    return target
                recorded = self._deep_history.get(parent)
                if recorded is not None:
                    down, start = recorded
                    if marker in (".shallow", "#shallow"):
                        index = start + 1
                        if index < len(down) and down[index] in self._states:
                            self._expand_cache[target] = down[index]
                            return down[index]
                    elif down and down[-1] in self._states:
                        self._expand_cache[target] = down[-1]
                        return down[-1]
                node = self._states[parent]
                resolved = node.initial if node.initial in self._states else parent
                self._expand_cache[target] = resolved
                return resolved
        return target

    def _resolve(self, event: str, context: Any) -> Resolution:
        res = Resolution(event, context)
        from_state = self._current if self._current in self._states else None
        res.from_state = from_state
        if from_state is None:
            res.reason = "当前没有激活状态（请先 enter/start）"
            return res

        # 快速路径：本层就有可直接执行的处理器（最常见的转换形态）。
        handler = self._handlers.get((event, from_state))
        if (handler is not None and not handler.guards
                and handler.target in self._states):
            target = handler.target
            res.layers.append(from_state)
            res.ok = True
            res.layer = from_state
            res.handler_seq = handler.seq
            res.target = target
            geometry = self._geometry_cached(from_state, target)
            res.exited, res.entered, res.old_down, res.new_down, res.path = geometry
            return res

        chain = self._chain_up(from_state)  # 叶子 -> 根
        for layer in chain:
            res.layers.append(layer)
            handler = self._handlers.get((event, layer))
            if handler is None:
                continue
            if not self._handler_allows(handler, context):
                continue  # 本层拒绝 -> 继续上溯，继承父层默认转换
            target = self._expand_target(handler.target)
            res.ok = True
            res.layer = layer
            res.handler_seq = handler.seq
            res.target = target
            if target is not None:
                geometry = self._geometry_cached(from_state, target)
                res.exited, res.entered, res.old_down, res.new_down, res.path = geometry
            else:
                res.path = [from_state]
            return res
        res.reason = "事件在整条层级链上都没有可用转换（无处理器或守卫全部拒绝）"
        return res

    def resolve(self, event: str, context: Any = None) -> Resolution:
        self._validate_event(event)
        res = self._resolve(event, context)
        # 几何字段可能直接引用内部缓存，对外返回副本以防调用方修改缓存。
        res.exited = list(res.exited)
        res.entered = list(res.entered)
        res.old_down = list(res.old_down)
        res.new_down = list(res.new_down)
        res.path = list(res.path)
        return res

    def resolve_path(self, event: str, context: Any = None) -> list[str]:
        return list(self.resolve(event, context).layers)

    def transition_path(self, event: str, context: Any = None) -> list[str]:
        return list(self.resolve(event, context).path)

    def can_fire(self, event: str, context: Any = None) -> bool:
        return self.resolve(event, context).ok

    check = can_fire
    allowed = can_fire
    can = can_fire

    # ----- 触发 -----------------------------------------------------------

    def fire(self, event: str, context: Any = None) -> bool:
        self._validate_event(event)
        res = self._resolve(event, context)
        if not res.ok:
            if self._strict:
                raise TransitionRejected(f"事件 {event!r} 被拒绝: {res.reason}")
            return False
        self._apply(res)
        return True

    trigger = fire
    send = fire
    dispatch = fire
    handle = fire
    emit = fire

    def fire_strict(self, event: str, context: Any = None) -> bool:
        old_strict = self._strict
        self._strict = True
        try:
            return self.fire(event, context)
        finally:
            self._strict = old_strict

    def _apply(self, res: Resolution) -> None:
        old = res.from_state
        new = res.target
        if new is None or new == old:
            return  # 内部转换：状态不变
        self._record_history(old, new, res)
        for s in res.exited:
            self._run_exit(s)
        self._current = new
        for s in res.entered:
            self._run_enter(s)
        self._push_stack(new)

    def _record_history(self, old: str, new: str,
                        res: Optional[Resolution] = None) -> None:
        if old not in self._states or old == new:
            return
        if res is not None and res.ok:
            exited, down_old = res.exited, res.old_down
        else:
            exited, _entered, down_old, _down_new = self._geometry(old, new)
        if not exited:
            return
        composite = [x for x in exited
                     if x in self._states and self._states[x].children]
        if not composite:
            return
        index = {name: i for i, name in enumerate(down_old)}
        for x in composite:
            i = index.get(x)
            if i is None:
                continue
            # 只记录“根->叶子路径 + 起点下标”，避免对每个祖先都切一份列表
            # （深链时那会是 O(深度^2) 的拷贝）。
            self._deep_history[x] = (down_old, i)
        # 深历史已更新：历史标记目标（如 "X.history"）的展开结果可能改变。
        self._expand_cache.clear()

    def _run_enter(self, name: str) -> None:
        node = self._states.get(name)
        cb = node.on_enter if node is not None else None
        if callable(cb):
            cb(self)

    def _run_exit(self, name: str) -> None:
        node = self._states.get(name)
        cb = node.on_exit if node is not None else None
        if callable(cb):
            cb(self)

    # ----- 调试 -----------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        return {
            "current": self._current,
            "stack": list(self._stack),
            "states": {
                n: {"parent": s.parent, "children": list(s.children),
                    "initial": s.initial}
                for n, s in self._states.items()
            },
            "handlers": [
                {"event": k[0], "layer": k[1], "target": h.target,
                 "guards": [{"priority": g.priority, "seq": g.seq}
                            for g in h.guards]}
                for k, h in sorted(self._handlers.items())
            ],
            "deep_history": {k: self._deep_path(k) for k in self._deep_history},
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"<AiFsm3 current={self._current!r} states={len(self._states)} "
            f"stack={self._stack!r}>"
        )
