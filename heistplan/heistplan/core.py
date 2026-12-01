"""heistplan 核心 API（初始未实现，仅标准库）。"""


class HeistPlan:
    def __init__(self, weight, time, risk):
        """构造"""
        raise NotImplementedError

    def plan(self, items):
        """规划"""
        raise NotImplementedError

    def check(self, items):
        """校验"""
        raise NotImplementedError
