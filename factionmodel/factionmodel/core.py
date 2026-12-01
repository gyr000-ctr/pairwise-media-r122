"""factionmodel 核心 API（初始未实现，仅标准库）。"""


class FactionModel:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def influence(self, a, b, w):
        """设影响"""
        raise NotImplementedError

    def apply(self, faction, delta):
        """施加事件"""
        raise NotImplementedError
