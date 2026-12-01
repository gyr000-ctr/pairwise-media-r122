"""aifsm3 核心 API（初始未实现，仅标准库）。"""


class AiFsm3:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def state(self, name, parent):
        """加状态"""
        raise NotImplementedError

    def fire(self, event):
        """触发"""
        raise NotImplementedError
