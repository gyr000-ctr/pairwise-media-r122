"""shopcurve 核心 API（初始未实现，仅标准库）。"""


class ShopCurve:
    def __init__(self, base, elasticity, cap):
        """构造"""
        raise NotImplementedError

    def price(self, stock, demand):
        """价格"""
        raise NotImplementedError

    def history(self):
        """历史点"""
        raise NotImplementedError
