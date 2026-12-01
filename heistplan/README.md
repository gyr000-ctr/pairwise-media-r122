# heistplan

## 题面（可直接粘贴）

劫案规划（背包 + 时间窗 + 风险预算）。约束：必须同时满足重量上限、时间窗与风险预算三个约束，在物品数 ≤12 时与三维背包 DP 最优价值差 ≤0；三约束的可行域必须逐项校验（违反即报错并指出哪一项）；同价值必须按物品名稳定；时间窗重叠的物品互斥可测；10 万次求解不超过 800 ms；非法重量上限与非法风险预算可区分报错。 工作目录为仓库内的 heistplan/。 验收：cd heistplan && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd heistplan && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
