# 附录 A 支撑文件列表（仅 Python 文件）

本附录列出可单独运行、便于复核各题计算与绘图过程的支撑程序。附录 B 不再单独设置 Markdown 文件，其完整程序正文对应 `所有代码.py`；该文件已将下列实现直接整合在同一文件中，不依赖这些支撑程序运行。

`init.py`　统一定义项目路径、结果目录创建及数据文件定位接口。

`Problem1.1.py`　整理逐循环充电时间，计算逐电池 SEM 与单点定义的 dSOH、rho，并恢复 Battery 1 平滑 SOH 图。

`Plot1.1.py`　绘制 Battery 1 的原始/去离群 SOH、容量及充电时间 SVG 曲线。

`Plot1.2.py`　识别 SOH 离群点，绘制 49 块电池与九种策略的多组平滑 SOH 曲线并导出策略均值表。

`Plot1.3.py`　绘制 49 块电池平均充电时间与均值标准误差（SEM）图。

`Plot1.4.py`　按充电策略汇总充电时间并绘制九种策略的均值与 SEM 图。

`Plot1.5.py`　计算逐电池充电时间趋势、线性斜率和 Spearman 相关，并绘制 49 块电池轨迹图。

`Problem1.2.py`　以第 130—150 循环均值计算逐电池、逐策略 dSOH 与 rho 衰减指标。

`Plot1.6.py`　绘制九种策略的 dSOH、rho 均值与 SEM 对比图。

`Problem1.3.py`　拟合 40 块非测试电池第 151—200 循环的平滑 SOH 线性斜率。

`Plot1.7.py`　检验早期 rho 与后续 SOH 斜率的 Pearson、Spearman 相关并绘图。

`Problem2.1.py`　完成策略差异检验、Dunn–Holm 比较、参数/区间暴露回归及 Bootstrap 推断。

`Plot2.1.py`　绘制标准化低 SOC、高 SOC 区间倍率暴露效应及置信区间。

`Problem3.1.py`　提取早期健康特征，选择幂律模型，验证并预测第 151—200 循环 SOH 与 80% SOH 寿命。

`Plot3.1.py`　绘制 40 块验证电池第 151—200 循环预测值与实测值对比图。

`Problem4.1.py`　建立充电时间/衰减模型，执行实证与连续 Pareto 多目标优化、Bootstrap 稳健性分析。

`Plot4.1.py`　绘制实证 Pareto 前沿左下区域及推荐策略放大图。

`Plot4.2.py`　绘制候选策略进入 Pareto 前沿和被选为膝点的 Bootstrap 概率图。

`PlotAll.py`　按统一中文图形规范批量重绘并汇集全部 PNG 图像。

`所有代码.py`　附录 B 的完整程序正文；直接内置上述全部计算与绘图实现，不导入、读取或执行 `init.py`、`Problem*.py`、`Plot*.py`、`PlotAll.py` 等其他 Python 源文件，并由文件末尾的主控函数按顺序运行。
