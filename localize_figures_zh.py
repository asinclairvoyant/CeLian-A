from __future__ import annotations

import re
import runpy
import shutil
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Chinese_pic"
OUT.mkdir(exist_ok=True)

ZH_FONT = "Droid Sans Fallback"
for font_path in (
    Path("/mnt/c/Windows/Fonts/simhei.ttf"),
    Path("/mnt/c/Windows/Fonts/msyh.ttc"),
):
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        ZH_FONT = font_manager.FontProperties(fname=font_path).get_name()
        break

EXACT = {
    "Cycle": "循环次数", "Battery ID": "电池编号", "Battery": "电池",
    "Charging policy": "充电策略", "Policy": "策略", "Observed points": "实测点",
    "Predicted curve": "预测曲线", "Overall linear fit": "总体线性拟合",
    "Mean charging time": "平均充电时间（分钟）", "Mean charge time": "平均充电时间（分钟）",
    "Observed mean charge time (min)": "实测平均充电时间（分钟）",
    "Predicted charge time (min)": "预测充电时间（分钟）",
    "Mean SOH_smooth": "平均平滑健康状态", "SOH_smooth": "平滑后SOH",
    "MAE": "平均绝对误差", "RMSE": "均方根误差", "LOOCV RMSE": "留一交叉验证均方根误差",
    "Observed 1-150": "第1–150循环实测值", "Predicted 151-200": "第151–200循环预测值",
    "95% bootstrap CI": "95% Bootstrap置信区间", "observed policies": "实测策略",
    "empirical Pareto front": "实证Pareto前沿", "feasible grid": "可行解网格",
    "Pareto front": "Pareto前沿", "knee": "膝点",
    "fastest observed": "实测最快策略", "minimum degradation": "最低衰减策略",
    "recommended compromise": "推荐折中策略", "model-based knee": "模型膝点",
    "preferred compromise": "首选折中方案", "fastest": "最快策略",
    "lowest degradation": "最低衰减策略",
    r"Observed degradation $D\times10^5$": "实测衰减 D×10⁵",
    r"Degradation $D\times10^5$": "衰减 D×10⁵",
    "Degradation metric 10⁵ρ": "衰减指标10⁵ρ",
    "Policy (ordered by mean degradation)": "充电策略（按平均衰减排序）",
    "Charging-time trajectories of 49 batteries\nblue: raw values; red: centered 15-cycle rolling median":
        "49块电池的充电时间变化轨迹\n蓝色：原始值；红色：居中15循环滚动中位数",
    "Low-SOC exposure": "低SOC区间暴露", "High-SOC exposure": "高SOC区间暴露",
    "Cycles 151–200: leave-one-battery-out prediction versus observation (P + rho + charging strategy)":
        "第151–200循环：逐电池留一法预测值与实测值对比（P + ρ + 充电策略）",
}

REPLACEMENTS = [
    ("Mean Charging Time by Battery", "各电池平均充电时间"),
    ("Mean Charging Time by Policy", "各策略平均充电时间"),
    ("Error bars: SEM (standard error of the mean)", "误差棒:均值标准误差SEM"),
    ("error bars: SEM", "误差棒:均值标准误差SEM"),
    ("Charging time", "充电时间"), ("charging time", "充电时间"),
    ("panel-specific y scale", "各子图纵轴独立缩放"),
    ("Curves of 49 Batteries by Policy", "49块电池按策略分组曲线"),
    ("Curves", "曲线"), ("Mean", "平均"),
    ("Battery 1 and Curves Below 0.99 Removed", "已移除电池1及低于0.99的曲线"),
    ("9 Policies", "9种策略"), ("49 Batteries", "49块电池"),
    ("Only Batteries with 200 Cycles", "仅含完成200次循环的电池"),
    ("Cycle 0-150", "第0–150循环"), ("Cycle 21-150", "第21–150循环"),
    ("Cycle 21-200", "第21–200循环"),
    ("Validation batteries", "验证集电池"), ("test batteries", "测试集电池"),
    ("Nine test batteries", "9块测试电池"),
    ("Nine test batteries", "9块测试集电池"), ("power-law forecast", "幂律预测"),
    ("Predicted vs. actual", "预测值与实测值"), ("Predicted", "预测"), ("Actual", "实测"),
    ("Effect of early-data length", "早期数据长度的影响"),
    ("Early-cycle cutoff N", "早期循环截止点 N"), ("SOH error", "健康状态误差"),
    ("Feature ablation at N=150", "N=150时的特征消融"),
    ("Standardized coefficient", "标准化系数"), ("HC3 95% CI", "HC3 95%置信区间"),
    ("Standardized SOC-interval effects", "标准化SOC区间效应"),
    ("Dunn pairwise comparisons with Holm adjustment", "经Holm校正的Dunn两两比较"),
    ("Cell value: Holm-adjusted p", "单元格数值：Holm校正后的p值"),
    ("Policy comparison", "策略比较"), ("ordered by mean degradation", "按平均衰减排序"),
    ("Observed degradation", "实测衰减"), ("Degradation", "衰减"),
    ("Observed charging policies", "实测充电策略"),
    ("Pareto frontier and compromise candidate", "Pareto前沿与折中候选方案"),
    ("Time–degradation Pareto frontier", "时间–衰减Pareto前沿"),
    ("Enlarged lower-left region of empirical Pareto frontier", "实证Pareto前沿左下区域放大图"),
    ("empirical Pareto frontier", "实证Pareto前沿"),
    ("rho vs. slope", "ρ与斜率的关系"), ("Battery rho", "电池ρ"),
    ("cycles", "循环"), ("mean definition", "均值定义"), ("slope per cycle", "每循环斜率"),
    ("Observed", "实测"), ("Policy", "策略"),
]

def zh(value):
    if not isinstance(value, str) or not value:
        return value
    if value in EXACT:
        return EXACT[value]
    s = value
    s = re.sub(r"Battery\s+(\d+)", r"电池\1", s)
    for a, b in REPLACEMENTS:
        s = s.replace(a, b)
    s = re.sub(
        r"Nine 测试集电池: 幂律预测 \(P_rho_strategy, b=([0-9.]+)\)",
        r"9块测试电池：幂律预测（P、ρ及充电策略，b=\1）", s,
    )
    return s

_set_text = Text.set_text
def set_text(self, s):
    return _set_text(self, zh(s))
Text.set_text = set_text

# 用户要求成图不保留主标题或说明性子图标题；电池编号属于必要的子图标识，予以保留。
_axes_set_title = Axes.set_title
def _no_axes_title(self, label, *args, **kwargs):
    if re.fullmatch(r"Battery\s+\d+(?:\s+RMSE=[0-9.]+)?", str(label)):
        return _axes_set_title(self, zh(label), *args, **kwargs)
    self.title.set_text("")
    return self.title
Axes.set_title = _no_axes_title

def _no_suptitle(self, t, **kwargs):
    if getattr(self, "_suptitle", None) is not None:
        self._suptitle.set_text("")
    return getattr(self, "_suptitle", None)
Figure.suptitle = _no_suptitle

_fig_savefig = Figure.savefig
def savefig(self, fname, *args, **kwargs):
    target = OUT / Path(str(fname)).name
    if target.suffix.lower() != ".png":
        return None
    for item in self.findobj(match=Text):
        # 中文使用黑体，纯拉丁字符使用 DejaVu Sans。
        if re.search(r"[\u3400-\u9fff]", item.get_text()):
            item.set_fontfamily([ZH_FONT, "DejaVu Sans"])
        else:
            item.set_fontfamily(["DejaVu Sans", ZH_FONT])
    kwargs.setdefault("facecolor", "white")
    return _fig_savefig(self, target, *args, **kwargs)
Figure.savefig = savefig

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", ZH_FONT],
    "axes.unicode_minus": False,
})

_read_csv = pd.read_csv
def read_csv(path, *args, **kwargs):
    p = Path(path)
    candidates = [p, ROOT / p, ROOT / "csv" / p.name, ROOT / "q2_results" / p.name,
                  ROOT / "q3_results" / p.name, ROOT / "q4_results" / p.name]
    for candidate in candidates:
        if candidate.exists():
            return _read_csv(candidate, *args, **kwargs)
    return _read_csv(path, *args, **kwargs)
pd.read_csv = read_csv

SCRIPTS = [
    "plot_chargetime_sem.py", "plot_chargetime_sem_by_policy.py",
    "analyze_chargetime_trends.py", "plot_dSOH_rho_by_policy.py",
    "calculate_dsoh_window130_150.py", "plot_validation_battery_rho_vs_slope.py",
    "q2_strategy_life_analysis.py", "q2_plot_standardized_soc_effects.py",
    "plot_q3_validation_40_batteries.py", "q3_battery_life_prediction.py",
    "q4_multiobjective_optimization.py", "q4_plot_empirical_pareto_zoom.py",
    "plot_all_soh_smooth.py",
]

only_script = os.environ.get("LOCALIZE_ONLY")
for script in SCRIPTS:
    if only_script and script != only_script:
        continue
    print(f"正在生成：{script}", flush=True)
    script_path = ROOT / "python" / script
    runpy.run_path(str(script_path), run_name="__main__")

# 已经完全中文或无文字的图片直接纳入统一输出目录。
for source in ROOT.rglob("*.png") if not only_script else []:
    if OUT in source.parents:
        continue
    if source.name.startswith("微信图片_") or re.fullmatch(r"battery_\d+_SOH_smooth\.png", source.name):
        continue
    target = OUT / source.name
    if not target.exists():
        shutil.copy2(source, target)

print(f"完成：{len(list(OUT.glob('*.png')))} 张图片 -> {OUT}")
