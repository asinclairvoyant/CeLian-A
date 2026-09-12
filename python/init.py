"""附录支撑脚本共用的路径与输出目录接口。"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "csv"
SOH_DIR = ROOT / "SOH_smooth"
Q2_DIR = ROOT / "q2_results"
Q3_DIR = ROOT / "q3_results"
Q4_DIR = ROOT / "q4_results"
CHINESE_FIGURE_DIR = ROOT / "Chinese_pic"


def ensure_output_dirs() -> None:
    """创建全部计算结果与绘图输出目录。"""
    for path in (DATA_DIR, SOH_DIR, Q2_DIR, Q3_DIR, Q4_DIR, CHINESE_FIGURE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def data_file(name: str) -> Path:
    """返回题目输入或问题一派生 CSV 的绝对路径。"""
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"缺少数据文件：{path}")
    return path

