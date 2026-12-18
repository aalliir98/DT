"""Build a self-contained Persian results viewer from the paired CSV files."""
import json
from pathlib import Path

import pandas as pd

from .report import TOL

KEYS = ["algorithm", "function", "instance", "run"]
TRAJECTORY_ERRORS = ["mse_direct", "mse_recursive", "mse_teacher"]
MODES = [
    ("policy", "gap_original50", "مدل بازخوردی در برابر الگوریتم، ۵۰ ارزیابی"),
    ("gap_direct50", "gap_original50", "تقلید مستقیم در برابر الگوریتم، ۵۰ ارزیابی"),
    ("policy", "average", "مدل بازخوردی در برابر میانگین ده نقطهٔ برتر، ۵۰ ارزیابی"),
    ("policy500", "gap_original500", "مدل بازخوردی در برابر الگوریتم، سقف ۵۰۰ ارزیابی"),
    ("gap_learned500", "gap_original500", "مدل همراه جست‌وجوی محلی در برابر الگوریتم، ۵۰۰ ارزیابی"),
    ("gap_learned500", "gap_elite500", "اثر جایگزینی میانگین با مدل در جست‌وجوی محلی، ۵۰۰ ارزیابی"),
]


def aggregate(data):
    for path, columns in [("feedback.csv", ["policy", "average"]), ("extended.csv", ["policy500"])]:
        other = pd.read_csv(path)
        data = data.merge(other[KEYS+columns], on=KEYS, how="left", validate="one_to_one")
    if len(data) != 16800 or data.isna().any().any():
        raise ValueError("Incomplete benchmark")
    results = []
    for left, right, title in MODES:
        groups = []
        for (algo, fid), subset in data.groupby(["algorithm", "function"]):
            d = subset[left]-subset[right]
            groups.append([algo, int(fid), int((d < -TOL).sum()),
                           int((d.abs() <= TOL).sum()), int((d > TOL).sum())])
        results.append([title, groups])
    return results


def trajectory_errors(data):
    grouped = data.groupby("algorithm")[TRAJECTORY_ERRORS]
    return {
        "median": grouped.median().to_dict(orient="index"),
        "mean": grouped.mean().to_dict(orient="index"),
    }


if __name__ == "__main__":
    data = pd.read_csv("results.csv")
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    page = template.replace("/*DATA*/[]", json.dumps(aggregate(data)))
    page = page.replace("/*TRAJECTORY*/{}", json.dumps(trajectory_errors(data)))
    Path("results.html").write_text(page, encoding="utf-8")
