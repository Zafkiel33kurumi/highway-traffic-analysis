# -*- coding: utf-8 -*-
"""训练随机森林（道路×周末×小时），把 86 条路的预测导出成查表 JSON。

用法：python3 02_代码/导出潍坊RF查表.py
输出：09_警力调度演示/数据/潍坊RF预测.json
"""
import glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "12_潍坊路况" / "01_原始数据"
OUT = BASE / "09_警力调度演示" / "数据" / "潍坊RF预测.json"
PROFILE = BASE / "09_警力调度演示" / "数据" / "潍坊道路画像.json"
H, RS = 60, 42

def load():
    files = sorted(glob.glob(str(RAW / "历史交通路况信息*.csv")))
    df = pd.concat([pd.read_csv(f, encoding="gbk") for f in files], ignore_index=True)
    df["时间"] = pd.to_datetime(df["时间"].astype(str))
    df = df.drop_duplicates(["道路名称", "时间"]).sort_values(["道路名称", "时间"])
    df["cong"] = (df["拥堵指数"] >= 1.5).astype(int)
    df["weekend"] = (df["时间"].dt.dayofweek >= 5).astype(int)
    df["hour"] = df["时间"].dt.hour
    return df

def pair(df):
    left = df[["道路名称", "时间", "weekend", "hour"]].copy()
    left["t_target"] = left["时间"] + pd.Timedelta(minutes=H)
    right = df[["道路名称", "时间", "cong"]].rename(columns={"时间": "t_actual", "cong": "y"})
    out = pd.merge_asof(left.sort_values("t_target"), right.sort_values("t_actual"),
                        left_on="t_target", right_on="t_actual", by="道路名称",
                        tolerance=pd.Timedelta("15min"), direction="nearest")
    return out.dropna(subset=["y"])

df = load()
print("rows", len(df), df["时间"].min(), "~", df["时间"].max())
tr = pair(df)
names = sorted(df["道路名称"].unique())
code = {n: i for i, n in enumerate(names)}
tr["road_code"] = tr["道路名称"].map(code)
m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
m.fit(tr[["road_code", "weekend", "hour"]], tr["y"])

prof = json.loads(PROFILE.read_text(encoding="utf-8"))
stations = prof.get("stations", {})
out = {}
missing = []
for sid in stations:
    if sid not in code:
        missing.append(sid); continue
    block = {"workday": [], "weekend": []}
    for wk, key in ((0, "workday"), (1, "weekend")):
        X = pd.DataFrame({"road_code": [code[sid]] * 24, "weekend": [wk] * 24, "hour": list(range(24))})
        p = m.predict_proba(X)[:, 1] * 100
        block[key] = [round(float(x), 2) for x in p]
    out[sid] = block

# 缺失道路退回画像拥堵概率（hourly × 100）
for sid in missing:
    info = stations[sid]
    hourly = info.get("hourly") or [0] * 24
    out[sid] = {"workday": [round(float(x) * 100, 2) for x in hourly],
                "weekend": [round(float(x) * 100, 2) for x in hourly]}

payload = {"meta": {"model": "RandomForestClassifier", "features": ["road", "weekend", "hour"],
                    "trees": 300, "min_samples_leaf": 20, "trained_rows": int(len(tr)),
                    "missing_fallback": missing},
           "stations": out}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", OUT, "stations", len(out), "missing", len(missing))
print("样例", list(out.items())[0][0], out[list(out)[0]]["workday"][:5])
