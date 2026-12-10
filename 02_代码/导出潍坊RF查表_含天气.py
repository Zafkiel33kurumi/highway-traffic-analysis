# -*- coding: utf-8 -*-
"""训练含天气特征的随机森林，导出 86 条路的查表（日期类型×天气×小时）。

用法：python3 02_代码/导出潍坊RF查表_含天气.py
输出：09_警力调度演示/数据/潍坊RF预测_含天气.json
"""
import glob, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "12_潍坊路况" / "01_原始数据"
PROFILE = BASE / "09_警力调度演示" / "数据" / "潍坊道路画像.json"
CACHE = BASE / "09_警力调度演示" / "数据" / "潍坊天气_2026.json"
OUT = BASE / "09_警力调度演示" / "数据" / "潍坊RF预测_含天气.json"

H, RS = 60, 42
CUT = pd.Timestamp("2026-10-26")
HOLIDAYS = {f"2026-09-{d:02d}" for d in range(25, 28)} | {f"2026-10-{d:02d}" for d in range(1, 8)}
WX = ["Clear", "Cloudy", "LightRain", "HeavyRain", "LightSnow"]

def fetch_weather():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=36.7311&longitude=119.1732"
           "&start_date=2026-08-11&end_date=2026-11-10"
           "&hourly=precipitation,cloud_cover,snowfall,weather_code&timezone=Asia%2FShanghai")
    data = json.loads(urllib.request.urlopen(url, timeout=60).read().decode())
    CACHE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data

def classify(p, c, s, code):
    if s > 0 or code in (71, 73, 75, 77, 85, 86):
        return "LightSnow"
    if p >= 4:
        return "HeavyRain"
    if p > 0:
        return "LightRain"
    if c >= 60:
        return "Cloudy"
    return "Clear"

def load():
    files = sorted(glob.glob(str(RAW / "历史交通路况信息*.csv")))
    df = pd.concat([pd.read_csv(f, encoding="gbk") for f in files], ignore_index=True)
    df["时间"] = pd.to_datetime(df["时间"].astype(str))
    df = df.drop_duplicates(["道路名称", "时间"]).sort_values(["道路名称", "时间"])
    df["cong"] = (df["拥堵指数"] >= 1.5).astype(int)
    df["hour"] = df["时间"].dt.hour
    df["date"] = df["时间"].dt.strftime("%Y-%m-%d")
    df["daytype"] = np.where(df["date"].isin(HOLIDAYS), 2,
                             np.where(df["时间"].dt.dayofweek >= 5, 1, 0))
    wx = fetch_weather()["hourly"]
    w = pd.DataFrame({
        "hour_key": pd.to_datetime(wx["time"]),
        "precip": wx["precipitation"], "cloud": wx["cloud_cover"],
        "snow": wx["snowfall"], "code": wx["weather_code"],
    })
    w["weather"] = [classify(p, c, s, k) for p, c, s, k in
                    zip(w["precip"], w["cloud"], w["snow"], w["code"])]
    df["hour_key"] = df["时间"].dt.floor("h")
    df = df.merge(w[["hour_key", "weather"]], on="hour_key", how="left")
    df["weather"] = df["weather"].fillna("Clear")
    df["wx_code"] = df["weather"].map({k: i for i, k in enumerate(WX)})
    df["road_code"] = df["道路名称"].astype("category").cat.codes
    return df

def pair(df):
    left = df[["道路名称", "时间", "daytype", "hour", "wx_code", "road_code"]].copy()
    left["t_target"] = left["时间"] + pd.Timedelta(minutes=H)
    right = df[["道路名称", "时间", "cong"]].rename(columns={"时间": "t_actual", "cong": "y"})
    out = pd.merge_asof(left.sort_values("t_target"), right.sort_values("t_actual"),
                        left_on="t_target", right_on="t_actual", by="道路名称",
                        tolerance=pd.Timedelta("15min"), direction="nearest")
    return out.dropna(subset=["y"])

def evals(y, p):
    return {"auc": round(float(roc_auc_score(y, p)), 4), "n": int(len(y))}

df = load()
print("rows", len(df), "天气分布", df["weather"].value_counts().to_dict())
tr_all = pair(df)
tr = pair(df[df["时间"] < CUT]); te = pair(df[df["时间"] >= CUT])
F = ["road_code", "daytype", "hour", "wx_code"]
m_eval = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
m_eval.fit(tr[F], tr["y"])
p = m_eval.predict_proba(te[F])[:, 1]
print("含天气 RF 测试", evals(te["y"], p))

# 对照：不含天气
m0 = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
m0.fit(tr[["road_code", "daytype", "hour"]], tr["y"])
p0 = m0.predict_proba(te[["road_code", "daytype", "hour"]])[:, 1]
print("不含天气 RF 测试", evals(te["y"], p0))

# 全量训练导出
m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
m.fit(tr_all[F], tr_all["y"])
names = sorted(df["道路名称"].unique()); code = {n: i for i, n in enumerate(names)}
prof = json.loads(PROFILE.read_text(encoding="utf-8"))["stations"]
out = {}
for sid in prof:
    block = {}
    for dt in (0, 1, 2):
        key = ["workday", "weekend", "holiday"][dt]
        block[key] = {}
        for wi, wk in enumerate(WX):
            X = pd.DataFrame({"road_code": [code.get(sid, -1)] * 24, "daytype": [dt] * 24,
                              "hour": list(range(24)), "wx_code": [wi] * 24})
            block[key][wk] = [round(float(x) * 100, 2) for x in m.predict_proba(X)[:, 1]]
    out[sid] = block
payload = {"meta": {"model": "RandomForestClassifier", "features": ["road", "daytype", "hour", "weather"],
                    "weather": WX, "trees": 300, "rows": int(len(tr_all))},
           "stations": out}
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", OUT, "stations", len(out))
