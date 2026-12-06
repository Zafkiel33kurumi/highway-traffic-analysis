# ===================== 生成「潍坊指挥平台」数据 =====================
# 把 12_潍坊路况 的清洗数据，转换成 09_警力调度演示 能直接读取的
#   数据/潍坊道路.json        —— 86 条重点道路的静态属性
#   数据/潍坊道路画像.json    —— 道路 × 日期类型 × 天气 × 24 小时 的画像
#
# 选取规则：按记录数取前 86 条道路（覆盖 98.6% 记录），其中
#   64 条城区道路 + 22 条高速/外围道路，保持原平台"两条干线"的布局。
#
# 指标映射（潍坊数据只有拥堵指数和平均速度）：
#   [0] 拥堵指数 × 100   （平台原字段 flow，页面显示时除以 100）
#   [1] 平均速度 km/h    （平台原字段 speed）
#   [2] 严重拥堵概率 %   （指数 ≥ 1.8，平台原字段 occ）
#   [3] 拥堵概率 %       （指数 ≥ 1.5，平台原字段 prob）
#
# 用法：python3 12_潍坊路况/02_代码/生成指挥平台数据.py

from pathlib import Path
from datetime import date
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT.parent
CLEAN = ROOT / "03_清洗数据" / "潍坊路况_清洗.csv.gz"
WEATHER = ROOT / "01_原始数据" / "天气_OpenMeteo_20260811_20261110.csv"
OUT = PROJ / "09_警力调度演示" / "数据"

CONG_THR = 1.5       # 拥堵：实际行程时间是畅通的 1.5 倍
SEVERE_THR = 1.8     # 严重拥堵
ROAD_LIMIT = 86
LINE1_SIZE = 64
LINE2_SIZE = 22

DTS = ["workday", "weekend", "holiday"]
WXS = ["Clear", "Cloudy", "LightRain", "HeavyRain", "LightSnow", "HeavySnow"]
WX_CN = {"Clear": "晴", "Cloudy": "多云", "LightRain": "小雨",
         "HeavyRain": "大雨", "LightSnow": "小雪", "HeavySnow": "大雪"}

# 2026 年 8-11 月的法定节假日（中秋 + 国庆）；没有调休表，按常见安排处理
HOLIDAYS = set()
for d in range(25, 28):
    HOLIDAYS.add(date(2026, 9, d))
for d in range(1, 8):
    HOLIDAYS.add(date(2026, 10, d))


def load_data():
    df = pd.read_csv(CLEAN, parse_dates=["时间"])
    w = pd.read_csv(WEATHER, parse_dates=["time"])
    w = w.rename(columns={"time": "小时"})
    w["wx"] = np.select(
        [w["snowfall"] > 0, w["precipitation"] >= 2.5,
         w["precipitation"] > 0.05, w["weather_code"].isin([0, 1])],
        ["LightSnow", "HeavyRain", "LightRain", "Clear"], default="Cloudy")
    df["小时"] = df["时间"].dt.floor("h")
    df = df.merge(w[["小时", "precipitation", "snowfall", "weather_code", "wx"]],
                  on="小时", how="left")
    df["wx"] = df["wx"].fillna("Clear")
    df["hour"] = df["时间"].dt.hour

    def dtype(ts):
        d = ts.date()
        if d in HOLIDAYS:
            return "holiday"
        return "weekend" if ts.dayofweek >= 5 else "workday"

    df["day_type"] = df["时间"].map(dtype)
    return df


def pick_roads(df):
    counts = df.groupby("道路名称").size().sort_values(ascending=False)
    # 乡道/村道不作为重点保通对象，优先选主干道和高速
    candidates = [r for r in counts.index if ("乡道" not in r and "村道" not in r)]
    top = candidates[:ROAD_LIMIT]
    speed = df.groupby("道路名称")["平均速度"].mean()
    is_hw = lambda name: ("高速" in name) or ("高架" in name)

    line2 = [r for r in top if is_hw(r)]
    rest = [r for r in top if not is_hw(r)]
    need = LINE2_SIZE - len(line2)
    line2 += sorted(rest, key=lambda r: speed.get(r, 0), reverse=True)[:need]
    line1 = [r for r in top if r not in set(line2)]
    # 数量兜底：万一高速/高架不足或过多
    line1 = line1[:LINE1_SIZE]
    line2 = line2[:LINE2_SIZE]
    return sorted(line1), sorted(line2), counts


def cell_stats(cell):
    idx = float(cell["拥堵指数"].mean())
    spd = float(cell["平均速度"].mean())
    pc = float((cell["拥堵指数"] >= CONG_THR).mean() * 100)
    ps = float((cell["拥堵指数"] >= SEVERE_THR).mean() * 100)
    return [idx * 100, spd, ps, pc]


def shrink(cell, parent, prior, k=30, k0=10):
    """小样本向同道路同时段收缩，并始终混入道路整体先验。"""
    p = cell_stats(parent)
    if len(cell) == 0:
        base = p
    else:
        c = cell_stats(cell)
        w = len(cell) / (len(cell) + k)
        base = [w * c[j] + (1 - w) * p[j] for j in range(4)]
    n = len(cell)
    return [round((n * base[j] + k0 * prior[j]) / (n + k0), 1) for j in range(4)]


def build_profile(road_df):
    """道路 × 日型 × 天气 × 24 小时，样本不足时逐级回退。"""
    grid = {}
    prior = cell_stats(road_df)
    for dt in DTS:
        sub_dt = road_df[road_df["day_type"] == dt]
        if len(sub_dt) < 30:
            fallback = "weekend" if dt == "holiday" else "workday"
            sub_dt = road_df[road_df["day_type"] == fallback]
        if len(sub_dt) < 30:
            sub_dt = road_df
        block = {}
        for wx in WXS:
            sub = sub_dt[sub_dt["wx"] == wx]
            if len(sub) < 10:
                sub = sub_dt
            rows = []
            for h in range(24):
                parent = sub_dt[sub_dt["hour"] == h]
                if len(parent) < 10:
                    parent = sub_dt[(sub_dt["hour"] >= h - 1) & (sub_dt["hour"] <= h + 1)]
                if len(parent) < 10:
                    parent = road_df[road_df["hour"] == h]
                if len(parent) < 10:
                    parent = road_df
                rows.append(shrink(sub[sub["hour"] == h], parent, prior))
            block[wx] = rows
        grid[dt] = block
    return grid


def main():
    print("读取清洗数据与天气…")
    df = load_data()
    line1, line2, counts = pick_roads(df)
    selected = line1 + line2
    sub = df[df["道路名称"].isin(selected)].copy()

    roads, stations = [], {}
    for i, name in enumerate(selected, start=1):
        line = "城区道路" if name in line1 else "高速外围"
        road_df = sub[sub["道路名称"] == name]
        hourly_idx = road_df.groupby("hour")["拥堵指数"].mean()
        hourly_cong = [float((road_df[road_df["hour"] == h]["拥堵指数"] >= CONG_THR).mean())
                       if len(road_df[road_df["hour"] == h]) else 0.0 for h in range(24)]
        peak = int(hourly_idx.idxmax()) if len(hourly_idx) else 12
        base_speed = round(float(road_df["平均速度"].mean()), 1)
        base_index = round(float(road_df["拥堵指数"].mean()), 3)
        cong_rate = round(float((road_df["拥堵指数"] >= CONG_THR).mean() * 100), 1)
        severe_rate = round(float((road_df["拥堵指数"] >= SEVERE_THR).mean() * 100), 1)
        wet = road_df[road_df["wx"].isin(["LightRain", "HeavyRain"])]["拥堵指数"]
        dry = road_df[road_df["wx"].isin(["Clear", "Cloudy"])]["拥堵指数"]
        wx_sens = round(float(wet.mean() - dry.mean()) * 10, 1) if len(wet) and len(dry) else 0.0

        roads.append({
            "idx": i, "sid": name, "name": name, "line": line, "dir": "双向",
            "lanes": 4 if ("高速" in name or "高架" in name) else 2,
            "baseSpeed": base_speed, "baseFlow": round(base_index * 100, 1),
            "baseOcc": severe_rate,
            "speedRatio": 1.0, "flowRatio": 1.0, "occRatio": 1.0,
            "hourly": [round(x, 4) for x in hourly_cong],
            "n": int(len(road_df)),
            "note": "车道数为估计值；数据源不含检测器状态",
        })
        stations[name] = {
            "station_id": name, "name": name, "line": line,
            "baseSpeed": base_speed, "baseFlow": round(base_index * 100, 1),
            "baseOcc": severe_rate, "congRate": cong_rate,
            "peakHour": peak, "hourly": [round(x, 4) for x in hourly_cong],
            "wxSensitivity": wx_sens, "grid": build_profile(road_df),
            "n": int(len(road_df)),
        }
        print(f"  {i:02d}/{len(selected)} {name}（{len(road_df):,} 条，峰值 {peak} 点）")

    meta = {
        "dataset": "weifang",
        "name": "潍坊真实路况 · 警力调度",
        "source": "山东公共数据开放网 · 潍坊市交通局 · 历史交通路况信息",
        "catalog": "https://data.sd.gov.cn/portal/catalog/1019d73a27254a04933223e0f9039d9c",
        "period": [str(df["时间"].min()), str(df["时间"].max())],
        "days": int(df["时间"].dt.date.nunique()),
        "records": int(len(sub)),
        "roads": len(selected),
        "line1": {"name": "城区道路", "count": len(line1)},
        "line2": {"name": "高速外围", "count": len(line2)},
        "thresholds": {"cong": CONG_THR, "severe": SEVERE_THR},
        "metrics": {
            "flow": "拥堵指数×100（页面除以 100 显示）",
            "speed": "平均速度 km/h",
            "occ": "严重拥堵概率 %（指数≥1.8）",
            "prob": "拥堵概率 %（指数≥1.5）",
        },
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "note": "86 条重点道路覆盖全部记录的 98.6%；车道数为估计，设备诊断关闭。",
        "coverage": round(float(len(sub) / len(df) * 100), 1),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "潍坊道路.json").write_text(
        json.dumps(roads, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "潍坊道路画像.json").write_text(
        json.dumps({"meta": meta, "stations": stations}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"\n已写入 {OUT/'潍坊道路.json'}")
    print(f"已写入 {OUT/'潍坊道路画像.json'}")
    print(f"道路 {len(selected)} 条（城区 {len(line1)} / 高速外围 {len(line2)}），"
          f"记录 {len(sub):,}（覆盖 {meta['coverage']}%）")


if __name__ == "__main__":
    main()
