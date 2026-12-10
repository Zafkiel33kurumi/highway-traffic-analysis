# ===================== 导出网页数据 · 断面增强模型 =====================
# 把 09 的断面画像（断面增强模型 B 层导出结果）+ 路段信息 + 指标，
# 打包成 05 / 07 / 10 三个网页用的 prediction_data.js。
#
# 用法：python3 02_代码/导出网页数据.py

from pathlib import Path
import json

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PROFILE = BASE / "09_警力调度演示" / "数据" / "断面画像.json"
ROADS = BASE / "09_警力调度演示" / "数据" / "路段.json"
METRICS = BASE / "02_代码" / "models" / "断面增强模型_指标.json"
ALGO = BASE / "02_代码" / "models" / "算法对比_结果.json"
RAW = BASE / "01_原始数据" / "波特兰高速_真实数据_多冬季.csv"

OUTS = [
    BASE / "05_可视化系统" / "prediction_data.js",
    BASE / "10_项目整合包" / "01_预测展示与模型" / "01_网页系统" / "prediction_data.js",
    BASE / "12_望岳奖学金" / "02_展示系统" / "网页预测" / "prediction_data.js",
]
PAGE_05 = BASE / "05_可视化系统" / "交通拥堵预测系统.html"
PAGE_07 = BASE / "07_成果展示" / "01_网页系统" / "交通拥堵预测系统.html"
PAGE_10 = BASE / "10_项目整合包" / "01_预测展示与模型" / "01_网页系统" / "交通拥堵预测系统.html"


def weather_level(snow, precip, weather):
    if snow >= 0.5:
        return "HeavySnow"
    if snow > 0:
        return "LightSnow"
    if precip >= 1.5:
        return "HeavyRain"
    if precip > 0.01:
        return "LightRain"
    return "Cloudy" if weather == "Cloudy" else "Clear"


def cell_counts():
    """每个断面 × 日期类型 × 天气 × 时段的实测样本数，用于页面标注外推。"""
    df = pd.read_csv(RAW, usecols=["station_id", "hour_of_day", "is_weekend", "is_holiday",
                                   "weather", "precip_mm", "snow_cm"])
    df["wx"] = [weather_level(s, p, w) for s, p, w
                in zip(df.snow_cm.fillna(0), df.precip_mm.fillna(0), df.weather.fillna(""))]
    df["day_type"] = np.where(df.is_holiday == 1, "holiday",
                              np.where(df.is_weekend == 1, "weekend", "workday"))
    g = df.groupby(["station_id", "day_type", "wx", "hour_of_day"]).size()
    out = {}
    for (sid, dt, wx, h), n in g.items():
        out.setdefault(int(sid), {}).setdefault(dt, {}).setdefault(wx, [0] * 24)[int(h)] = int(n)
    return out


def build():
    prof = json.loads(PROFILE.read_text(encoding="utf-8"))
    roads = {r["sid"]: r for r in json.loads(ROADS.read_text(encoding="utf-8"))}
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    algo = json.loads(ALGO.read_text(encoding="utf-8"))
    counts = cell_counts()

    stations = {}
    for sid, st in prof["stations"].items():
        r = roads[sid]
        item = dict(st)
        item.update({"line": r["line"], "dir": r["dir"], "lanes": r["lanes"], "n": r["n"],
                     "cnt": counts.get(int(st["station_id"]), {})})
        stations[sid] = item

    meta = dict(prof["meta"])
    meta.update({
        "threshold": metrics["split"]["threshold"],
        "split": metrics["split"],
        "models": metrics["metrics"],
        "algo": {"classification": algo["classification"], "regression": algo["regression"],
                 "split": algo["split"]},
        "stationCount": len(stations),
    })

    order = sorted(roads, key=lambda s: roads[s]["idx"])
    return {"meta": meta, "order": order, "stations": stations}


def main():
    payload = build()
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    text = f"window.TRAFFIC = {data};\n"
    for out in OUTS:
        if out.parent.exists():
            out.write_text(text, encoding="utf-8")
            print(f"已写入 {out.relative_to(BASE)}（{out.stat().st_size // 1024} KB）")

    if PAGE_05.exists():
        html = PAGE_05.read_text(encoding="utf-8")
        inline = html.replace('<script src="prediction_data.js"></script>',
                              f"<script>window.TRAFFIC = {data};</script>")
        if inline == html:
            raise SystemExit("05 页面里没有找到 prediction_data.js 引用，07 单文件版未生成")
        if PAGE_07.parent.exists():
            PAGE_07.write_text(inline, encoding="utf-8")
            print(f"已写入 {PAGE_07.relative_to(BASE)}（单文件，{PAGE_07.stat().st_size // 1024} KB）")
        if PAGE_10.parent.exists():
            PAGE_10.write_text(html, encoding="utf-8")
            print(f"已写入 {PAGE_10.relative_to(BASE)}")
    else:
        print("05 页面不存在，跳过 07/10 单文件生成")

    print(f"断面 {payload['meta']['stationCount']} 个，"
          f"日期类型 {len(payload['meta']['dayTypes'])} 种，"
          f"天气 {len(payload['meta']['weathers'])} 种")


if __name__ == "__main__":
    main()
