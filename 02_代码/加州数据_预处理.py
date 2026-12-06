# -*- coding: utf-8 -*-
"""官方加州高速数据预处理：清洗、派生、虚拟分段、生成工作台数据。

输入：01_原始数据/高速公路交通流传感器数据集.csv（28,000 条）
输出：
  09_警力调度演示/数据/加州道路.json      5 条高速 × 24 个虚拟断面
  09_警力调度演示/数据/加州画像.json      断面 × 日期类型 × 天气 × 24 时段
  02_代码/models/加州_统计.json           报告用统计与数据质量结论

重要数据事实（已核验）：
  1. timestamp 是 5 分钟连续序列，覆盖 2025-01-01 ~ 2025-04-08；
     但 hour_of_day 与 timestamp 的小时只有 4.3% 一致，两者冲突。
  2. hour_of_day 有清晰双峰（7-9、17-19 点拥堵率约 55%-60%），
     timestamp 小时维度几乎无规律（各小时都在 14%-17%）。
     因此时段画像使用 hour_of_day，并在报告中如实说明该冲突。
  3. 500 个 station_id 在 5 条 freeway 下全部重复出现，没有稳定的
     station -> freeway -> 位置 拓扑，工作台只能用"虚拟断面"示意布局。
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "01_原始数据" / "高速公路交通流传感器数据集.csv"
OUT_DATA = ROOT / "09_警力调度演示" / "数据"
OUT_MODEL = ROOT / "02_代码" / "models"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_MODEL.mkdir(parents=True, exist_ok=True)

FREEWAYS = ["I-5", "I-80", "I-405", "US-101", "SR-99"]
SEG_PER_FREEWAY = 24
CONGEST_SPEED = 70.0          # 拥堵阈值：平均速度 < 70 km/h
SEVERE_SPEED = 50.0           # 严重拥堵阈值：平均速度 < 50 km/h
HOLIDAYS_2025 = {"2025-01-01", "2025-01-20", "2025-02-17"}   # 元旦 / 马丁·路德·金日 / 总统日


def day_type_of(ts: pd.Timestamp, is_weekend: bool) -> str:
    if ts.strftime("%Y-%m-%d") in HOLIDAYS_2025:
        return "holiday"
    return "weekend" if is_weekend else "workday"


def load() -> pd.DataFrame:
    df = pd.read_csv(SRC, parse_dates=["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["dow"] = df["timestamp"].dt.dayofweek
    df["hour_ts"] = df["timestamp"].dt.hour
    df["day_type"] = [
        day_type_of(ts, dow >= 5) for ts, dow in zip(df["timestamp"], df["dow"])
    ]
    df["cong"] = (df["avg_speed_kmh"] < CONGEST_SPEED).astype(int)
    df["severe"] = (df["avg_speed_kmh"] < SEVERE_SPEED).astype(int)
    df["flow_per_lane"] = df["flow_veh_5min"] / df["lane_count"]
    return df


def make_segments(df: pd.DataFrame) -> pd.DataFrame:
    """每条高速内按 station_id 排序切成 24 个虚拟断面（不具真实位置含义）。"""
    df = df.copy()
    df["seg_no"] = (
        df.groupby("freeway")["station_id"]
        .rank(method="first")
        .astype(int)
        .sub(1)
        .floordiv(-(-500 // SEG_PER_FREEWAY))     # 500 / 24 向上取整
        .clip(upper=SEG_PER_FREEWAY - 1)
    )
    return df


def agg(g: pd.DataFrame) -> pd.Series:
    return pd.Series({
        "n": len(g),
        "cong": g["cong"].mean(),
        "sev": g["severe"].mean(),
        "speed": g["avg_speed_kmh"].mean(),
        "flow": g["flow_per_lane"].mean(),
        "occ": g["occupancy_pct"].mean(),
        "lanes": g["lane_count"].mean(),
    })


def build_profiles(df: pd.DataFrame):
    cell = (df.groupby(["freeway", "day_type", "weather", "hour_of_day"])
              .apply(agg, include_groups=False).reset_index())
    base = (df.groupby(["freeway", "hour_of_day"])
              .apply(agg, include_groups=False).reset_index())
    glob = (df.groupby("hour_of_day").apply(agg, include_groups=False).reset_index())

    cell = cell.merge(base, on=["freeway", "hour_of_day"], suffixes=("", "_b"))
    cell = cell.merge(glob, on="hour_of_day", suffixes=("", "_g"))
    # 单元格样本太少时，退回到"高速 × 时段"，再退回"全样本 × 时段"
    cell["use"] = np.where(cell["n"] >= 12, "cell", np.where(cell["n_b"] >= 60, "base", "glob"))
    for col in ("cong", "sev", "speed", "flow", "occ"):
        cell[col] = np.where(cell["use"] == "cell", cell[col],
                    np.where(cell["use"] == "base", cell[col + "_b"], cell[col + "_g"]))
    return cell


def make_roads_and_profile(df: pd.DataFrame, cell: pd.DataFrame):
    roads, stations = [], {}
    freeway_stats = df.groupby("freeway").agg(
        cong=("cong", "mean"), speed=("avg_speed_kmh", "mean"),
        sev=("severe", "mean"),
    )
    for freeway in FREEWAYS:
        fw = df[df["freeway"] == freeway]
        fw_mean_speed = fw["avg_speed_kmh"].mean()
        fw_mean_flow = fw["flow_per_lane"].mean()
        fw_mean_occ = fw["occupancy_pct"].mean()
        fw_cong = fw["cong"].mean()
        fw_sev = fw["severe"].mean()
        cell_fw = cell[cell["freeway"] == freeway]
        for seg in range(SEG_PER_FREEWAY):
            part = fw[fw["seg_no"] == seg]
            if part.empty:
                continue
            idx = len(roads) + 1
            sid = f"{freeway.replace('-', '')}-{seg + 1:02d}"
            seg_speed = part["avg_speed_kmh"].mean()
            seg_flow = part["flow_per_lane"].mean()
            seg_occ = part["occupancy_pct"].mean()
            seg_cong = part["cong"].mean()
            seg_sev = part["severe"].mean()
            # 相对高速均值的偏移，用来在同一套画像上体现断面差异
            d_cong = float(np.clip(seg_cong - fw_cong, -0.05, 0.05))
            d_sev = float(np.clip(seg_sev - fw_sev, -0.02, 0.02))
            spd_ratio = float(np.clip(seg_speed / fw_mean_speed, 0.85, 1.15))
            flow_ratio = float(np.clip(seg_flow / fw_mean_flow, 0.85, 1.15))
            occ_ratio = float(np.clip(seg_occ / fw_mean_occ, 0.85, 1.15))

            grid = {}
            hourly = [0.0] * 24
            for day_type in ("workday", "weekend", "holiday"):
                grid[day_type] = {}
                for wx in ("Clear", "Rain", "Snow", "Fog"):
                    rows = []
                    sub = cell_fw[(cell_fw["day_type"] == day_type) & (cell_fw["weather"] == wx)]
                    for h in range(24):
                        r = sub[sub["hour_of_day"] == h]
                        if r.empty:
                            r = cell_fw[cell_fw["hour_of_day"] == h]
                        rr = r.iloc[0]
                        prob = float(np.clip(rr["cong"] + d_cong, 0.005, 0.97))
                        sev_p = float(np.clip(min(rr["sev"] + d_sev, prob - 0.001), 0.001, 0.9))
                        rows.append([
                            round(float(rr["flow"] * flow_ratio), 1),
                            round(float(rr["speed"] * spd_ratio), 1),
                            round(sev_p * 100, 1),
                            round(prob * 100, 1),
                        ])
                        if wx == "Clear" and day_type == "workday":
                            hourly[h] = round(prob, 4)
                    grid[day_type][wx] = rows

            roads.append({
                "idx": idx,
                "sid": sid,
                "line": freeway,
                "dir": "示意",
                "lanes": int(round(part["lane_count"].mean())),
                "baseSpeed": round(float(seg_speed), 1),
                "baseFlow": round(float(seg_flow), 1),
                "baseOcc": round(float(seg_occ), 1),
                "speedRatio": round(spd_ratio, 3),
                "flowRatio": round(flow_ratio, 3),
                "occRatio": round(occ_ratio, 3),
                "hourly": hourly,
                "n": int(len(part)),
            })
            stations[sid] = {
                "station_id": int(part["station_id"].iloc[0]),
                "baseSpeed": round(float(seg_speed), 1),
                "baseFlow": round(float(seg_flow), 1),
                "baseOcc": round(float(seg_occ), 1),
                "congRate": round(float(seg_cong) * 100, 1),
                "peakHour": int(np.argmax(hourly)),
                "hourly": hourly,
                "grid": grid,
            }
    return roads, stations, freeway_stats


def build_stats(df: pd.DataFrame) -> dict:
    hourly = df.groupby("hour_of_day").agg(
        n=("record_id", "size"), cong=("cong", "mean"),
        speed=("avg_speed_kmh", "mean"), incident=("incident_flag", "mean"),
    ).reset_index()
    ts_hour = df.groupby("hour_ts").agg(
        cong=("cong", "mean"), incident=("incident_flag", "mean"), n=("record_id", "size"),
    ).reset_index()
    return {
        "rows": int(len(df)),
        "stations": int(df["station_id"].nunique()),
        "freeways": FREEWAYS,
        "start": str(df["timestamp"].min()),
        "end": str(df["timestamp"].max()),
        "days": int(df["date"].nunique()),
        "congRate": round(float(df["cong"].mean()), 4),
        "severeRate": round(float(df["severe"].mean()), 4),
        "incidentRate": round(float(df["incident_flag"].mean()), 4),
        "hourTsMatchHourOfDay": round(float((df["hour_ts"] == df["hour_of_day"]).mean()), 4),
        "dailyMedian": int(df.groupby("date").size().median()),
        "recordsPerStationMedian": int(df.groupby("station_id").size().median()),
        "hourlyByHourOfDay": [
            {"h": int(r.hour_of_day), "n": int(r.n), "cong": round(float(r.cong), 4),
             "speed": round(float(r.speed), 1), "incident": round(float(r.incident), 4)}
            for r in hourly.itertuples()
        ],
        "hourlyByTimestampHour": [
            {"h": int(r.hour_ts), "n": int(r.n), "cong": round(float(r.cong), 4),
             "incident": round(float(r.incident), 4)}
            for r in ts_hour.itertuples()
        ],
        "byFreeway": {
            fw: {
                "n": int(len(g)),
                "cong": round(float(g["cong"].mean()), 4),
                "speed": round(float(g["avg_speed_kmh"].mean()), 1),
                "incident": round(float(g["incident_flag"].mean()), 4),
            }
            for fw, g in df.groupby("freeway")
        },
        "byWeather": {
            w: {"n": int(len(g)), "cong": round(float(g["cong"].mean()), 4),
                "speed": round(float(g["avg_speed_kmh"].mean()), 1),
                "incident": round(float(g["incident_flag"].mean()), 4)}
            for w, g in df.groupby("weather")
        },
        "byDayType": {
            d: {"n": int(len(g)), "cong": round(float(g["cong"].mean()), 4),
                "speed": round(float(g["avg_speed_kmh"].mean()), 1)}
            for d, g in df.groupby("day_type")
        },
        "byLane": {
            str(k): {"n": int(len(g)), "cong": round(float(g["cong"].mean()), 4),
                     "speed": round(float(g["avg_speed_kmh"].mean()), 1)}
            for k, g in df.groupby("lane_count")
        },
        "incidentByDescription": {
            k: int(v) for k, v in df["incident_description"].value_counts().items()
        },
        "corr": {
            k: {k2: round(float(v2), 3) for k2, v2 in v.items()}
            for k, v in df[["avg_speed_kmh", "occupancy_pct", "flow_veh_5min", "lane_count"]]
            .corr().to_dict("index").items()
        },
    }


def main():
    df = load()
    df = make_segments(df)
    cell = build_profiles(df)
    roads, stations, freeway_stats = make_roads_and_profile(df, cell)

    (OUT_DATA / "加州道路.json").write_text(
        json.dumps(roads, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    profile = {
        "meta": {
            "source": "比赛官方加州高速交通流传感器数据集（28,000 条）",
            "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "weathers": ["Clear", "Rain", "Snow", "Fog"],
            "dayTypes": ["workday", "weekend", "holiday"],
            "freeways": FREEWAYS,
            "segPerFreeway": SEG_PER_FREEWAY,
            "note": "断面为按 station_id 排序切分的虚拟断面，不含真实地理坐标；时段画像使用 hour_of_day 字段。",
        },
        "stations": stations,
    }
    (OUT_DATA / "加州画像.json").write_text(
        json.dumps(profile, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    stats = build_stats(df)
    stats["freewaySegments"] = {
        fw: round(float(freeway_stats.loc[fw, "cong"]), 4) for fw in FREEWAYS
    }
    (OUT_MODEL / "加州_统计.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"道路 {len(roads)} 个断面，画像 {len(stations)} 个")
    print(f"拥堵率 {stats['congRate']:.2%}，严重率 {stats['severeRate']:.2%}，"
          f"事件率 {stats['incidentRate']:.2%}")
    print(f"hour_of_day 与时间戳一致率 {stats['hourTsMatchHourOfDay']:.2%}")
    print("输出：加州道路.json / 加州画像.json / models/加州_统计.json")


if __name__ == "__main__":
    main()
