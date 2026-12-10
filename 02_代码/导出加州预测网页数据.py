# -*- coding: utf-8 -*-
"""导出加州版"全路网通用"拥堵概率查询页的数据。

模型输入：时段、天气、日期类型、车道数、是否发生事故（默认无事故）。
所有路段、所有车道共用一套参数，不按断面查表。

输出：
  13_数据分析比赛/03_拥堵概率查询_加州版/prediction_data_ca.js
  02_代码/models/加州_网页验证.json
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "01_原始数据" / "高速公路交通流传感器数据集.csv"
OUT_DIR = ROOT / "13_数据分析比赛" / "03_拥堵概率查询_加州版"
OUT_MODEL = ROOT / "02_代码" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MODEL.mkdir(parents=True, exist_ok=True)

WEATHERS = ["Clear", "Rain", "Snow", "Fog"]
DAYTYPES = ["workday", "weekend", "holiday"]
LANES = [2, 3, 4, 5]
INCIDENTS = [0, 1]
HOLIDAYS = {"2025-01-01", "2025-01-20", "2025-02-17"}


def load():
    df = pd.read_csv(SRC, parse_dates=["timestamp"])
    df["day_type"] = [
        "holiday" if ts.strftime("%Y-%m-%d") in HOLIDAYS else ("weekend" if d >= 5 else "workday")
        for ts, d in zip(df["timestamp"], df["timestamp"].dt.dayofweek)
    ]
    df["cong"] = (df["avg_speed_kmh"] < 70).astype(int)
    df["fpl"] = df["flow_veh_5min"] / df["lane_count"]
    return df


def design(df, with_incident=True):
    X = pd.DataFrame({
        "hour": df["hour_of_day"].astype(float),
        "lanes": df["lane_count"].astype(float),
        "rain": (df["weather"] == "Rain").astype(float),
        "snow": (df["weather"] == "Snow").astype(float),
        "fog": (df["weather"] == "Fog").astype(float),
        "weekend": (df["day_type"] == "weekend").astype(float),
        "holiday": (df["day_type"] == "holiday").astype(float),
    })
    if with_incident:
        X["incident"] = df["incident_flag"].astype(float)
    return X


def cv_auc(X, y, factory):
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    aucs, briers = [], []
    for tr, te in skf.split(X, y):
        m = factory()
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y.iloc[te], p))
        briers.append(brier_score_loss(y.iloc[te], p))
    return float(np.mean(aucs)), float(np.mean(briers))


def build_cells(df):
    """2304 个组合的画像。精确单元格样本不足时逐级退回。"""
    exact = (df.groupby(["hour_of_day", "weather", "day_type", "lane_count", "incident_flag"])
               .agg(n=("cong", "size"), speed=("avg_speed_kmh", "mean"),
                    fpl=("fpl", "mean"), occ=("occupancy_pct", "mean")).reset_index())
    hl = (df.groupby(["hour_of_day", "lane_count", "incident_flag"])
            .agg(speed2=("avg_speed_kmh", "mean"), fpl2=("fpl", "mean"),
                 occ2=("occupancy_pct", "mean")).reset_index())
    hl0 = (df.groupby(["hour_of_day", "lane_count"])
             .agg(speed3=("avg_speed_kmh", "mean"), fpl3=("fpl", "mean"),
                  occ3=("occupancy_pct", "mean")).reset_index())
    h0 = (df.groupby("hour_of_day")
            .agg(speed4=("avg_speed_kmh", "mean"), fpl4=("fpl", "mean"),
                 occ4=("occupancy_pct", "mean")).reset_index())
    exact = (exact.merge(hl, on=["hour_of_day", "lane_count", "incident_flag"])
                  .merge(hl0, on=["hour_of_day", "lane_count"])
                  .merge(h0, on="hour_of_day"))
    cells = {}
    for h in range(24):
        for wx in WEATHERS:
            for day in DAYTYPES:
                for ln in LANES:
                    for inc in INCIDENTS:
                        r = exact[(exact.hour_of_day == h) & (exact.weather == wx) &
                                  (exact.day_type == day) & (exact.lane_count == ln) &
                                  (exact.incident_flag == inc)]
                        if not r.empty and r.iloc[0]["n"] >= 8:
                            rr, n = r.iloc[0], int(r.iloc[0]["n"])
                            sp, fp, oc = rr["speed"], rr["fpl"], rr["occ"]
                        else:
                            rr = exact[(exact.hour_of_day == h) & (exact.lane_count == ln) &
                                       (exact.incident_flag == inc)].iloc[0]
                            n = int(r.iloc[0]["n"]) if not r.empty else 0
                            sp, fp, oc = rr["speed2"], rr["fpl2"], rr["occ2"]
                            if np.isnan(sp):
                                rr = exact[(exact.hour_of_day == h) & (exact.lane_count == ln)].iloc[0]
                                sp, fp, oc = rr["speed3"], rr["fpl3"], rr["occ3"]
                            if np.isnan(sp):
                                rr = exact[exact.hour_of_day == h].iloc[0]
                                sp, fp, oc = rr["speed4"], rr["fpl4"], rr["occ4"]
                        cells[f"{h}|{wx}|{day}|{ln}|{inc}"] = [
                            round(float(fp) * 12, 0), round(float(sp), 1),
                            round(float(oc), 1), 0.0, n,
                        ]
    return cells


def main():
    df = load()
    X = design(df, with_incident=False)   # 事故无信号，不放进模型，避免树模型学噪声
    y = df["cong"]

    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)
    model.fit(X, y)

    # 事故开关用训练集的经验比例做条件修正：P(堵|有事故)/P(堵|无事故)
    p1 = float(df.loc[df.incident_flag == 1, "cong"].mean())
    p0 = float(df.loc[df.incident_flag == 0, "cong"].mean())
    inc_ratio = p1 / p0 if p0 else 1.0

    grid = []
    for h in range(24):
        for wx in WEATHERS:
            for day in DAYTYPES:
                for ln in LANES:
                    for inc in INCIDENTS:
                        grid.append({"hour": h, "lanes": ln, "rain": int(wx == "Rain"),
                                     "snow": int(wx == "Snow"), "fog": int(wx == "Fog"),
                                     "weekend": int(day == "weekend"),
                                     "holiday": int(day == "holiday"), "incident": inc})
    G = pd.DataFrame(grid)
    base_prob = model.predict_proba(G.drop(columns=["incident"]))[:, 1]
    prob = np.where(G["incident"].values == 1, base_prob * inc_ratio, base_prob)

    cells = build_cells(df)
    idx = 0
    for h in range(24):
        for wx in WEATHERS:
            for day in DAYTYPES:
                for ln in LANES:
                    for inc in INCIDENTS:
                        cells[f"{h}|{wx}|{day}|{ln}|{inc}"][3] = round(
                            float(np.clip(prob[idx], 0.005, 0.97)) * 100, 1)
                        idx += 1

    auc_c, brier_c = cv_auc(X, y, lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, random_state=0))
    Xd = df[["flow_veh_5min", "avg_speed_kmh", "occupancy_pct", "lane_count"]]
    auc_d, _ = cv_auc(Xd, y, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))
    Xi = design(df, with_incident=False).assign(flow=df["flow_veh_5min"].values,
                           speed=df["avg_speed_kmh"].values,
                           occ=df["occupancy_pct"].values)
    auc_i, _ = cv_auc(Xi, df["incident_flag"], lambda: RandomForestClassifier(
        n_estimators=120, min_samples_leaf=10, random_state=0))

    meta = {
        "rows": int(len(df)),
        "stations": int(df["station_id"].nunique()),
        "freeways": int(df["freeway"].nunique()),
        "threshold": 70,
        "weathers": WEATHERS,
        "dayTypes": DAYTYPES,
        "lanes": LANES,
        "incidents": INCIDENTS,
        "incidentRate": round(float(df["incident_flag"].mean()) * 100, 2),
        "incidentRatio": round(inc_ratio, 4),
        "incidentEffect": round((inc_ratio - 1) * 100, 2),
        "valid": {
            "conditional": {"auc": round(auc_c, 4), "brier": round(brier_c, 4)},
            "detection": {"auc": round(auc_d, 4)},
            "incident": {"auc": round(auc_i, 4)},
        },
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "note": "全路网通用模型：所有路段、所有车道共用一套参数；默认无事故，事故开关按训练集经验比例修正。",
    }
    js = "window.TRAFFIC=" + json.dumps(
        {"meta": meta, "cells": cells}, ensure_ascii=False, separators=(",", ":")) + ";"
    (OUT_DIR / "prediction_data_ca.js").write_text(js, encoding="utf-8")
    (OUT_MODEL / "加州_网页验证.json").write_text(
        json.dumps(meta["valid"], ensure_ascii=False, indent=1), encoding="utf-8")
    print("组合", len(cells), "数据", round(len(js) / 1024), "KB")
    print(json.dumps(meta["valid"], ensure_ascii=False))


if __name__ == "__main__":
    main()
