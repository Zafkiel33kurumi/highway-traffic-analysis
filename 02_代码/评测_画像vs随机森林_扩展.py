# -*- coding: utf-8 -*-
"""画像查表 vs 随机森林：多切分、分层、置信区间与成本对照。

用法：python3 02_代码/评测_画像vs随机森林_扩展.py
输出：02_代码/评测_预测层/画像vsRF_扩展.json
"""
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "12_潍坊路况" / "01_原始数据"
OUT = Path(__file__).resolve().parent / "评测_预测层"
H = 60
RS = 42

SPLITS = [
    ("S1 10-06 起", pd.Timestamp("2026-10-06")),
    ("S2 10-16 起", pd.Timestamp("2026-10-16")),
    ("S3 10-26 起", pd.Timestamp("2026-10-26")),
]
TEST_DAYS = 14


def load():
    files = sorted(glob.glob(str(RAW / "历史交通路况信息*.csv")))
    df = pd.concat([pd.read_csv(f, encoding="gbk") for f in files], ignore_index=True)
    df["时间"] = pd.to_datetime(df["时间"].astype(str))
    df = df.drop_duplicates(["道路名称", "时间"]).sort_values(["道路名称", "时间"])
    df["cong"] = (df["拥堵指数"] >= 1.5).astype(int)
    df["weekend"] = (df["时间"].dt.dayofweek >= 5).astype(int)
    df["hour"] = df["时间"].dt.hour
    df["month"] = df["时间"].dt.month
    df["dow"] = df["时间"].dt.dayofweek
    df["road_code"] = df["道路名称"].astype("category").cat.codes
    df["prev_time"] = df.groupby("道路名称")["时间"].shift(1)
    df["prev_idx"] = df.groupby("道路名称")["拥堵指数"].shift(1)
    df["prev_speed"] = df.groupby("道路名称")["平均速度"].shift(1)
    df["gap_min"] = (df["时间"] - df["prev_time"]).dt.total_seconds() / 60
    return df


def pair(df):
    left = df[["道路名称", "时间", "cong", "weekend", "hour", "month", "dow", "road_code",
               "拥堵指数", "平均速度", "prev_idx", "prev_speed", "gap_min"]].copy()
    left["t_target"] = left["时间"] + pd.Timedelta(minutes=H)
    right = df[["道路名称", "时间", "cong"]].rename(columns={"时间": "t_actual", "cong": "y"})
    out = pd.merge_asof(left.sort_values("t_target"), right.sort_values("t_actual"),
                        left_on="t_target", right_on="t_actual", by="道路名称",
                        tolerance=pd.Timedelta("15min"), direction="nearest")
    return out.dropna(subset=["y"])


def profile(df):
    g = df.cong.mean()
    r = df.groupby("道路名称").cong.agg(["sum", "size"])
    rp = (r["sum"] + 50 * g) / (r["size"] + 50)
    c = df.groupby(["道路名称", "weekend", "hour"]).cong.agg(["sum", "size"]).reset_index()
    c["prior"] = c["道路名称"].map(rp)
    c["p"] = (c["sum"] + 20 * c["prior"]) / (c["size"] + 20)
    return c[["道路名称", "weekend", "hour", "p"]], rp


def evals(y, p):
    y = np.asarray(y); p = np.asarray(p)
    idx = np.clip((p * 10).astype(int), 0, 9)
    ece = sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
              for b in range(10) if (idx == b).sum()) * 100
    return {"auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4),
            "ece_pp": round(float(ece), 2),
            "n": int(len(y))}


def bootstrap_delta(y, p_a, p_b, n=500, seed=7):
    """p_b - p_a 的 AUC 差，按行重采样。"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); pa = np.asarray(p_a); pb = np.asarray(p_b)
    ds = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        ds.append(roc_auc_score(yy, pb[idx]) - roc_auc_score(yy, pa[idx]))
    ds = np.array(ds)
    return {"mean": round(float(ds.mean()), 4),
            "p2.5": round(float(np.percentile(ds, 2.5)), 4),
            "p97.5": round(float(np.percentile(ds, 97.5)), 4),
            "share_gt0": round(float((ds > 0).mean()), 3)}


def stratified(te, col_a, col_b, bins):
    out = []
    for lo, hi in bins:
        sub = te[(te["cell_n"] >= lo) & (te["cell_n"] <= hi)]
        if len(sub) < 30 or sub["y"].nunique() < 2:
            continue
        out.append({
            "cell_n": f"{lo}-{hi if hi < 10**9 else '+'}",
            "rows": int(len(sub)),
            "pos_rate": round(float(sub["y"].mean()), 4),
            "auc_lookup": round(float(roc_auc_score(sub["y"], sub[col_a])), 4),
            "auc_rf": round(float(roc_auc_score(sub["y"], sub[col_b])), 4),
        })
    return out


def main():
    df = load()
    print("数据范围", df["时间"].min(), "~", df["时间"].max(), "行数", len(df))
    FEAT_SAME = ["road_code", "weekend", "hour"]
    result = {"range": [str(df["时间"].min()), str(df["时间"].max())], "splits": {}}

    for name, cut in SPLITS:
        end = min(cut + pd.Timedelta(days=TEST_DAYS), df["时间"].max())
        train = df[df["时间"] < cut]
        test = df[(df["时间"] >= cut) & (df["时间"] < end)]
        prof, road_p = profile(train)
        tr = pair(train); te = pair(test)
        te["hour_t"] = te["t_target"].dt.hour
        te = te.merge(prof.rename(columns={"hour": "hour_p"}),
                      left_on=["道路名称", "weekend", "hour_t"],
                      right_on=["道路名称", "weekend", "hour_p"], how="left")
        te["p_lookup"] = te["p"].fillna(te["道路名称"].map(road_p))

        # 画像单元格样本量
        sizes = train.groupby(["道路名称", "weekend", "hour"]).size().rename("cell_n").reset_index()
        te = te.merge(sizes, left_on=["道路名称", "weekend", "hour_t"],
                      right_on=["道路名称", "weekend", "hour"], how="left", suffixes=("", "_sz"))
        te["cell_n"] = te["cell_n"].fillna(0)

        t0 = time.perf_counter()
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
        m.fit(tr[FEAT_SAME], tr["y"])
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        te["p_rf"] = m.predict_proba(te[FEAT_SAME])[:, 1]
        pred_s = time.perf_counter() - t1

        res = {
            "train_rows": int(len(tr)), "test_rows": int(len(te)),
            "lookup": evals(te["y"], te["p_lookup"]),
            "rf_same": evals(te["y"], te["p_rf"]),
            "delta_auc": round(float(roc_auc_score(te["y"], te["p_rf"]) -
                                     roc_auc_score(te["y"], te["p_lookup"])), 4),
            "hybrid_n20": evals(te["y"], np.where(te["cell_n"] >= 20, te["p_lookup"], te["p_rf"])),
            "bootstrap_delta": bootstrap_delta(te["y"], te["p_lookup"], te["p_rf"]),
            "stratified": stratified(te, "p_lookup", "p_rf",
                                     [(0, 0), (1, 4), (5, 19), (20, 10**9)]),
            "cost": {
                "lookup_cells": int(len(prof)),
                "rf_fit_s": round(fit_s, 2),
                "rf_predict_ms": round(pred_s * 1000, 1),
                "rf_model_mb": round(len(pickle.dumps(m)) / 1e6, 2),
            },
        }
        result["splits"][name] = res
        print(f"\n== {name}  训练 {len(tr)} / 测试 {len(te)} ==")
        print(" 画像 ", res["lookup"])
        print(" RF   ", res["rf_same"])
        print(" 混合 ", res["hybrid_n20"])
        print(" ΔAUC ", res["delta_auc"], "bootstrap", res["bootstrap_delta"])
        print(" 成本 ", res["cost"])
        for s in res["stratified"]:
            print("  分层", s)

    OUT.mkdir(exist_ok=True)
    (OUT / "画像vsRF_扩展.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nsaved", OUT / "画像vsRF_扩展.json")


if __name__ == "__main__":
    main()
