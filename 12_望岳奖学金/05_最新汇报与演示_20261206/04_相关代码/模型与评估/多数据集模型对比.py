# ===================== 多数据集 · 多模型稳健性对比 =====================
# 目的：不只看某一次切分，用 4 个 benchmark 判断"到底哪个模型最稳"：
#   1) 波特兰 域内：2018-11~2019-10 训练，2019-11~2020-01 测试
#   2) 波特兰 跨期：2018-11~2019-01-14 训练，2019-01-15~02-28 测试
#   3) 加州 5 分钟传感器数据：按时间前 70% 训练、后 30% 测试
#   4) 潍坊路况快照：按时间前 70% 训练、后 30% 测试
#
# 统一任务：二分类"是否拥堵"。
#   波特兰/加州：车速 < 70 km/h；潍坊：车速 < 30 km/h。
# 统一模型：逻辑回归、单棵决策树、随机森林、极端随机树、直方图梯度提升、MLP。
# 评价：AUC / PR-AUC / Brier / F1@0.5 / 最佳F1，并汇总平均排名。

from pathlib import Path
import glob
import importlib.util
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent
OUT = HERE / "models" / "多数据集模型对比.json"
SEED = 42


def load_em():
    spec = importlib.util.spec_from_file_location("duanmian", HERE / "断面增强模型.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    return em


def tree_pipeline(clf):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", clf)])


def linear_pipeline(clf, feats, cats):
    nums = [f for f in feats if f not in cats]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), nums),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]), cats),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def score_clf(y, prob, seconds, n_features):
    pred = (prob >= 0.5).astype(int)
    precision, recall, _ = precision_recall_curve(y, prob)
    f1_curve = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return {
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "prAuc": round(float(average_precision_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "f1": round(float(f1_score(y, pred)), 3),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y, pred)), 3),
        "bestF1": round(float(np.nanmax(f1_curve)), 3),
        "seconds": round(seconds, 1),
        "featuresUsed": int(n_features),
    }


def run_benchmark(name, train, test, feats, cats, target, results):
    Xtr, Xte = train[feats].replace([np.inf, -np.inf], np.nan), test[feats].replace([np.inf, -np.inf], np.nan)
    ytr, yte = train[target].astype(int).values, test[target].astype(int).values
    print(f"\n===== {name} =====", flush=True)
    print(f"训练 {len(train):,}｜测试 {len(test):,}｜特征 {len(feats)}｜"
          f"训练拥堵率 {ytr.mean():.1%}｜测试拥堵率 {yte.mean():.1%}", flush=True)

    cat_mask = [f in cats for f in feats]
    models = {
        "常数基准": tree_pipeline(DummyClassifier(strategy="prior")),
        "逻辑回归": linear_pipeline(
            LogisticRegression(max_iter=1000, C=0.1, solver="lbfgs", random_state=SEED),
            feats, cats),
        "单棵决策树": tree_pipeline(
            DecisionTreeClassifier(max_depth=14, min_samples_leaf=40, random_state=SEED)),
        "随机森林": tree_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED)),
        "极端随机树": tree_pipeline(
            ExtraTreesClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                 n_jobs=-1, random_state=SEED)),
        "直方图梯度提升": tree_pipeline(
            HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
                n_iter_no_change=25, random_state=SEED, categorical_features=cat_mask)),
        "神经网络 MLP": linear_pipeline(
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=1024,
                          learning_rate_init=5e-4, max_iter=80, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=8,
                          random_state=SEED), feats, cats),
    }

    bench = {"meta": {"train": int(len(train)), "test": int(len(test)),
                      "features": int(len(feats)),
                      "trainCongestion": round(float(ytr.mean()), 4),
                      "testCongestion": round(float(yte.mean()), 4)},
             "models": {}}
    results["benchmarks"][name] = bench
    for model_name, model in models.items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        sec = time.time() - t0
        n_feat = len(feats)
        if "pre" in getattr(model, "named_steps", {}):
            n_feat = len(model.named_steps["pre"].get_feature_names_out())
        m = score_clf(yte, prob, sec, n_feat)
        bench["models"][model_name] = m
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  {model_name:12s} AUC={m['auc']:.4f} PR-AUC={m['prAuc']:.4f} "
              f"Brier={m['brier']:.4f} F1={m['f1']:.3f} bestF1={m['bestF1']:.3f} "
              f"{m['seconds']:.0f}s", flush=True)


def portland_benchmarks(results):
    em = load_em()
    base = em.load()
    base_t = em.add_temporal(base)
    feats = em.BASE_FEATS + em.PROFILE_FEATS + em.TEMPORAL_FEATS
    cats = [c for c in em.CAT_TEMPORAL if c in feats]

    # 1) 域内：训练 2018-11~2019-10，测试 2019-11~2020-01
    tr_raw = base[base.timestamp < pd.Timestamp("2019-11-01")].copy()
    df = em.add_station_profile(base_t.copy(), tr_raw)
    train = df[(df.timestamp < pd.Timestamp("2019-11-01")) & df.cong_next1.notna()].copy()
    test = df[(df.timestamp >= pd.Timestamp("2019-11-01"))
              & (df.timestamp < pd.Timestamp("2020-02-01")) & df.cong_next1.notna()].copy()
    run_benchmark("波特兰·域内", train, test, feats, cats, "cong_next1", results)
    del df, train, test

    # 2) 跨期：训练 2018-11~2019-01-14，测试 2019-01-15~02-28
    winter = pd.read_csv(BASE_DIR / "01_原始数据" / "波特兰高速_真实数据_2019冬.csv",
                         parse_dates=["timestamp"], usecols=["station_id", "timestamp"])
    tr_raw = base[base.timestamp < pd.Timestamp("2019-01-15")].copy()
    df = em.add_station_profile(base_t.copy(), tr_raw)
    keys = pd.MultiIndex.from_frame(winter[["station_id", "timestamp"]])
    df_keys = pd.MultiIndex.from_arrays([df.station_id, df.timestamp])
    train = df[(df.timestamp < pd.Timestamp("2019-01-15")) & df.cong_next1.notna()].copy()
    test = df[df_keys.isin(keys) & df.cong_next1.notna()].copy()
    run_benchmark("波特兰·跨期2019冬", train, test, feats, cats, "cong_next1", results)


def california_benchmark(results):
    df = pd.read_csv(BASE_DIR / "01_原始数据" / "高速公路交通流传感器数据集.csv",
                     parse_dates=["timestamp"])
    df["cong"] = (df.avg_speed_kmh < 70).astype(int)
    df["dow"] = df.timestamp.dt.dayofweek
    df["month"] = df.timestamp.dt.month
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df.hour_of_day / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour_of_day / 24)
    df["wx_code"] = df.weather.astype("category").cat.codes
    df["freeway_code"] = df.freeway.astype("category").cat.codes
    df["station_code"] = df.station_id.astype("category").cat.codes
    df = df.sort_values("timestamp").reset_index(drop=True)

    # station_id 有 500 个取值，超过 HGB 原生类别上限（255），这里只用 freeway；
    # 这个数据本身是稀疏快照，station 身份对拥堵判断的增量有限。
    feats = ["hour_of_day", "hour_sin", "hour_cos", "dow", "month", "is_weekend",
             "lane_count", "incident_flag", "flow_veh_5min", "occupancy_pct",
             "wx_code", "freeway_code"]
    cats = ["wx_code", "freeway_code"]
    cut = df.timestamp.sort_values().iloc[int(len(df) * 0.7)]
    train = df[df.timestamp < cut].copy()
    test = df[df.timestamp >= cut].copy()
    run_benchmark("加州·5分钟传感器", train, test, feats, cats, "cong", results)


def weifang_benchmark(results):
    frames = []
    for f in sorted(glob.glob(str(BASE_DIR / "12_潍坊路况" / "01_原始数据" / "历史交通路况信息*.csv"))):
        d = pd.read_csv(f, encoding="gbk")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["时间"] = pd.to_datetime(df["时间"], errors="coerce")
    df["拥堵指数"] = pd.to_numeric(df["拥堵指数"], errors="coerce")
    df["平均速度"] = pd.to_numeric(df["平均速度"], errors="coerce")
    df = df.dropna(subset=["时间", "道路名称", "平均速度"])
    df = df[(df["平均速度"] > 0) & (df["平均速度"] <= 150)]
    df = df[(df["拥堵指数"] > 0) & (df["拥堵指数"] <= 10)]
    df = df.drop_duplicates(["道路名称", "时间"]).sort_values(["道路名称", "时间"])

    # 同一条路的上一次观测（只用过去）
    df["speed_prev"] = df.groupby("道路名称")["平均速度"].shift(1)
    df["index_prev"] = df.groupby("道路名称")["拥堵指数"].shift(1)
    df["gap_hours"] = (df["时间"] - df.groupby("道路名称")["时间"].shift(1)).dt.total_seconds() / 3600
    df["gap_hours"] = df["gap_hours"].clip(0, 72)

    df["cong"] = (df["平均速度"] < 30).astype(int)
    df["hour"] = df["时间"].dt.hour
    df["minute"] = df["时间"].dt.minute
    df["dow"] = df["时间"].dt.dayofweek
    df["month"] = df["时间"].dt.month
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["road_code"] = df["道路名称"].astype("category").cat.codes

    feats = ["road_code", "hour", "minute", "dow", "month", "is_weekend",
             "hour_sin", "hour_cos", "speed_prev", "index_prev", "gap_hours"]
    cats = ["road_code"]
    times = np.sort(df["时间"].unique())
    cut = times[int(len(times) * 0.7)]
    train = df[df["时间"] < cut].copy()
    test = df[df["时间"] >= cut].copy()
    run_benchmark("潍坊·路况快照", train, test, feats, cats, "cong", results)


def uci_metro_benchmark(results):
    """UCI I-94 州际公路逐小时数据（2012-10 ~ 2018-09）。
    没有车速，用"高流量"作为拥堵代理：流量 >= 80 分位记为 1。
    """
    path = BASE_DIR / "01_原始数据" / "外部数据集" / "Metro_Interstate_Traffic_Volume.csv"
    df = pd.read_csv(path, parse_dates=["date_time"])
    df = df.sort_values("date_time").reset_index(drop=True)
    df["cong"] = (df.traffic_volume >= df.traffic_volume.quantile(0.8)).astype(int)
    df["hour"] = df.date_time.dt.hour
    df["dow"] = df.date_time.dt.dayofweek
    df["month"] = df.date_time.dt.month
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["holiday_flag"] = (df.holiday.fillna("None") != "None").astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["wx_code"] = df.weather_main.fillna("Unknown").astype("category").cat.codes

    feats = ["hour", "hour_sin", "hour_cos", "dow", "month", "is_weekend",
             "holiday_flag", "temp", "rain_1h", "snow_1h", "clouds_all", "wx_code"]
    cats = ["wx_code"]
    cut = df.date_time.sort_values().iloc[int(len(df) * 0.7)]
    train = df[df.date_time < cut].copy()
    test = df[df.date_time >= cut].copy()
    run_benchmark("UCI I-94·高流量代理", train, test, feats, cats, "cong", results)


def summarize(results):
    names = [n for n, b in results["benchmarks"].items() if b.get("models")]
    model_names = list(results["benchmarks"][names[0]]["models"].keys())
    ranks = {m: [] for m in model_names}
    wins = {m: 0 for m in model_names}
    aucs = {m: [] for m in model_names}
    for n in names:
        models = results["benchmarks"][n]["models"]
        order = sorted(model_names, key=lambda m: -models[m]["auc"])
        for i, m in enumerate(order, 1):
            ranks[m].append(i)
            aucs[m].append(models[m]["auc"])
        wins[order[0]] += 1
    summary = {}
    for m in model_names:
        summary[m] = {
            "avgRank": round(float(np.mean(ranks[m])), 2),
            "wins": wins[m],
            "meanAuc": round(float(np.mean(aucs[m])), 4),
        }
    results["summary"] = summary
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== 汇总（按平均排名）=====", flush=True)
    for m, s in sorted(summary.items(), key=lambda kv: kv[1]["avgRank"]):
        print(f"  {m:12s} 平均排名 {s['avgRank']:.2f}｜AUC 第一 {s['wins']} 次｜"
              f"平均 AUC {s['meanAuc']:.4f}", flush=True)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = {"benchmarks": {}}
    for fn in (portland_benchmarks, california_benchmark, weifang_benchmark, uci_metro_benchmark):
        try:
            fn(results)
        except Exception as e:
            print(f"\n[跳过] {fn.__name__} 失败：{type(e).__name__}: {e}", flush=True)
            results["benchmarks"][fn.__name__] = {"error": f"{type(e).__name__}: {e}"}
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summarize(results)
    print(f"\n结果已写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
