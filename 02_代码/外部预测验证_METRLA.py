# -*- coding: utf-8 -*-
"""用 METR-LA 外部数据验证“未来是否拥堵”的预测能力。

数据：洛杉矶县 207 个线圈，5 分钟车速，2012-03-01 ~ 2012-06-27。
本脚本取 50 个均匀分布的线圈，重采样到 15 分钟，构造：
  - 当前/滞后/滚动车速
  - 时段、星期、是否周末
  - 全网平均车速
  - 训练期得到的线圈历史均值/标准差/25 分位
预测目标：未来 1 小时 / 3 小时车速是否低于 40 mph。
"""
import json
import pickle
import warnings
from pathlib import Path

# 当前 macOS + OpenBLAS 环境下，sklearn 的 matmul 会误报数值告警；
# 随机数据也会触发，但预测结果有限且正常，这里只屏蔽噪声。
warnings.filterwarnings("ignore", message=".*encountered in matmul.*")
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_原始数据/公开交通数据/metr_la_jsd/METR_LA.pkl"
OUT = ROOT / "02_代码/models/外部预测验证_METRLA.json"

THRESHOLD_MPH = 40.0
N_SENSORS = 40
FREQ = "15min"
HORIZONS = {"1h": 4, "3h": 12}  # 15 分钟步长
VAL_START = pd.Timestamp("2012-05-16")
TEST_START = pd.Timestamp("2012-06-06")


def load_speed_matrix():
    with open(DATA, "rb") as f:
        obj = pickle.load(f)
    speed = obj["Node"]["TrafficNode"].astype("float32")
    ts = pd.date_range("2012-03-01", periods=speed.shape[0], freq="5min")
    sensors = np.linspace(0, speed.shape[1] - 1, N_SENSORS).astype(int)
    df = pd.DataFrame(speed[:, sensors], index=ts,
                      columns=[f"s{i}" for i in sensors])
    df = df.resample(FREQ).mean()
    return df


def build_long(df):
    net = df.mean(axis=1)
    long = df.stack().reset_index()
    long.columns = ["timestamp", "sensor", "speed"]
    long["sensor_id"] = long["sensor"].str[1:].astype(int)
    long = long.sort_values(["sensor", "timestamp"]).reset_index(drop=True)

    g = long.groupby("sensor", sort=False)
    for lag in [1, 2, 4, 8, 12, 24, 48]:
        long[f"lag{lag}"] = g["speed"].shift(lag)
    for win in [4, 12, 24, 48]:
        long[f"roll_mean{win}"] = g["speed"].transform(
            lambda s: s.rolling(win, min_periods=max(2, win // 2)).mean())
        long[f"roll_std{win}"] = g["speed"].transform(
            lambda s: s.rolling(win, min_periods=max(2, win // 2)).std())
    long["diff1"] = long["speed"] - long["lag1"]
    long["diff4"] = long["speed"] - long["lag4"]

    long["network_mean"] = long["timestamp"].map(net)
    long["network_mean_lag1"] = long.groupby("sensor", sort=False)["network_mean"].shift(1)

    ts = long["timestamp"]
    hour = ts.dt.hour + ts.dt.minute / 60.0
    dow = ts.dt.dayofweek
    long["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    long["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    long["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    long["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    long["is_weekend"] = (dow >= 5).astype(int)

    for name, h in HORIZONS.items():
        future = long.groupby("sensor", sort=False)["speed"].shift(-h)
        long[f"y_{name}"] = np.where(
            future.isna(), np.nan, (future < THRESHOLD_MPH).astype(float))
    return long


def split_for_horizon(long, h):
    train_end = VAL_START - pd.Timedelta(minutes=15 * h)
    val_end = TEST_START - pd.Timedelta(minutes=15 * h)
    train = long[long["timestamp"] < train_end].copy()
    val = long[(long["timestamp"] >= VAL_START) & (long["timestamp"] < val_end)].copy()
    test = long[long["timestamp"] >= TEST_START].copy()
    return train, val, test


def add_sensor_stats(train, val, test):
    stats = train.groupby("sensor")["speed"].agg(
        sensor_mean="mean",
        sensor_std="std",
        sensor_p25=lambda s: s.quantile(0.25),
    )
    out = []
    for part in (train, val, test):
        part = part.drop(columns=["sensor_mean", "sensor_std", "sensor_p25"],
                         errors="ignore")
        part = part.merge(stats, left_on="sensor", right_index=True, how="left")
        part["sensor_mean"] = part["sensor_mean"].fillna(train["speed"].mean())
        part["sensor_std"] = part["sensor_std"].fillna(train["speed"].std())
        part["sensor_p25"] = part["sensor_p25"].fillna(train["speed"].quantile(0.25))
        part["speed_ratio"] = part["speed"] / part["sensor_mean"].replace(0, np.nan)
        part["speed_ratio"] = part["speed_ratio"].replace([np.inf, -np.inf], np.nan)
        out.append(part)
    return out[0], out[1], out[2]


def metrics(y, prob, hard=None):
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= 0.5).astype(int) if hard is None else np.asarray(hard).astype(int)
    prec, rec, _ = precision_recall_curve(y, prob)
    best_f1 = float(np.nanmax(2 * prec * rec / (prec + rec + 1e-9)))
    return {
        "auc": float(roc_auc_score(y, prob)),
        "prAuc": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, pred if hard is not None else prob)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "bestF1": best_f1,
    }


def main():
    df = load_speed_matrix()
    long = build_long(df)
    base_feature_cols = [c for c in long.columns
                         if c not in ("timestamp", "sensor", "speed")
                         and not c.startswith("y_")]
    results = {
        "meta": {
            "source": "METR-LA (Zenodo/UCTB mirror), Los Angeles County loop detectors",
            "sensors": N_SENSORS,
            "frequency": FREQ,
            "thresholdMph": THRESHOLD_MPH,
            "timeRange": [str(df.index.min()), str(df.index.max())],
            "valStart": str(VAL_START),
            "testStart": str(TEST_START),
            "features": 0,
            "note": "未来 1h/3h 车速 <40mph 视为拥堵；特征只用当前/过去，线圈统计量只用训练期。",
        },
        "horizons": {},
    }

    for name, h in HORIZONS.items():
        train, val, test = split_for_horizon(long, h)
        train, val, test = add_sensor_stats(train, val, test)
        target = f"y_{name}"
        feature_cols = [c for c in train.columns
                        if c not in ("timestamp", "sensor", "speed")
                        and not c.startswith("y_")]
        results["meta"]["features"] = len(feature_cols)
        train = train.dropna(subset=[target])
        val = val.dropna(subset=[target])
        test = test.dropna(subset=[target])

        imputer = SimpleImputer(strategy="median")
        Xtr = np.clip(imputer.fit_transform(train[feature_cols]), -1e6, 1e6)
        Xte = np.clip(imputer.transform(test[feature_cols]), -1e6, 1e6)
        ytr = train[target].astype(int).to_numpy()
        yva = val[target].astype(int).to_numpy()
        yte = test[target].astype(int).to_numpy()

        models = {
            "随机森林": RandomForestClassifier(
                n_estimators=120, max_depth=22, min_samples_leaf=10,
                n_jobs=-1, random_state=42),
            "直方图梯度提升": HistGradientBoostingClassifier(
                max_iter=180, learning_rate=0.07, max_leaf_nodes=63,
                min_samples_leaf=40, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.1, random_state=42),
            "极端随机树": ExtraTreesClassifier(
                n_estimators=120, max_depth=24, min_samples_leaf=5,
                n_jobs=-1, random_state=42),
            "神经网络 MLP": make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=50,
                              early_stopping=True, random_state=42)),
            "逻辑回归": make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(max_iter=1000, random_state=42)),
            "单棵决策树": DecisionTreeClassifier(
                max_depth=12, min_samples_leaf=20, random_state=42),
        }

        horizon = {
            "positiveRate": {
                "train": float(ytr.mean()),
                "val": float(yva.mean()),
                "test": float(yte.mean()),
            },
            "rows": {"train": len(train), "val": len(val), "test": len(test)},
            "models": {},
        }

        # 持续性基线：当前车速低于阈值
        persist_score = (THRESHOLD_MPH - test["speed"]).to_numpy()
        persist_hard = (test["speed"] < THRESHOLD_MPH).astype(int).to_numpy()
        horizon["models"]["持续性基线"] = metrics(yte, persist_score, hard=persist_hard)

        for mname, model in models.items():
            model.fit(Xtr, ytr)
            prob = model.predict_proba(Xte)[:, 1]
            horizon["models"][mname] = metrics(yte, prob)

        results["horizons"][name] = horizon
        print(f"[{name}] rows train/val/test = {len(train)}/{len(val)}/{len(test)}",
              "positive =", round(float(yte.mean()) * 100, 2), "%")
        for mname, m in horizon["models"].items():
            print(f"  {mname:8s} AUC={m['auc']:.4f} PR={m['prAuc']:.4f} "
                  f"Brier={m['brier']:.4f} F1={m['f1']:.3f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
