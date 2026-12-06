# ===================== 长 horizon + 滚动回测（只做真预测） =====================
# 任务：用 t 时刻及以前的数据，预测 t+h 小时是否拥堵（h = 1/3/6/12）。
# 回测：扩展窗口，3 折，测试块不重叠。
#   F1 跨期：训练 <2019-01-15，测试 2019-01-15 ~ 2019-02-28
#   F2 域内：训练 <2019-05-01，测试 2019-11-01 ~ 2019-12-31
#   F3 滚动：训练 <2020-01-01，测试 2020-01-01 ~ 2020-02-29
# 模型：随机森林、直方图梯度提升；每个 horizon 都配持续性基线（-speed_lag1）。
# 说明：不做 nowcast；加州/潍坊/UCI 不进入这里。

from pathlib import Path
import importlib.util
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score)
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent
OUT = HERE / "models" / "长horizon滚动回测.json"
SEED = 42
HORIZONS = [1, 3, 6, 12]


def load_em():
    spec = importlib.util.spec_from_file_location("duanmian", HERE / "断面增强模型.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    return em


def add_long_labels(df):
    """未来 h 小时是否拥堵：只用于评估，不进特征。"""
    for h in (3, 6, 12):
        piv = df.pivot(index="timestamp", columns="station_id", values="avg_speed_kmh").sort_index()
        full = pd.date_range(piv.index.min(), piv.index.max(), freq="h")
        s = (piv.reindex(full).shift(-h) < 70).astype(float).stack().rename(f"cong_next{h}")
        mi = pd.MultiIndex.from_arrays([df["timestamp"].values, df["station_id"].values])
        df[f"cong_next{h}"] = s.reindex(mi).to_numpy()
    return df


def build_models(feats, cats):
    cat_mask = [f in cats for f in feats]
    return {
        "RF": Pipeline([("imp", SimpleImputer(strategy="median")),
                        ("clf", RandomForestClassifier(
                            n_estimators=100, min_samples_leaf=20, max_features="sqrt",
                            n_jobs=-1, random_state=SEED))]),
        "HGB": Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", HistGradientBoostingClassifier(
                             max_iter=200, learning_rate=0.07, max_leaf_nodes=63,
                             min_samples_leaf=40, l2_regularization=1.0, early_stopping=True,
                             validation_fraction=0.12, n_iter_no_change=20,
                             random_state=SEED, categorical_features=cat_mask))]),
    }


def score(y, prob, seconds=None):
    out = {
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "prAuc": round(float(average_precision_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "n": int(len(y)),
        "positiveRate": round(float(np.mean(y)), 4),
    }
    if seconds is not None:
        out["seconds"] = round(seconds, 1)
    return out


def main():
    em = load_em()
    base = em.load()
    base_t = add_long_labels(em.add_temporal(base))
    feats = em.BASE_FEATS + em.PROFILE_FEATS + em.TEMPORAL_FEATS
    cats = [c for c in em.CAT_TEMPORAL if c in feats]

    folds = [
        ("F1 跨期2019冬", pd.Timestamp("2019-01-15"), pd.Timestamp("2019-01-15"), pd.Timestamp("2019-03-01")),
        ("F2 域内2019-20初", pd.Timestamp("2019-05-01"), pd.Timestamp("2019-11-01"), pd.Timestamp("2020-01-01")),
        ("F3 滚动2020初", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-01")),
    ]
    results = {"meta": {"horizons": HORIZONS, "features": len(feats),
                        "models": ["RF", "HGB", "持续性(-speed_lag1)"],
                        "split": "expanding window, 3 folds, non-overlapping test blocks"},
               "folds": {}}
    OUT.parent.mkdir(parents=True, exist_ok=True)

    for fold_name, train_end, test_start, test_end in folds:
        print(f"\n===== {fold_name} =====", flush=True)
        train_raw = base[base.timestamp < train_end].copy()
        df = em.add_station_profile(base_t.copy(), train_raw)
        train = df[df.timestamp < train_end].copy()
        test = df[(df.timestamp >= test_start) & (df.timestamp < test_end)].copy()
        results["folds"][fold_name] = {"meta": {
            "trainEnd": str(train_end.date()), "testStart": str(test_start.date()),
            "testEnd": str(test_end.date()), "trainRows": int(len(train)), "testRows": int(len(test)),
        }, "horizons": {}}

        for h in HORIZONS:
            ycol = f"cong_next{h}"
            # 清除边界：训练行必须满足 t+h 仍落在测试开始之前，
            # 否则最后几小时的训练标签会看到测试期的数据。
            cutoff = train_end - pd.Timedelta(hours=h)
            tr = train[(train.timestamp < cutoff) & train[ycol].notna()].copy()
            te = test[test[ycol].notna()].copy()
            Xtr = tr[feats].replace([np.inf, -np.inf], np.nan)
            Xte = te[feats].replace([np.inf, -np.inf], np.nan)
            ytr = tr[ycol].astype(int).values
            yte = te[ycol].astype(int).values
            fold_h = {"positiveRate": round(float(yte.mean()), 4), "n": int(len(yte))}

            # 持续性基线：用上一小时速度（越低越堵）。
            # 用 sigmoid 映射成 0~1 的概率，保证 Brier 可算；AUC/PR-AUC 与 -speed_lag1 等价。
            speed_prev = te["speed_lag1"].astype(float).values
            base_score = 1.0 / (1.0 + np.exp((speed_prev - 70.0) / 5.0))
            m = np.isfinite(base_score) & np.isfinite(yte)
            fold_h["持续性(-speed_lag1)"] = score(yte[m], base_score[m])

            for name, model in build_models(feats, cats).items():
                t0 = time.time()
                model.fit(Xtr, ytr)
                prob = model.predict_proba(Xte)[:, 1]
                fold_h[name] = score(yte, prob, time.time() - t0)
                print(f"  h={h:2d}h {name:4s} AUC={fold_h[name]['auc']:.4f} "
                      f"PR-AUC={fold_h[name]['prAuc']:.4f} Brier={fold_h[name]['brier']:.4f} "
                      f"正例率={fold_h['positiveRate']:.1%} {fold_h[name]['seconds']:.0f}s", flush=True)
            results["folds"][fold_name]["horizons"][str(h)] = fold_h
            OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n结果已写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
