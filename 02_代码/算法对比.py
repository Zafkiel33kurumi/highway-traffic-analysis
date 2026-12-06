# ===================== 算法对比 · 同一套特征、同一个时间切分 =====================
# 目的：回答"到底哪个算法最好"，而不是凭感觉选模型。
# 对比 5 类算法在同一份 C 组特征（断面画像 + 时序 + 上下游）上的表现：
#   逻辑回归（线性）、单棵决策树、随机森林（Bagging）、极端随机树（ExtraTrees）、
#   直方图梯度提升（HistGradientBoosting，当前线上模型）。
#
# 任务 1：未来 1 小时是否拥堵（主任务，分类）
# 任务 2：未来 1 小时车速（辅助任务，回归）
#
# 切分与 02_代码/断面增强模型.py 完全一致：
#   训练 2018-11 ~ 2019-04，测试 2019-11 ~ 2020-01（避开疫情期）。
#   特征只用到"此刻及以前"，标签是下一小时的观测，不存在未来泄漏。
#
# 预处理按算法各自合适的方式：
#   树模型：中位数补缺，类别编码保留为整数（树可以自己切）；
#   线性模型：中位数补缺 + 标准化，类别做 One-Hot。
#   不针对单个算法做大规模调参，先比"默认合理配置"下的上限差异。

from pathlib import Path
import importlib.util
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent
OUT = HERE / "models" / "算法对比_结果.json"
TRAIN_END = pd.Timestamp("2019-11-01")
TEST_END = pd.Timestamp("2020-02-01")
SEED = 42


def load_enhanced():
    """复用断面增强模型的数据构造，保证和线上模型同一套口径。"""
    spec = importlib.util.spec_from_file_location("duanmian", HERE / "断面增强模型.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    return em


def build_data(em):
    base = em.load()
    tr_raw = base[base.timestamp < TRAIN_END].copy()
    df = em.add_station_profile(base, tr_raw)      # 画像只用训练期统计
    df = em.add_temporal(df)
    train = df[(df.timestamp < TRAIN_END) & df.cong_next1.notna()].copy()
    test = df[(df.timestamp >= TRAIN_END) & (df.timestamp < TEST_END)
              & df.cong_next1.notna()].copy()
    feats = em.BASE_FEATS + em.PROFILE_FEATS + em.TEMPORAL_FEATS
    # 与线上模型完全一致：只把确实在特征清单里的类别列交给 One-Hot
    cats = [c for c in em.CAT_TEMPORAL if c in feats]
    return train, test, feats, cats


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


def score_clf(y, prob, seconds):
    pred = prob >= 0.5
    return {
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "prAuc": round(float(average_precision_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "f1": round(float(f1_score(y, pred)), 3),
        "seconds": round(seconds, 1),
    }


def main():
    em = load_enhanced()
    print("构造数据（与线上模型同口径）…", flush=True)
    train, test, feats, cats = build_data(em)
    Xtr, Xte = train[feats], test[feats]
    ytr = train.cong_next1.astype(int).values
    yte = test.cong_next1.astype(int).values
    print(f"训练 {len(train):,}｜测试 {len(test):,}｜特征 {len(feats)}｜"
          f"测试期拥堵率 {yte.mean():.1%}", flush=True)

    clf_models = {
        "常数基准（全预测多数类）": tree_pipeline(DummyClassifier(strategy="prior")),
        "逻辑回归（线性）": linear_pipeline(
            LogisticRegression(max_iter=300, solver="lbfgs", random_state=SEED), feats, cats),
        "单棵决策树": tree_pipeline(
            DecisionTreeClassifier(max_depth=14, min_samples_leaf=40, random_state=SEED)),
        "随机森林（Bagging）": tree_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED)),
        "极端随机树（ExtraTrees）": tree_pipeline(
            ExtraTreesClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                 n_jobs=-1, random_state=SEED)),
        "直方图梯度提升（梯度提升树）": tree_pipeline(
            HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
                n_iter_no_change=25, random_state=SEED)),
    }

    results = {"split": {"trainEnd": str(TRAIN_END), "testEnd": str(TEST_END),
                         "train": len(train), "test": len(test),
                         "features": len(feats), "testCongestion": round(float(yte.mean()), 4)},
               "classification": {}, "regression": {}}

    print("\n===== 任务 1：未来 1 小时拥堵（分类）=====", flush=True)
    fitted = {}
    for name, model in clf_models.items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        fit_s = time.time() - t0
        t1 = time.time()
        prob = model.predict_proba(Xte)[:, 1]
        pred_s = time.time() - t1
        m = score_clf(yte, prob, fit_s + pred_s)
        n_feat = len(feats)
        if "pre" in getattr(model, "named_steps", {}):
            n_feat = len(model.named_steps["pre"].get_feature_names_out())
        m["featuresUsed"] = int(n_feat)
        results["classification"][name] = m
        fitted[name] = model
        print(f"  {name:24s} AUC={m['auc']:.4f} PR-AUC={m['prAuc']:.4f} "
              f"Brier={m['brier']:.4f} F1={m['f1']:.3f} 用时={m['seconds']:.0f}s", flush=True)

    rank = sorted(results["classification"].items(), key=lambda kv: -kv[1]["auc"])
    print("\n按 AUC 排名：", flush=True)
    for i, (name, m) in enumerate(rank, 1):
        print(f"  {i}. {name:24s} AUC={m['auc']:.4f} PR-AUC={m['prAuc']:.4f}", flush=True)

    # ---------- 任务 2：未来 1 小时车速（回归）----------
    print("\n===== 任务 2：未来 1 小时车速（回归）=====", flush=True)
    mask_tr = train.speed_next1.notna().values
    mask_te = test.speed_next1.notna().values
    Xr, Xe = Xtr[mask_tr], Xte[mask_te]
    yr, ye = train.speed_next1.values[mask_tr], test.speed_next1.values[mask_te]

    reg_models = {
        "岭回归（线性）": linear_pipeline(Ridge(alpha=1.0), feats, cats),
        "随机森林（Bagging）": tree_pipeline(
            RandomForestRegressor(n_estimators=150, min_samples_leaf=10, n_jobs=-1,
                                  random_state=SEED)),
        "极端随机树（ExtraTrees）": tree_pipeline(
            ExtraTreesRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=-1,
                                random_state=SEED)),
        "直方图梯度提升（梯度提升树）": tree_pipeline(
            HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=30,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
                n_iter_no_change=20, random_state=SEED)),
    }
    for name, model in reg_models.items():
        t0 = time.time()
        model.fit(Xr, yr)
        pred = model.predict(Xe)
        sec = time.time() - t0
        m = {"r2": round(float(r2_score(ye, pred)), 4),
             "mae": round(float(mean_absolute_error(ye, pred)), 3),
             "seconds": round(sec, 1)}
        results["regression"][name] = m
        print(f"  {name:24s} R²={m['r2']:.4f} MAE={m['mae']:.2f} 用时={m['seconds']:.0f}s", flush=True)

    rrank = sorted(results["regression"].items(), key=lambda kv: -kv[1]["r2"])
    print("\n按 R² 排名：", flush=True)
    for i, (name, m) in enumerate(rrank, 1):
        print(f"  {i}. {name:24s} R²={m['r2']:.4f} MAE={m['mae']:.2f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
