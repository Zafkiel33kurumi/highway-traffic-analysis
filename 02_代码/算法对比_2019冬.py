# ===================== 2019 冬外部测试集 · 多算法对比 =====================
# 目的：用 2019-01-15 ~ 2019-02-28 这段"没参与训练"的数据做外部测试，
#       比较直方图梯度提升、随机森林、神经网络等主流算法。
#
# 切分：
#   训练：2018-11-01 ~ 2019-01-14（只用测试期之前的数据）
#   测试：2019-01-15 ~ 2019-02-28（波特兰高速_真实数据_2019冬.csv，45,374 条）
#   断面画像只用训练期统计，避免未来信息泄漏。
#
# 任务：预测未来 1 小时是否拥堵（车速 < 70 km/h）。

from pathlib import Path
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
WINTER = BASE_DIR / "01_原始数据" / "波特兰高速_真实数据_2019冬.csv"
OUT = HERE / "models" / "算法对比_2019冬.json"

TEST_START = pd.Timestamp("2019-01-15")
TEST_END = pd.Timestamp("2019-03-01")
SEED = 42


def load_em():
    """复用断面增强模型的清洗、画像与时序构造，保证和线上同一套口径。"""
    spec = importlib.util.spec_from_file_location("duanmian", HERE / "断面增强模型.py")
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    return em


def build_data(em):
    base = em.load()
    winter = pd.read_csv(WINTER, parse_dates=["timestamp"],
                         usecols=["station_id", "timestamp"])

    # 画像只用测试期之前的数据统计；测试期的均值不能提前知道。
    profile_train = base[base.timestamp < TEST_START].copy()
    df = em.add_station_profile(base, profile_train)
    df = em.add_temporal(df)

    feats = em.BASE_FEATS + em.PROFILE_FEATS + em.TEMPORAL_FEATS
    cats = [c for c in em.CAT_TEMPORAL if c in feats]
    # 少量派生特征可能出现 inf（例如除零），统一当缺失值处理，避免线性模型/神经网络数值溢出。
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)

    train = df[(df.timestamp < TEST_START) & df.cong_next1.notna()].copy()
    test_keys = pd.MultiIndex.from_frame(winter[["station_id", "timestamp"]])
    df_keys = pd.MultiIndex.from_arrays([df.station_id, df.timestamp])
    test = df[df_keys.isin(test_keys) & df.cong_next1.notna()].copy()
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


def main():
    print("构造数据（训练=测试期之前，测试=2019 冬）…", flush=True)
    em = load_em()
    train, test, feats, cats = build_data(em)
    Xtr, Xte = train[feats], test[feats]
    ytr = train.cong_next1.astype(int).values
    yte = test.cong_next1.astype(int).values
    print(f"训练 {len(train):,}｜测试 {len(test):,}｜特征 {len(feats)}｜"
          f"训练拥堵率 {ytr.mean():.1%}｜测试拥堵率 {yte.mean():.1%}", flush=True)

    cat_mask = [f in cats for f in feats]
    models = {
        "常数基准（全猜多数类）": tree_pipeline(DummyClassifier(strategy="prior")),
        "逻辑回归（线性）": linear_pipeline(
            LogisticRegression(max_iter=1000, C=0.1, solver="lbfgs", random_state=SEED),
            feats, cats),
        "单棵决策树": tree_pipeline(
            DecisionTreeClassifier(max_depth=14, min_samples_leaf=40, random_state=SEED)),
        "随机森林（Bagging）": tree_pipeline(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                   n_jobs=-1, random_state=SEED)),
        "极端随机树（ExtraTrees）": tree_pipeline(
            ExtraTreesClassifier(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                                 n_jobs=-1, random_state=SEED)),
        "直方图梯度提升（统一整数编码）": tree_pipeline(
            HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
                n_iter_no_change=25, random_state=SEED)),
        "直方图梯度提升（生产配置·原生类别）": tree_pipeline(
            HistGradientBoostingClassifier(
                max_iter=350, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
                n_iter_no_change=25, random_state=SEED, categorical_features=cat_mask)),
        "直方图梯度提升（小数据正则版）": tree_pipeline(
            HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=60,
                l2_regularization=5.0, early_stopping=True, validation_fraction=0.2,
                n_iter_no_change=20, random_state=SEED, categorical_features=cat_mask)),
        "神经网络 MLP（64-32）": linear_pipeline(
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=1024,
                          learning_rate_init=5e-4, max_iter=80, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=8,
                          random_state=SEED), feats, cats),
    }

    results = {
        "meta": {
            "split": "train: 2018-11-01 ~ 2019-01-14; test: 2019-01-15 ~ 2019-02-28",
            "train": int(len(train)), "test": int(len(test)),
            "features": int(len(feats)),
            "trainCongestion": round(float(ytr.mean()), 4),
            "testCongestion": round(float(yte.mean()), 4),
            "testFile": str(WINTER.relative_to(BASE_DIR)),
        },
        "models": {},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def save():
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, model in models.items():
        t0 = time.time()
        model.fit(Xtr, ytr)
        prob = model.predict_proba(Xte)[:, 1]
        sec = time.time() - t0
        n_feat = len(feats)
        if "pre" in getattr(model, "named_steps", {}):
            n_feat = len(model.named_steps["pre"].get_feature_names_out())
        m = score_clf(yte, prob, sec, n_feat)
        results["models"][name] = m
        save()
        print(f"  {name:34s} AUC={m['auc']:.4f} PR-AUC={m['prAuc']:.4f} "
              f"Brier={m['brier']:.4f} F1={m['f1']:.3f} bestF1={m['bestF1']:.3f} "
              f"{m['seconds']:.0f}s", flush=True)

    print("\n按 AUC 排名：", flush=True)
    rank = sorted(results["models"].items(), key=lambda kv: -kv[1]["auc"])
    for i, (name, m) in enumerate(rank, 1):
        print(f"  {i}. {name:34s} AUC={m['auc']:.4f} PR-AUC={m['prAuc']:.4f} "
              f"F1={m['f1']:.3f} Brier={m['brier']:.4f}", flush=True)
    print(f"\n结果已写入 {OUT}", flush=True)


if __name__ == "__main__":
    main()
