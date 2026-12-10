# ===================== 面谈对照实验：把 AUC 从 0.826 提上去 =====================
# 对应 2026-11-29 面谈老师提的三条建议：小神经网络、特征乘积、归一化。
# 目的：验证"换模型/加交互/归一化"能不能把 4 输入基线的 AUC 0.826 拉到 0.9；
#       再对照真正有效的"断面画像 / 时序邻站"两层特征。
#
# 两套评估口径：
#   随机 8:2 —— 与旧版报告一致（老师看到的 0.826 就是它），随机切分偏乐观；
#   严格时间切分 —— 训练 2018-11~2019-11-01，测试 2019-11-01~2020-02-01（跨年同季）。
#
# 输出：02_代码/models/面谈对照实验_结果.json
# 用法：python3 02_代码/面谈对照实验.py

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import 断面增强模型 as M

RS = 42
OUT = Path(__file__).resolve().parent / "models" / "面谈对照实验_结果.json"
A4 = ["hour_of_day", "wx_code", "day_type_code", "lane_count"]


def ece(y, p, bins=10):
    """按预测概率等宽分 10 箱，加权 |预测均值 - 实测比例|，单位：百分点。"""
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def score(y, p, tag, feats, sec):
    return {"实验": tag, "特征数": len(feats),
            "AUC": round(float(roc_auc_score(y, p)), 4),
            "PR-AUC": round(float(average_precision_score(y, p)), 4),
            "Brier": round(float(brier_score_loss(y, p)), 4),
            "F1@0.30": round(float(f1_score(y, (p >= .30).astype(int))), 3),
            "精确率@0.30": round(float(precision_score(y, (p >= .30).astype(int))), 3),
            "召回率@0.30": round(float(recall_score(y, (p >= .30).astype(int))), 3),
            "ECE(pp)": round(float(ece(y, p)) * 100, 2),
            "训练秒": round(sec, 1)}


def run(model, tr, te, feats, tag, res, scale=False):
    t0 = time.time()
    clf = make_pipeline(StandardScaler(), model) if scale else model
    clf.fit(tr[feats], tr["cong"])
    r = score(te["cong"].values, clf.predict_proba(te[feats])[:, 1], tag, feats, time.time() - t0)
    res.append(r)
    print(json.dumps(r, ensure_ascii=False), flush=True)


def add_products(d):
    """老师说的"特征乘积"：把两两条件相乘成新维度（交互项）。"""
    d["h_x_wx"] = d.hour_of_day * (d.wx_code + 1)
    d["h_x_dt"] = d.hour_of_day * (d.day_type_code + 1)
    d["lane_x_wx"] = d.lane_count * (d.wx_code + 1)
    d["lane_x_dt"] = d.lane_count * (d.day_type_code + 1)
    d["h_sq"] = d.hour_of_day ** 2
    d["wx_x_dt"] = (d.wx_code + 1) * (d.day_type_code + 1)


def main():
    res = []
    print("读取数据 ...", flush=True)
    df = M.load()
    print(f"共 {len(df):,} 条，拥堵率 {df.cong.mean() * 100:.2f}%", flush=True)

    # ---------- 口径一：随机 8:2（复现老师看到的 0.826） ----------
    tr, te = train_test_split(df, test_size=0.2, random_state=RS, stratify=df.cong)
    run(RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                               random_state=RS), tr, te, A4, "随机8:2 · 4 输入 RF 基线", res)
    add_products(df)
    A4P = A4 + ["h_x_wx", "h_x_dt", "lane_x_wx", "lane_x_dt", "h_sq", "wx_x_dt"]
    # 注意：tr/te 是 df 的视图，加列后自动带上；切分后重新取一次，保证列一致
    tr, te = train_test_split(df, test_size=0.2, random_state=RS, stratify=df.cong)
    run(RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1,
                               random_state=RS), tr, te, A4P, "随机8:2 · 4 输入 + 乘积 RF", res)
    run(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        tr, te, A4P, "随机8:2 · 归一化 + 逻辑回归 + 乘积", res)
    run(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True,
                      random_state=RS), tr, te, A4P, "随机8:2 · 归一化 + 小神经网络", res, scale=True)

    # ---------- 口径二：严格时间切分 ----------
    df = M.add_station_profile(df, df[df.timestamp < "2019-11-01"])
    tr = df[df.timestamp < "2019-11-01"]
    te = df[(df.timestamp >= "2019-11-01") & (df.timestamp < "2020-02-01")]
    print(f"时间切分：训练 {len(tr):,} / 测试 {len(te):,}", flush=True)
    A = M.BASE_FEATS + M.CAT_FEATS
    run(HistGradientBoostingClassifier(max_iter=350, learning_rate=0.07, random_state=RS),
        tr, te, A, "时间切分 · A 基准 HGB", res)
    run(RandomForestClassifier(n_estimators=200, min_samples_leaf=20, n_jobs=-1,
                               random_state=RS), tr, te, A, "时间切分 · A 基准 RF", res)
    run(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True,
                      random_state=RS), tr, te, A, "时间切分 · A 基准 + 归一化小神经网络", res, scale=True)

    B = A + M.PROFILE_FEATS
    run(HistGradientBoostingClassifier(max_iter=350, learning_rate=0.07, random_state=RS),
        tr, te, B, "时间切分 · B 断面画像 HGB", res)
    run(RandomForestClassifier(n_estimators=160, min_samples_leaf=12, max_depth=18,
                               max_features="sqrt", n_jobs=-1, random_state=RS),
        tr, te, B, "时间切分 · B 断面画像 RF", res)

    # ---------- 消融：B 里三组信息各自值多少 ----------
    for tag, feats in {
        "消融 · B 去断面身份": [f for f in B if f != "station_code"],
        "消融 · B 去断面历史统计": [f for f in B if not f.startswith("st_")],
        "消融 · B 去天气": [f for f in B if f not in ("wx_code", "temp_c", "precip_mm", "snow_cm")],
    }.items():
        run(HistGradientBoostingClassifier(max_iter=350, learning_rate=0.07, random_state=RS),
            tr, te, feats, tag, res)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"split": {"train": len(tr), "test": len(te)},
                               "results": res}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"结果写入 {OUT}")
    print("C 时序邻站：见 models/断面增强模型_指标.json（同一时间切分，RF 0.9988 / 下一时段 0.9797）")


if __name__ == "__main__":
    main()
