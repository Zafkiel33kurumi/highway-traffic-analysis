# ===================== 严谨评估 · 断面增强模型 =====================
# 目的：回答"未来 1 小时 AUC 0.97 是不是虚高"。
# 做法参考 TRIPOD+AI 的报告要求：
#   1) 判别力：ROC-AUC、PR-AUC（平均精度），附逐日 block bootstrap 95% 置信区间；
#   2) 校准：Brier、LogLoss、ECE/MCE、校准斜率与截距、可靠性分箱；
#   3) 决策效用：净收益（decision curve analysis），阈值 0.1~0.9；
#   4) 阈值指标：0.30（调度实际使用）与 0.50，含敏感度/特异度/PPV/NPV/F1/MCC/Kappa；
#   5) 基线对照：持续法（当前车速 / 当前拥堵状态）、断面×时段气候法；
#   6) 稳定性：三折滚动时间外推（2019-02~04、2019-08~10、2019-11~2020-01）；
#   7) 亚组：天气、日期类型、时段、断面，逐组报告并统计低于 0.80 的断面数。
#
# 用法：python3 02_代码/严谨评估.py

from pathlib import Path
import importlib.util
import json
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score,
                             confusion_matrix, log_loss, matthews_corrcoef, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "02_代码" / "models" / "严谨评估_结果.json"
TRAIN_END = pd.Timestamp("2019-11-01")
TEST_START, TEST_END = TRAIN_END, pd.Timestamp("2020-02-01")
RNG = np.random.default_rng(42)
REPS = 300


def load_model_module():
    spec = importlib.util.spec_from_file_location("station_model", BASE / "02_代码" / "断面增强模型.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = load_model_module()
BASE_FEATS, PROFILE_FEATS, TEMPORAL_FEATS = M.BASE_FEATS, M.PROFILE_FEATS, M.TEMPORAL_FEATS
CAT_FEATS, CAT_PROFILE = M.CAT_FEATS, M.CAT_PROFILE


# ---------------- 指标 ----------------

def threshold_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    return {
        "threshold": thr, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "sensitivity": round(float(sens), 4), "specificity": round(float(spec), 4),
        "ppv": round(float(ppv), 4), "npv": round(float(npv), 4),
        "f1": round(float(f1), 4),
        "balancedAccuracy": round(float((sens + spec) / 2), 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4),
        "kappa": round(float(cohen_kappa_score(y, pred)), 4),
        "alertRate": round(float(pred.mean()), 4),
    }


def calibration_stats(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    n = len(y)
    rows, ece, mce = [], 0.0, 0.0
    reliability, resolution = 0.0, 0.0
    ybar = float(y.mean())
    for k in range(bins):
        mask = idx == k
        if mask.sum() == 0:
            continue
        conf, obs, cnt = float(p[mask].mean()), float(y[mask].mean()), int(mask.sum())
        ece += cnt / n * abs(conf - obs)
        mce = max(mce, abs(conf - obs))
        reliability += cnt / n * (conf - obs) ** 2
        resolution += cnt / n * (obs - ybar) ** 2
        rows.append({"bin": f"{edges[k]:.1f}-{edges[k+1]:.1f}", "n": cnt,
                     "pred": round(conf, 4), "observed": round(obs, 4)})
    eps = 1e-6
    pc = np.clip(p, eps, 1 - eps)
    logit = np.log(pc / (1 - pc))
    mu, sd = float(logit.mean()), float(logit.std())
    z = ((logit - mu) / sd).reshape(-1, 1)
    lr = LogisticRegression(penalty="l2", C=1e4, solver="lbfgs", max_iter=1000)
    lr.fit(z, y)
    slope = float(lr.coef_[0][0]) / sd
    intercept = float(lr.intercept_[0]) - slope * mu
    return {
        "ece": round(float(ece), 4), "mce": round(float(mce), 4),
        "slope": round(float(slope), 4),
        "intercept": round(float(intercept), 4),
        "meanPrediction": round(float(p.mean()), 4),
        "observedRate": round(ybar, 4),
        "brierReliability": round(float(reliability), 4),
        "brierResolution": round(float(resolution), 4),
        "brierUncertainty": round(float(ybar * (1 - ybar)), 4),
        "bins": rows,
    }


def net_benefit(y, p, thr):
    pred = p >= thr
    n = len(y)
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    return tp / n - fp / n * thr / (1 - thr)


def decision_curve(y, p, thresholds):
    prev = float(y.mean())
    out = []
    for t in thresholds:
        out.append({
            "threshold": round(float(t), 2),
            "model": round(float(net_benefit(y, p, t)), 4),
            "treatAll": round(float(prev - (1 - prev) * t / (1 - t)), 4),
            "treatNone": 0.0,
        })
    return out


def discrimination(y, p):
    return {"auc": float(roc_auc_score(y, p)),
            "prAuc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "logLoss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))}


def block_bootstrap(y, p, days, reps=REPS):
    """按天重抽样，保留同一天内的小时自相关。"""
    uniq = np.unique(days)
    idx_by_day = {d: np.where(days == d)[0] for d in uniq}
    acc = {"auc": [], "prAuc": [], "brier": []}
    for _ in range(reps):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_day[d] for d in pick])
        yy, pp = y[idx], p[idx]
        if yy.min() == yy.max():
            continue
        acc["auc"].append(roc_auc_score(yy, pp))
        acc["prAuc"].append(average_precision_score(yy, pp))
        acc["brier"].append(brier_score_loss(yy, pp))
    ci = {}
    for k, vals in acc.items():
        if len(vals) >= 30:
            ci[k] = [round(float(np.percentile(vals, 2.5)), 4),
                     round(float(np.percentile(vals, 97.5)), 4)]
        else:
            ci[k] = None
    return ci


def summarize(name, y, p, days):
    d = discrimination(y, p)
    d.update({"name": name, "n": int(len(y)), "positiveRate": round(float(y.mean()), 4),
              "ci95": block_bootstrap(y, p, days)})
    return d


# ---------------- 数据 ----------------

def build_frame(base, temporal, train_end, test_end):
    tr_raw = base[base.timestamp < train_end].copy()
    d = M.add_station_profile(temporal.copy(), tr_raw)
    tr = d[d.timestamp < train_end].copy()
    te = d[(d.timestamp >= train_end) & (d.timestamp < test_end)].copy()
    return tr, te


def get_xy(df):
    return df[df.cong_next1.notna()].copy()


def main():
    t0 = time.time()
    print("读取并构造特征…")
    base = M.load()
    temporal = M.add_temporal(base.copy())
    tr, te = build_frame(base, temporal, TRAIN_END, TEST_END)
    trf, tef = get_xy(tr), get_xy(te)
    print(f"训练 {len(trf):,}｜测试 {len(tef):,}｜测试拥堵率 {tef.cong_next1.mean():.1%}"
          f"｜构造耗时 {time.time()-t0:.0f}s")

    feats_b = BASE_FEATS + PROFILE_FEATS
    feats_c = BASE_FEATS + PROFILE_FEATS + TEMPORAL_FEATS
    print("训练 B 断面画像…")
    clf_b = M.fit_clf(trf, feats_b, CAT_PROFILE, "评估 B", target="cong_next1")
    print("训练 C 时序邻站…")
    clf_c = M.fit_clf(trf, feats_c, CAT_PROFILE, "评估 C", target="cong_next1")

    y = tef.cong_next1.values.astype(int)
    days = tef.timestamp.dt.floor("D").values
    p_b = clf_b.predict_proba(tef[feats_b])[:, 1]
    p_c = clf_c.predict_proba(tef[feats_c])[:, 1]

    # ---- 基线：持续法与气候法 ----
    # 持续法 1：用"当前车速"直接判断下一小时（车速越低越可能堵），不训练。
    p_persist_speed = 1 - (tef.avg_speed_kmh.values - tef.avg_speed_kmh.min()) / (
        tef.avg_speed_kmh.max() - tef.avg_speed_kmh.min())
    # 持续法 2：当前是否已经拥堵（0/1）。
    p_persist_cong = tef.cong.values.astype(float)
    # 持续法 3：只用"此刻车速 + 是否拥堵"训练一个 logistic，作为当前状态上限基线。
    cur_feats = ["avg_speed_kmh", "cong"]
    persist_model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=1000))
    persist_model.fit(trf[cur_feats], trf.cong_next1)
    p_persist_logit = persist_model.predict_proba(tef[cur_feats])[:, 1]
    # 气候法：训练期 断面 × 时段 × 日期类型 的拥堵率（k=30 平滑）。
    g = trf.groupby(["station_id", "hour_of_day", "day_type"]).cong.agg(["mean", "size"])
    k = 30.0
    base_rate = float(trf.cong.mean())
    g["smoothed"] = (g["size"] * g["mean"] + k * base_rate) / (g["size"] + k)
    clim = g["smoothed"].rename("clim").reset_index()
    tef = tef.merge(clim, on=["station_id", "hour_of_day", "day_type"], how="left")
    p_clim = tef.clim.fillna(base_rate).values

    results = {}
    for name, p in [("B 断面画像", p_b), ("C 时序邻站", p_c),
                    ("持续法（当前车速）", p_persist_speed),
                    ("持续法（当前拥堵状态）", p_persist_cong),
                    ("当前状态 logistic（车速+拥堵）", p_persist_logit),
                    ("气候法（断面×时段×日期）", p_clim)]:
        print(f"评估 {name}…")
        results[name] = summarize(name, y, p, days)
        results[name]["threshold0.5"] = threshold_metrics(y, p, 0.5)
        results[name]["threshold0.3"] = threshold_metrics(y, p, 0.3)

    # ---- 相对基线的提升 ----
    pe = results["当前状态 logistic（车速+拥堵）"]
    cl = results["气候法（断面×时段×日期）"]
    for name in ("B 断面画像", "C 时序邻站"):
        r = results[name]
        r["gainVsPersistence"] = {
            "auc": round(r["auc"] - pe["auc"], 4),
            "prAuc": round(r["prAuc"] - pe["prAuc"], 4),
            "brierSkill": round(1 - r["brier"] / pe["brier"], 4),
        }
        r["gainVsClimatology"] = {
            "auc": round(r["auc"] - cl["auc"], 4),
            "prAuc": round(r["prAuc"] - cl["prAuc"], 4),
            "brierSkill": round(1 - r["brier"] / cl["brier"], 4),
        }

    # ---- 校准 ----
    results["C 时序邻站"]["calibration"] = calibration_stats(y, p_c)
    results["B 断面画像"]["calibration"] = calibration_stats(y, p_b)
    results["气候法（断面×时段×日期）"]["calibration"] = calibration_stats(y, p_clim)

    # ---- 决策曲线 ----
    thresholds = [round(x, 2) for x in np.arange(0.05, 0.95, 0.05)]
    dc = {"thresholds": thresholds,
          "C": decision_curve(y, p_c, thresholds),
          "B": decision_curve(y, p_b, thresholds)}

    # ---- 亚组 ----
    ev = pd.DataFrame({
        "y": y, "p": p_c, "p_base": p_persist_logit, "p_clim": p_clim,
        "currentCong": tef.cong.values.astype(int),
        "wx": tef.wx.values, "day_type": tef.day_type.values,
        "hourBand": pd.cut(tef.hour_of_day, [-1, 5, 9, 14, 18, 23],
                           labels=["00-05", "06-09", "10-14", "15-18", "19-23"]).astype(str),
        "station": tef.station_id.values,
    })

    def group_metrics(g):
        return {"n": int(len(g)),
                "positiveRate": round(float(g.y.mean()), 4),
                "auc": round(float(roc_auc_score(g.y, g.p)), 4),
                "prAuc": round(float(average_precision_score(g.y, g.p)), 4),
                "brier": round(float(brier_score_loss(g.y, g.p)), 4)}

    def subgroup(col, min_n=200):
        out = {}
        for key, g in ev.groupby(col, observed=True):
            if len(g) < min_n or g.y.nunique() < 2:
                continue
            out[str(key)] = group_metrics(g)
        return out

    stations = subgroup("station", min_n=200)
    station_aucs = np.array([v["auc"] for v in stations.values()])
    worst = sorted(stations.items(), key=lambda kv: kv[1]["auc"])[:5]

    # 按"此刻是否已经拥堵"分层：已经堵的那层很容易，真正难的是"此刻不堵、下一小时堵"。
    stratified = {}
    for st in (0, 1):
        g = ev[ev.currentCong == st]
        if len(g) < 200 or g.y.nunique() < 2:
            continue
        stratified[f"当前{'拥堵' if st else '畅通'}"] = {
            **group_metrics(g),
            "currentStateLogistic": {
                "auc": round(float(roc_auc_score(g.y, g.p_base)), 4),
                "prAuc": round(float(average_precision_score(g.y, g.p_base)), 4),
            },
        }

    subgroups = {
        "weather": subgroup("wx"),
        "dayType": subgroup("day_type"),
        "hourBand": subgroup("hourBand"),
        "station": {
            "nStations": int(len(stations)),
            "medianAuc": round(float(np.median(station_aucs)), 4),
            "minAuc": round(float(station_aucs.min()), 4),
            "below080": int((station_aucs < 0.8).sum()),
            "worst5": {k: v for k, v in worst},
        },
        "byCurrentState": stratified,
    }

    # ---- 滚动时间外推（仅 C + 持续法） ----
    # 数据只覆盖两个冬季（2018-11~2019-04、2019-11~2020-01），所以按冬季内的
    # 月份做扩展窗口，不强行制造夏季折。
    folds = [
        ("2019-01 ~ 2019-02", pd.Timestamp("2019-01-01"), pd.Timestamp("2019-03-01")),
        ("2019-03 ~ 2019-04", pd.Timestamp("2019-03-01"), pd.Timestamp("2019-05-01")),
        ("2019-11 ~ 2020-01", TRAIN_END, TEST_END),
    ]
    rolling = []
    for label, tr_end, te_end in folds:
        print(f"滚动外推 {label}…")
        ftr, fte = build_frame(base, temporal, tr_end, te_end)
        ftr, fte = get_xy(ftr), get_xy(fte)
        fclf = M.fit_clf(ftr, feats_c, CAT_PROFILE, f"滚动 {label}", target="cong_next1")
        yy = fte.cong_next1.values.astype(int)
        pp = fclf.predict_proba(fte[feats_c])[:, 1]
        pm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                           LogisticRegression(max_iter=1000))
        pm.fit(ftr[cur_feats], ftr.cong_next1)
        pl = pm.predict_proba(fte[cur_feats])[:, 1]
        rolling.append({
            "period": label, "trainN": int(len(ftr)), "testN": int(len(fte)),
            "testPositiveRate": round(float(yy.mean()), 4),
            "C": {"auc": round(float(roc_auc_score(yy, pp)), 4),
                  "prAuc": round(float(average_precision_score(yy, pp)), 4),
                  "brier": round(float(brier_score_loss(yy, pp)), 4)},
            "currentStateLogistic": {"auc": round(float(roc_auc_score(yy, pl)), 4),
                                     "prAuc": round(float(average_precision_score(yy, pl)), 4),
                                     "brier": round(float(brier_score_loss(yy, pl)), 4)},
        })

    payload = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M"),
            "protocol": "跨年同季时间外推 + 逐日 block bootstrap（300 次）+ 基线对照",
            "split": {"trainEnd": str(TRAIN_END), "testStart": str(TEST_START),
                      "testEnd": str(TEST_END)},
            "trainN": int(len(trf)), "testN": int(len(tef)),
            "testPositiveRate": round(float(y.mean()), 4),
            "features": {"B": len(feats_b), "C": len(feats_c)},
            "thresholdNote": "调度提示阈值 0.30；0.50 仅用于通用对照",
        },
        "models": results,
        "decisionCurve": dc,
        "subgroups": subgroups,
        "rollingOrigin": rolling,
        "keyFindings": {
            "persistenceAuc": pe["auc"],
            "cAucGainVsPersistence": results["C 时序邻站"]["gainVsPersistence"]["auc"],
            "cAuc": results["C 时序邻站"]["auc"],
            "note": "拥堵有持续性：只用此刻车速和是否拥堵的 logistic 基线已有约 0.95 AUC；"
                    "C 的增量是 +0.03 左右。真正难的是‘当前畅通 → 下一小时拥堵’，"
                    "看 subgroups.byCurrentState。",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {OUT}")

    # ---- 控制台摘要 ----
    print("\n判别力（括号内为按天 bootstrap 95% CI）")
    print(f"{'模型':<24}{'AUC':>16}{'PR-AUC':>10}{'Brier':>9}{'LogLoss':>9}")
    for name, r in results.items():
        ci = r["ci95"]["auc"] or [np.nan, np.nan]
        print(f"{name:<24}{r['auc']:>8.4f} [{ci[0]:.3f},{ci[1]:.3f}]"
              f"{r['prAuc']:>10.4f}{r['brier']:>9.4f}{r['logLoss']:>9.4f}")

    c = results["C 时序邻站"]
    print(f"\nC 相对当前状态 logistic：AUC {c['gainVsPersistence']['auc']:+.4f}，"
          f"PR-AUC {c['gainVsPersistence']['prAuc']:+.4f}；"
          f"相对气候法：AUC {c['gainVsClimatology']['auc']:+.4f}")
    print(f"\nC 校准：ECE={c['calibration']['ece']:.4f} MCE={c['calibration']['mce']:.4f} "
          f"斜率={c['calibration']['slope']:.3f} 截距={c['calibration']['intercept']:.3f} "
          f"平均预测={c['calibration']['meanPrediction']:.3f} 实际={c['calibration']['observedRate']:.3f}")
    for thr in ("threshold0.3", "threshold0.5"):
        t = c[thr]
        print(f"C @ {t['threshold']:.2f}：敏感度 {t['sensitivity']:.3f} 特异度 {t['specificity']:.3f} "
              f"PPV {t['ppv']:.3f} NPV {t['npv']:.3f} F1 {t['f1']:.3f} "
              f"MCC {t['mcc']:.3f} 报警率 {t['alertRate']:.3f}")

    print("\n滚动时间外推（C）")
    for r in rolling:
        print(f"{r['period']}  测试拥堵率 {r['testPositiveRate']:.1%}  "
              f"C AUC {r['C']['auc']:.4f} / PR {r['C']['prAuc']:.4f} / Brier {r['C']['brier']:.4f}  "
              f"当前状态 logistic AUC {r['currentStateLogistic']['auc']:.4f}")

    print(f"\n逐断面：{subgroups['station']['nStations']} 个，"
          f"AUC 中位数 {subgroups['station']['medianAuc']:.4f}，"
          f"最低 {subgroups['station']['minAuc']:.4f}，"
          f"低于 0.80 的 {subgroups['station']['below080']} 个")

    print("\n按此刻状态分层（C，括号内为当前状态 logistic）")
    for k, v in subgroups["byCurrentState"].items():
        print(f"{k}：n={v['n']:,} 下一小时拥堵率 {v['positiveRate']:.1%}  "
              f"AUC {v['auc']:.4f}（{v['currentStateLogistic']['auc']:.4f}）  "
              f"PR-AUC {v['prAuc']:.4f}（{v['currentStateLogistic']['prAuc']:.4f}）")


if __name__ == "__main__":
    main()
