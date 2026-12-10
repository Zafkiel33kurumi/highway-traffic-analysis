# ===================== 评测：8766 预测层（画像查表 + 外推）到底能做什么 =====================
# 线上 8766 的“预测”不是模型，是画像查表：
#   道路 × 日期类型 × 时段 → 历史拥堵率；“1 小时后热点”= 查下一小时那一格。
# 本脚本用严格时间切分复现这件事，并在测试期上评：
#   1) 分档指标：AUC / PR-AUC / Brier / ECE（概率能不能直接当阈值用）
#   2) 热点排序：每个时刻取预测概率 Top-6，看有几个真的堵（precision@6 / recall@6）
#   3) 与两个基线比：持续法（按当前拥堵指数排序）、道路均值
#
# 切分：建画像只用 2026-10-25 之前的数据，测试 10-26 ~ 11-10（完全没参与统计）
# 注意：原始 CSV 没有天气字段，线上画像里的“天气维”这里省掉，
#       所以本评测是“无天气版画像”的严格下界；线上会略好一点。
#
# 用法：python3 02_代码/评测_画像预测层.py

from pathlib import Path
import json
import glob
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "12_潍坊路况" / "01_原始数据"
OUT = Path(__file__).resolve().parent / "评测_预测层"
OUT.mkdir(exist_ok=True)
CUT = pd.Timestamp("2026-10-26")
K = 20.0          # 画像收缩：样本少时向道路均值靠
K_ROAD = 50.0     # 道路均值向全局靠


def load():
    files = sorted(glob.glob(str(RAW / "历史交通路况信息*.csv")))
    df = pd.concat([pd.read_csv(f, encoding="gbk") for f in files], ignore_index=True)
    df["时间"] = pd.to_datetime(df["时间"].astype(str))
    df = df.drop_duplicates(["道路名称", "时间"]).sort_values(["道路名称", "时间"])
    df["cong"] = (df["拥堵指数"] >= 1.5).astype(int)
    df["weekend"] = (df["时间"].dt.dayofweek >= 5).astype(int)
    df["hour"] = df["时间"].dt.hour
    return df


def build_profile(train):
    g_prior = train.cong.mean()
    road = train.groupby("道路名称").cong.agg(["sum", "size"])
    road_p = (road["sum"] + K_ROAD * g_prior) / (road["size"] + K_ROAD)
    cell = train.groupby(["道路名称", "weekend", "hour"]).cong.agg(["sum", "size"]).reset_index()
    cell["prior"] = cell["道路名称"].map(road_p)
    cell["p"] = (cell["sum"] + K * cell["prior"]) / (cell["size"] + K)
    return road_p, cell[["道路名称", "weekend", "hour", "p", "size"]]


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def ap(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p)
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e) * 100


def pair_target(df, horizon_min):
    """给每条记录配 t+horizon 时刻同一条路的实际状态（±15 分钟内最近的观测）。"""
    left = df[["道路名称", "时间", "cong", "weekend", "拥堵指数"]].copy()
    left["t_target"] = left["时间"] + pd.Timedelta(minutes=horizon_min)
    right = df[["道路名称", "时间", "cong"]].rename(columns={"时间": "t_actual", "cong": "y"})
    out = pd.merge_asof(left.sort_values("t_target"), right.sort_values("t_actual"),
                        left_on="t_target", right_on="t_actual", by="道路名称",
                        tolerance=pd.Timedelta("15min"), direction="nearest")
    return out


def rank_metrics(test, pred_col, y_col, k=6):
    """按每个快照把道路排序，取前 k，算命中率。"""
    hits, recs, n = [], [], 0
    for t, g in test.groupby("时间"):
        g = g.dropna(subset=[pred_col, y_col])
        if len(g) < k or g[y_col].sum() == 0:
            continue
        top = g.nlargest(k, pred_col)
        hits.append(top[y_col].mean())
        recs.append(top[y_col].sum() / g[y_col].sum())
        n += 1
    return {"快照数": n, "precision@%d" % k: round(float(np.mean(hits)), 3),
            "recall@%d" % k: round(float(np.mean(recs)), 3)}


def main():
    df = load()
    train = df[df["时间"] < CUT]
    test = df[df["时间"] >= CUT].copy()
    road_p, profile = build_profile(train)
    print(f"训练 {len(train):,} 条（<{CUT.date()}），测试 {len(test):,} 条，"
          f"道路 {df['道路名称'].nunique()}，拥堵率 {df.cong.mean()*100:.1f}%")

    g_rate = train.cong.mean()
    results = {"meta": {"train": len(train), "test": len(test), "cut": str(CUT.date()),
                        "trainCong": round(float(g_rate), 4),
                        "testCong": round(float(test.cong.mean()), 4),
                        "roads": int(df["道路名称"].nunique()),
                        "note": "无天气维的画像；严格时间切分"}}
    rows = []
    for h, name in ((60, "1 小时"), (30, "30 分钟")):
        pair = pair_target(test, h)
        pair["hour_t"] = (pair["时间"] + pd.Timedelta(minutes=h)).dt.hour
        pair = pair.merge(profile, left_on=["道路名称", "weekend", "hour_t"],
                          right_on=["道路名称", "weekend", "hour"], how="left")
        pair["p_profile"] = pair["p"].fillna(pair["道路名称"].map(road_p))
        pair["p_road"] = pair["道路名称"].map(road_p)
        pair["p_persist"] = pair["cong"]          # 持续法：当前堵→预测堵
        pair["p_const"] = g_rate
        pair = pair.dropna(subset=["y"])
        y = pair["y"].values
        for tag, col in (("画像查表", "p_profile"), ("持续法(当前状态)", "p_persist"),
                         ("道路均值", "p_road"), ("常数(训练拥堵率)", "p_const")):
            p = pair[col].values
            rows.append({"horizon": name, "method": tag, "n": int(len(pair)),
                         "auc": round(auc(y, p), 4), "pr_auc": round(ap(y, p), 4),
                         "brier": round(brier(y, p), 4), "ece_pp": round(ece(y, p), 2)})
        # 热点排序：同一条路在快照里的预测值相同，直接按 p_profile 排
        rm = rank_metrics(pair, "p_profile", "y")
        pm = rank_metrics(pair, "拥堵指数", "y")
        results.setdefault("hotspot", {})[name] = {"画像Top6": rm, "按当前拥堵指数Top6": pm}
        results.setdefault("rows", []).extend([r for r in rows if r["horizon"] == name])
        rows.clear()

    # 新发拥堵：当前畅通 → 1 小时后拥堵；这是“提前布警”真正要抓的
    pair1 = pair_target(test, 60)
    pair1["hour_t"] = (pair1["时间"] + pd.Timedelta(minutes=60)).dt.hour
    pair1 = pair1.merge(profile, left_on=["道路名称", "weekend", "hour_t"],
                        right_on=["道路名称", "weekend", "hour"], how="left")
    pair1["p"] = pair1["p"].fillna(pair1["道路名称"].map(road_p))
    pair1 = pair1.dropna(subset=["y", "p"])
    new = pair1[pair1["cong"] == 0]
    hits, recs, lists = [], [], []
    for t, g2 in pair1.groupby("时间"):
        g2 = g2.dropna(subset=["p", "y"])
        c = g2[g2["cong"] == 0]
        if len(c) < 6 or c["y"].sum() == 0:
            continue
        top = c.nlargest(6, "p")
        hits.append(top["y"].mean())
        recs.append(top["y"].sum() / c["y"].sum())
        lists.append(tuple(sorted(top["道路名称"])))
    results["new_congestion"] = {
        "n": int(len(new)), "base_rate": round(float(new["y"].mean()), 4),
        "auc": round(auc(new["y"].values, new["p"].values), 4),
        "top6_precision": round(float(np.mean(hits)), 3),
        "top6_recall": round(float(np.mean(recs)), 3),
        "snapshots": len(hits),
        "distinct_top6": len(set(lists)),
    }

    # 校准表（1 小时）
    pair = pair_target(test, 60)
    pair["hour_t"] = (pair["时间"] + pd.Timedelta(minutes=60)).dt.hour
    pair = pair.merge(profile, left_on=["道路名称", "weekend", "hour_t"],
                      right_on=["道路名称", "weekend", "hour"], how="left")
    pair["p"] = pair["p"].fillna(pair["道路名称"].map(road_p))
    pair = pair.dropna(subset=["y", "p"])
    bins = pd.cut(pair["p"], [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
    cal = pair.groupby(bins, observed=True).agg(n=("y", "size"), pred=("p", "mean"),
                                                actual=("y", "mean")).reset_index()
    cal = cal.rename(columns={"p": "区间"})
    cal["pred"] = cal["pred"].round(3); cal["actual"] = cal["actual"].round(3)
    cal["区间"] = cal["区间"].astype(str)
    results["calibration_1h"] = cal.to_dict("records")

    # 道路维度：最差/最好的 5 条（样本 ≥ 200）
    def _one(g):
        return pd.Series({"n": len(g),
                          "auc": auc(g.y, g.p) if g.y.nunique() > 1 else np.nan,
                          "cong": g.y.mean()})
    per = pair.groupby("道路名称").apply(_one).dropna()
    per = per[per["n"] >= 200].sort_values("auc")
    results["per_road"] = {"worst": per.head(5).reset_index().round(3).to_dict("records"),
                           "best": per.tail(5).reset_index().round(3).to_dict("records")}

    (OUT / "评测结果.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    # 打印摘要
    print(json.dumps(results["rows"], ensure_ascii=False, indent=1))
    print(json.dumps(results["hotspot"], ensure_ascii=False, indent=1))
    print(json.dumps(results["calibration_1h"], ensure_ascii=False, indent=1))
    print(json.dumps(results["per_road"], ensure_ascii=False, indent=1))

    # 图：分档校准 + 热点命中
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
    c = pd.DataFrame(results["calibration_1h"])
    ax[0].plot([0, 0.8], [0, 0.8], "--", color="#999", lw=1, label="完美校准")
    ax[0].plot(c.pred, c.actual, "o-", color="#C8102E", label="画像预测")
    ax[0].set_xlabel("预测拥堵概率"); ax[0].set_ylabel("实测拥堵率")
    ax[0].set_title("校准：1 小时后"); ax[0].legend(fontsize=8)
    hs = results["hotspot"]["1 小时"]
    labels = ["全部 Top6\n(画像)", "全部 Top6\n(按当前拥堵)", "新发拥堵 Top6\n(画像)"]
    nc = results["new_congestion"]
    prec = [hs["画像Top6"]["precision@6"], hs["按当前拥堵指数Top6"]["precision@6"], nc["top6_precision"]]
    rec = [hs["画像Top6"]["recall@6"], hs["按当前拥堵指数Top6"]["recall@6"], nc["top6_recall"]]
    x = np.arange(3); w = 0.35
    ax[1].bar(x - w/2, prec, w, label="precision@6", color="#1E3A5F")
    ax[1].bar(x + w/2, rec, w, label="recall@6", color="#F59E0B")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels); ax[1].set_ylim(0, 1)
    ax[1].set_title("1 小时后 Top6 命中"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "评测图.png")
    print("已写入", OUT)


if __name__ == "__main__":
    main()
