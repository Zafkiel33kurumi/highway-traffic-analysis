# ===================== 画像查表 vs 随机森林：换模型能不能更好 =====================
# 同一个严格时间切分（训练 <2026-10-26，测试 10-26~11-10），同一个标签（t+1h 是否拥堵）。
# 三组输入：
#   A 画像查表：道路 × 周末 × 小时 → 历史拥堵率（线上 8766 的做法）
#   B 随机森林·同信息：只给 [道路, 周末, 小时] —— 信息量与 A 完全相同
#   C 随机森林·加现状：再加 [当前拥堵指数, 当前速度, 距上一条观测的分钟数, 上月/星期]
# 目的：分清"换模型"和"加信息"各自贡献多少。
#
# 用法：python3 02_代码/评测_画像vs随机森林.py

from pathlib import Path
import glob
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "12_潍坊路况" / "01_原始数据"
OUT = Path(__file__).resolve().parent / "评测_预测层"
CUT = pd.Timestamp("2026-10-26")
H = 60
RS = 42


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
    # 同一条路的上一条观测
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
    return c[["道路名称", "weekend", "hour", "p"]], rp, g


def evals(y, p):
    y = np.asarray(y); p = np.asarray(p)
    idx = np.clip((p * 10).astype(int), 0, 9)
    ece = sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
              for b in range(10) if (idx == b).sum()) * 100
    return {"auc": round(float(roc_auc_score(y, p)), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4),
            "ece_pp": round(float(ece), 2)}


def topk(pair_df, col, k=6, only_clear=False):
    hits, recs = [], []
    for t, g in pair_df.groupby("时间"):
        g = g.dropna(subset=[col, "y"])
        if only_clear:
            g = g[g["cong"] == 0]
        if len(g) < k or g["y"].sum() == 0:
            continue
        top = g.nlargest(k, col)
        hits.append(top["y"].mean()); recs.append(top["y"].sum() / g["y"].sum())
    return {"precision": round(float(np.mean(hits)), 3), "recall": round(float(np.mean(recs)), 3),
            "snapshots": len(hits)}


def main():
    df = load()
    train = df[df["时间"] < CUT]
    test = df[df["时间"] >= CUT]
    prof, road_p, g = profile(train)

    tr = pair(train); te = pair(test)
    te["hour_t"] = te["t_target"].dt.hour
    prof2 = prof.rename(columns={"hour": "hour_p"})
    te = te.merge(prof2, left_on=["道路名称", "weekend", "hour_t"],
                  right_on=["道路名称", "weekend", "hour_p"], how="left")
    te["p_lookup"] = te["p"].fillna(te["道路名称"].map(road_p))

    FEAT_SAME = ["road_code", "weekend", "hour"]
    FEAT_STATE = FEAT_SAME + ["month", "dow", "拥堵指数", "平均速度", "prev_idx", "prev_speed", "gap_min"]

    res = {}
    res["A 画像查表"] = evals(te.y, te.p_lookup)

    m1 = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
    m1.fit(tr[FEAT_SAME], tr.y)
    te["p_rf_same"] = m1.predict_proba(te[FEAT_SAME])[:, 1]
    res["B RF·同信息"] = evals(te.y, te.p_rf_same)

    tr2 = tr.dropna(subset=["prev_idx"])
    te2 = te.dropna(subset=["prev_idx"])
    m2 = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=RS)
    m2.fit(tr2[FEAT_STATE], tr2.y)
    te2 = te2.copy()
    te2["p_rf_state"] = m2.predict_proba(te2[FEAT_STATE])[:, 1]
    res["C RF·加现状"] = evals(te2.y, te2.p_rf_state)

    # Top6：全部 / 新发拥堵
    for tag, sub, col in (("B RF·同信息", te, "p_rf_same"), ("C RF·加现状", te2, "p_rf_state")):
        res[tag + "·Top6"] = topk(sub, col)
        res[tag + "·新发Top6"] = topk(sub, col, only_clear=True)
    res["A 画像·Top6"] = topk(te, "p_lookup")
    res["A 画像·新发Top6"] = topk(te, "p_lookup", only_clear=True)

    print(json.dumps(res, ensure_ascii=False, indent=1))
    (OUT / "画像vs随机森林.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
