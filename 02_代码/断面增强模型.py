# ===================== 断面增强模型 · 把每个断面的信息补足 =====================
# 目的：原来只有"时段 / 天气 / 日期 / 车道"4 类输入，86 个断面共用一套规律，
#       模型不知道"这段路平时堵不堵、上一小时什么状态、上下游堵不堵"。
#       本脚本给每个断面补三类信息，并用严格的时间切分验证提升：
#
#   基准 A：时段 + 天气 + 日期类型 + 车道数（等价于原整体规律模型）
#   画像 B：A + 断面身份 + 断面基线（均速/流量/占有率/拥堵率）+ 断面×时段、
#           断面×日期类型、断面×时段×天气的历史拥堵率
#   时序 C：B + 本断面 1/2/3/6/12/24 小时前的速度/流量/占有率/拥堵状态、
#           3/6/12 小时滚动均值、上下游同刻速度与拥堵状态
#
# 为什么 B 里可以放断面身份：
#   演示场景是 86 个固定的线圈断面，预测对象就是这 86 个点，不是一条没见过的新路。
#   这和"用断面编号背下 86 条路"是两回事——B 同时把断面的物理基线（流量、占有率、
#   拥堵率）作为连续特征，断面换一段路也能靠基线迁移，而不是纯查表。
#
# 评估方式：
#   按时间后 20% 做测试集（2018-11 ~ 2020-01 训练，2020-01 ~ 2020-05 测试），
#   断面画像只用训练期数据统计，避免把测试期的均值泄漏进特征。
#   （之前 0.863 的 AUC 是随机切分，相邻小时互相泄漏，不可与这里直接比。）
#
# 输出：
#   02_代码/models/断面增强模型.pkl           B 模型（供演示按断面查表）
#   02_代码/models/断面增强模型_指标.json      A/B/C 对比指标
#   09_警力调度演示/数据/断面画像.json        每断面 × 日期类型 × 天气 × 24 小时的
#                                            流量/车速/占有率/拥堵概率

from pathlib import Path
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             r2_score, roc_auc_score)
from sklearn.multioutput import MultiOutputRegressor

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "01_原始数据" / "波特兰高速_真实数据_多冬季.csv"
OUT_MODEL = Path(__file__).resolve().parent / "models" / "断面增强模型.pkl"
OUT_METRICS = Path(__file__).resolve().parent / "models" / "断面增强模型_指标.json"
OUT_PROFILE = BASE / "09_警力调度演示" / "数据" / "断面画像.json"
ROADS_FILE = BASE / "09_警力调度演示" / "数据" / "路段.json"

MODEL_NAME = os.environ.get("MODEL", "hgb").lower()
CONGESTION_SPEED = 70.0
WEATHERS = ["Clear", "Cloudy", "LightRain", "HeavyRain", "LightSnow", "HeavySnow"]
DAY_TYPES = ["workday", "weekend", "holiday"]
WX_CODE = {w: i for i, w in enumerate(WEATHERS)}
DAY_CODE = {d: i for i, d in enumerate(DAY_TYPES)}
# 网格预测时使用的天气代表值（温度/降水/降雪），与训练分布对齐
WX_NUM = {
    "Clear": (12.0, 0.0, 0.0), "Cloudy": (10.0, 0.0, 0.0),
    "LightRain": (8.0, 0.5, 0.0), "HeavyRain": (7.0, 3.0, 0.0),
    "LightSnow": (0.0, 0.3, 0.3), "HeavySnow": (-2.0, 0.0, 1.0),
}
RANDOM_STATE = 42


def weather_level(r):
    """按强度分 6 级：降水 1.5 mm/h、降雪 0.5 cm/h 为界。"""
    if r.snow_cm >= 0.5:
        return "HeavySnow"
    if r.snow_cm > 0:
        return "LightSnow"
    if r.precip_mm >= 1.5:
        return "HeavyRain"
    if r.precip_mm > 0.01:
        return "LightRain"
    if r.weather == "Cloudy":
        return "Cloudy"
    return "Clear"


def load():
    df = pd.read_csv(DATA, parse_dates=["timestamp"])
    df = df.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    df["cong"] = (df.avg_speed_kmh < CONGESTION_SPEED).astype(int)
    df["fpl"] = df.flow_veh_hour / df.lane_count          # 每车道流量
    df["day_type"] = np.where(df.is_holiday == 1, "holiday",
                              np.where(df.is_weekend == 1, "weekend", "workday"))
    df["wx"] = df.apply(weather_level, axis=1)
    df["month"] = df.timestamp.dt.month
    df["dow"] = df.timestamp.dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df.hour_of_day / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour_of_day / 24)
    df["wx_code"] = df.wx.map(WX_CODE).astype("int8")
    df["day_type_code"] = df.day_type.map(DAY_CODE).astype("int8")
    df["station_code"] = df.station_id.rank(method="dense").astype("int16") - 1
    df["freeway_code"] = df.freeway.astype("category").cat.codes.astype("int8")
    df["direction_code"] = df.direction.astype("category").cat.codes.astype("int8")
    return df


# ---------- 断面画像（只用训练期统计） ----------

def add_station_profile(df, train):
    """把训练期的断面基线拼到全表上。测试期只用训练期的统计量，避免泄漏。"""
    g = train.groupby("station_id")
    prof = pd.DataFrame({
        "st_speed": g.avg_speed_kmh.mean(),
        "st_speed_std": g.avg_speed_kmh.std(),
        "st_fpl": g.fpl.mean(),
        "st_occ": g.occupancy_pct.mean(),
        "st_cong": g.cong.mean(),
        "st_flow": g.flow_veh_hour.mean(),
        "st_lanes": g.lane_count.mean(),
    })
    df = df.merge(prof, left_on="station_id", right_index=True, how="left")

    sh = train.groupby(["station_id", "hour_of_day"]).agg(
        st_hour_cong=("cong", "mean"), st_hour_speed=("avg_speed_kmh", "mean"),
        st_hour_fpl=("fpl", "mean"), st_hour_occ=("occupancy_pct", "mean"),
        st_hour_n=("cong", "size"))
    df = df.merge(sh.reset_index(), on=["station_id", "hour_of_day"], how="left")

    sd = train.groupby(["station_id", "day_type"]).cong.mean().rename("st_dt_cong").reset_index()
    df = df.merge(sd, on=["station_id", "day_type"], how="left")

    # 断面×时段×天气单独统计太稀疏：向"断面×时段"收缩，样本越少越靠基线
    shw = train.groupby(["station_id", "hour_of_day", "wx"]).cong.agg(["mean", "size"])
    shw = shw.reset_index().rename(columns={"mean": "p", "size": "n"})
    shw = shw.merge(sh.reset_index()[["station_id", "hour_of_day", "st_hour_cong"]],
                    on=["station_id", "hour_of_day"], how="left")
    k = 30.0
    shw["st_hour_wx_cong"] = ((shw.n * shw.p + k * shw.st_hour_cong) / (shw.n + k)).clip(0, 1)
    df = df.merge(shw[["station_id", "hour_of_day", "wx", "st_hour_wx_cong"]],
                  on=["station_id", "hour_of_day", "wx"], how="left")
    df["st_hour_wx_cong"] = df.st_hour_wx_cong.fillna(df.st_hour_cong)
    return df


# ---------- 时序与上下游 ----------

def _add_from_pivot(df, series, name):
    """把以 (timestamp, station_id) 为索引的序列对齐回原表。"""
    s = series.rename(name).sort_index()
    mi = pd.MultiIndex.from_arrays([df["timestamp"].values, df["station_id"].values])
    df[name] = s.reindex(mi).to_numpy()


def add_temporal(df):
    """按整点时间轴平移，遇到缺测就是 NaN，不会把几天前的值当成"上一小时"。"""
    cols = {"avg_speed_kmh": "speed", "flow_veh_hour": "flow",
            "occupancy_pct": "occ", "cong": "cong"}
    for col, short in cols.items():
        piv = df.pivot(index="timestamp", columns="station_id", values=col).sort_index()
        full = pd.date_range(piv.index.min(), piv.index.max(), freq="h")
        piv = piv.reindex(full)
        for lag in (1, 2, 3, 6, 12, 24):
            _add_from_pivot(df, piv.shift(lag).stack(), f"{short}_lag{lag}")
        for win in (3, 6, 12):
            _add_from_pivot(df, piv.rolling(win, min_periods=max(2, win // 2)).mean()
                            .shift(1).stack(), f"{short}_roll{win}")
        if short == "speed":
            _add_from_pivot(df, piv.rolling(6, min_periods=3).std().shift(1).stack(),
                            "speed_roll6_std")
            df["speed_roll6_std"] = df["speed_roll6_std"].fillna(0)

    df["speed_delta1"] = df.avg_speed_kmh - df.speed_lag1

    # 上下游：同一 freeway + direction 内按 station_id 排序，取前/后一站
    groups = df[["station_id", "freeway", "direction"]].drop_duplicates()
    groups = groups.sort_values(["freeway", "direction", "station_id"])
    prev_map, next_map = {}, {}
    for _, g in groups.groupby(["freeway", "direction"]):
        ids = g.station_id.tolist()
        for i, sid in enumerate(ids):
            if i > 0:
                prev_map[sid] = ids[i - 1]
            if i < len(ids) - 1:
                next_map[sid] = ids[i + 1]
    df["prev_id"] = df.station_id.map(prev_map).astype("Int64")
    df["next_id"] = df.station_id.map(next_map).astype("Int64")

    base = df[["station_id", "timestamp", "avg_speed_kmh", "flow_veh_hour", "cong"]]
    for key, name in (("prev_id", "up"), ("next_id", "down")):
        nb = base.rename(columns={"station_id": key, "avg_speed_kmh": f"{name}_speed",
                                  "flow_veh_hour": f"{name}_flow", "cong": f"{name}_cong"})
        nb[key] = nb[key].astype("Int64")
        df = df.merge(nb, on=[key, "timestamp"], how="left")
    df["up_speed_minus_own"] = df.up_speed - df.avg_speed_kmh
    df["down_speed_minus_own"] = df.down_speed - df.avg_speed_kmh
    df["updown_cong"] = df.up_cong.fillna(0) + df.down_cong.fillna(0)

    # 未来 1 小时的车速和拥堵状态（下一个实际观测）。
    # 时序特征再强也只能用"此刻及以前"的数据，未来标签只用于评估，不进特征。
    for col, name in (("avg_speed_kmh", "speed_next1"), ("cong", "cong_next1")):
        piv = df.pivot(index="timestamp", columns="station_id", values=col).sort_index()
        full = pd.date_range(piv.index.min(), piv.index.max(), freq="h")
        _add_from_pivot(df, piv.reindex(full).shift(-1).stack(), name)
    return df


# ---------- 特征清单 ----------

BASE_FEATS = ["hour_of_day", "hour_sin", "hour_cos", "is_weekend", "is_holiday",
              "lane_count", "temp_c", "precip_mm", "snow_cm", "month", "dow"]
CAT_FEATS = ["wx_code", "day_type_code"]
PROFILE_FEATS = ["station_code", "freeway_code", "direction_code",
                 "st_speed", "st_speed_std", "st_fpl", "st_occ", "st_cong", "st_flow",
                 "st_hour_cong", "st_hour_speed", "st_hour_fpl", "st_hour_occ",
                 "st_dt_cong", "st_hour_wx_cong"]
CAT_PROFILE = CAT_FEATS + ["station_code", "freeway_code", "direction_code"]
TEMPORAL_FEATS = ([f"{s}_lag{l}" for s in ("speed", "flow", "occ", "cong")
                   for l in (1, 2, 3, 6, 12, 24)]
                  + [f"{s}_roll{w}" for s in ("speed", "flow", "occ", "cong") for w in (3, 6, 12)]
                  + ["speed_roll6_std", "speed_delta1"]
                  + ["up_speed", "up_flow", "up_cong", "down_speed", "down_flow", "down_cong",
                     "up_speed_minus_own", "down_speed_minus_own", "updown_cong"])
CAT_TEMPORAL = CAT_PROFILE


def fit_clf(df, feats, cats, name, target="cong"):
    t0 = time.time()
    if MODEL_NAME == "rf":
        clf = RandomForestClassifier(
            n_estimators=140, max_depth=18, min_samples_leaf=12,
            max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE)
    else:
        cat_mask = [f in cats for f in feats]
        clf = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
            n_iter_no_change=25, random_state=RANDOM_STATE,
            categorical_features=cat_mask)
    clf.fit(df[feats], df[target])
    detail = f"树 {clf.n_estimators}" if MODEL_NAME == "rf" else f"迭代 {clf.n_iter_}"
    print(f"  {name} 训练完成 {time.time() - t0:.0f}s，{detail}")
    return clf


def fit_reg(df, feats, cats, target, name):
    t0 = time.time()
    if MODEL_NAME == "rf":
        reg = RandomForestRegressor(
            n_estimators=140, max_depth=18, min_samples_leaf=15,
            max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE)
    else:
        cat_mask = [f in cats for f in feats]
        base = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.07, max_leaf_nodes=63, min_samples_leaf=30,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
            n_iter_no_change=20, random_state=RANDOM_STATE,
            categorical_features=cat_mask)
        reg = base if isinstance(target, str) else MultiOutputRegressor(base)
    reg.fit(df[feats], df[target])
    if MODEL_NAME == "rf":
        detail = f"树 {reg.n_estimators}"
    else:
        iters = getattr(reg, "n_iter_", None)
        if iters is None and hasattr(reg, "estimators_"):
            iters = [getattr(e, "n_iter_", 0) for e in reg.estimators_]
        detail = f"迭代 {iters}"
    print(f"  {name} 训练完成 {time.time() - t0:.0f}s，{detail}")
    return reg


def evaluate(y, prob):
    pred = prob >= 0.5
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "prAuc": round(float(average_precision_score(y, prob)), 4),
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "precision": round(prec, 3), "recall": round(rec, 3),
        "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
    }


def main():
    print("读取数据…")
    base = load()
    df = base
    # 跨年同季回测：2018-11 ~ 2019-04 训练，2019-11 ~ 2020-01 测试。
    # 不用简单按 80% 时间切，是因为 2020 年 3~4 月是疫情期，流量和拥堵率骤降，
    # 那属于分布外冲击，会把"特征有没有用"淹没在口径变化里。
    TRAIN_END = pd.Timestamp("2019-11-01")
    TEST_START, TEST_END = TRAIN_END, pd.Timestamp("2020-02-01")
    tr = df[df.timestamp < TRAIN_END].copy()
    te = df[(df.timestamp >= TEST_START) & (df.timestamp < TEST_END)].copy()
    print(f"样本 {len(df):,}｜断面 {df.station_id.nunique()}｜训练 {len(tr):,}｜测试 {len(te):,}"
          f"｜训练期 {tr.timestamp.min():%Y-%m}~{tr.timestamp.max():%Y-%m}"
          f"｜测试期 {te.timestamp.min():%Y-%m}~{te.timestamp.max():%Y-%m}"
          f"｜拥堵率 训练 {tr.cong.mean():.1%} 测试 {te.cong.mean():.1%}")

    print("构造断面画像与时序特征…")
    df = add_station_profile(df, tr)
    df = add_temporal(df)
    tr = df[df.timestamp < TRAIN_END].copy()
    te = df[(df.timestamp >= TEST_START) & (df.timestamp < TEST_END)].copy()

    results, models = {}, {}
    specs = [("A 基准", BASE_FEATS, CAT_FEATS),
             ("B 断面画像", BASE_FEATS + PROFILE_FEATS, CAT_PROFILE),
             ("C 时序邻站", BASE_FEATS + PROFILE_FEATS + TEMPORAL_FEATS, CAT_TEMPORAL)]
    for name, feats, cats in specs:
        # 1) 当前状态识别（nowcast）：用同一小时及以前的数据判断此刻是否拥堵
        clf = fit_clf(tr, feats, cats, f"{name} 当前状态分类", target="cong")
        prob = clf.predict_proba(te[feats])[:, 1]
        m = evaluate(te.cong.values, prob)
        # 2) 未来 1 小时预测（真·预测）：特征只到此刻，标签是下一小时是否拥堵
        trf = tr[tr.cong_next1.notna()]
        tef = te[te.cong_next1.notna()]
        clf_next = fit_clf(trf, feats, cats, f"{name} 未来1h分类", target="cong_next1")
        prob_next = clf_next.predict_proba(tef[feats])[:, 1]
        mf = evaluate(tef.cong_next1.values.astype(int), prob_next)
        results[name] = {"congestion": m, "forecast": mf, "features": len(feats)}
        models[name] = clf
        models[name + "|next"] = clf_next
        print(f"  {name}: 当前 AUC={m['auc']:.4f} PR-AUC={m['prAuc']:.4f} "
              f"Brier={m['brier']:.4f} F1={m['f1']:.3f}")
        print(f"  {name}: 未来1h AUC={mf['auc']:.4f} PR-AUC={mf['prAuc']:.4f} "
              f"Brier={mf['brier']:.4f} F1={mf['f1']:.3f}")

        reg = fit_reg(tr, feats, cats, ["avg_speed_kmh", "fpl", "occupancy_pct"],
                      f"{name} 车速回归")
        pred = reg.predict(te[feats])[:, 0]
        rm = {"speedR2": round(float(r2_score(te.avg_speed_kmh, pred)), 4),
              "speedMAE": round(float(mean_absolute_error(te.avg_speed_kmh, pred)), 3)}
        # 未来 1 小时车速（只用已有特征预测下一观测）
        mask = te.speed_next1.notna()
        pred_next = reg.predict(te.loc[mask, feats])[:, 0]
        rm["speedNextR2"] = round(float(r2_score(te.loc[mask, "speed_next1"], pred_next)), 4)
        rm["speedNextMAE"] = round(float(mean_absolute_error(te.loc[mask, "speed_next1"], pred_next)), 3)
        results[name]["speed"] = rm
        models[name + "|reg"] = reg
        print(f"  {name}: 车速 R²={rm['speedR2']:.3f} MAE={rm['speedMAE']:.2f}｜"
              f"未来1h R²={rm['speedNextR2']:.3f} MAE={rm['speedNextMAE']:.2f}")

    # 逐断面 AUC：用未来 1 小时预测来算，看提升是不是只靠几个大断面拉起来的
    best = models["C 时序邻站|next"]
    tef = te[te.cong_next1.notna()].copy()
    tef["prob"] = best.predict_proba(
        tef[BASE_FEATS + PROFILE_FEATS + TEMPORAL_FEATS])[:, 1]
    per_station = {}
    for sid, g in tef.groupby("station_id"):
        if g.cong_next1.nunique() < 2 or len(g) < 200:
            continue
        per_station[str(sid)] = round(float(roc_auc_score(g.cong_next1, g.prob)), 4)
    arr = np.array(list(per_station.values()))
    print(f"\n逐断面 AUC：中位数 {np.median(arr):.3f}｜最低 {arr.min():.3f}｜"
          f"低于 0.80 的断面 {(arr < 0.8).sum()} 个")
    results["C 时序邻站"]["perStation"] = {
        "median": round(float(np.median(arr)), 4), "min": round(float(arr.min()), 4),
        "below080": int((arr < 0.8).sum()), "detail": per_station}

    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    model_desc = ("随机森林：断面身份 + 断面基线 + 断面×时段 + 断面×时段×天气"
                  if MODEL_NAME == "rf"
                  else "HistGradientBoosting：断面身份 + 断面基线 + 断面×时段 + 断面×时段×天气")
    OUT_METRICS.write_text(json.dumps({
        "model": MODEL_NAME, "modelDesc": model_desc,
        "split": {"type": "跨年同季时间切分", "trainEnd": str(TRAIN_END),
                  "testStart": str(TEST_START), "testEnd": str(TEST_END),
                  "train": len(tr), "test": len(te), "threshold": CONGESTION_SPEED},
        "metrics": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n指标已写入 {OUT_METRICS}")

    # 生产画像只用正常交通月份（剔除 2020-02 起的疫情期），用未经画像加工的原始表
    prod = base[base.timestamp < pd.Timestamp("2020-02-01")]
    export_profiles(prod, results)


# ---------- 导出演示用断面画像 ----------

def map_roads_to_stations(df):
    """路段.json 的顺序 = I-5 北向 → I-5 南向 → I-84 东向，组内 station_id 升序。
    用车道数做一次校验，防止以后数据换序时默默错位。"""
    roads = json.loads(ROADS_FILE.read_text(encoding="utf-8"))
    order = [("干线一", "I-5", "北向"), ("干线一", "I-5", "南向"), ("干线二", "I-84", "东向")]
    segs = {}
    for (fw, dr), g in df.groupby(["freeway", "direction"]):
        segs[(fw, dr)] = sorted(int(x) for x in g.station_id.unique())
    mapping, used = {}, {line: 0 for line in ("干线一", "干线二")}
    for line, fw, dr in order:
        seg = segs[(fw, dr)]
        line_roads = [r for r in roads if r["line"] == line]
        start = used[line]
        chunk = line_roads[start:start + len(seg)]
        if len(chunk) != len(seg):
            raise RuntimeError(f"{line} 剩余路段数不足：{len(chunk)} < {len(seg)}")
        for r, sid in zip(chunk, seg):
            mapping[r["idx"]] = sid
        used[line] += len(seg)
    # 校验
    for r in roads:
        sid = mapping.get(r["idx"])
        lanes = int(df[df.station_id == sid].lane_count.iloc[0]) if sid else None
        if lanes != r["lanes"]:
            raise RuntimeError(f"{r['sid']} 车道数不匹配：路段 {r['lanes']} 数据 {lanes}")
    return roads, mapping


def export_profiles(df, results):
    roads, mapping = map_roads_to_stations(df)
    feats = BASE_FEATS + PROFILE_FEATS
    print("\n用全部正常月份重训 B 模型（生产用，断面画像也只取这些月份）…")
    df = add_station_profile(df, df)
    clf = fit_clf(df, feats, CAT_PROFILE, "生产画像分类")
    reg = fit_reg(df, feats, CAT_PROFILE, ["avg_speed_kmh", "fpl", "occupancy_pct"],
                  "生产画像回归")

    # 全量统计用于生产导出（评估阶段已用训练期统计，不受这里影响）
    g = df.groupby("station_id")
    prof = pd.DataFrame({
        "st_speed": g.avg_speed_kmh.mean(), "st_speed_std": g.avg_speed_kmh.std(),
        "st_fpl": g.fpl.mean(), "st_occ": g.occupancy_pct.mean(),
        "st_cong": g.cong.mean(), "st_flow": g.flow_veh_hour.mean(),
        "st_lanes": g.lane_count.mean(),
    })
    sh = df.groupby(["station_id", "hour_of_day"]).agg(
        st_hour_cong=("cong", "mean"), st_hour_speed=("avg_speed_kmh", "mean"),
        st_hour_fpl=("fpl", "mean"), st_hour_occ=("occupancy_pct", "mean"),
        st_hour_n=("cong", "size")).reset_index()
    sd = df.groupby(["station_id", "day_type"]).cong.mean().rename("st_dt_cong").reset_index()
    shw = df.groupby(["station_id", "hour_of_day", "wx"]).cong.agg(["mean", "size"])
    shw = shw.reset_index().rename(columns={"mean": "p", "size": "n"})
    shw = shw.merge(sh[["station_id", "hour_of_day", "st_hour_cong"]],
                    on=["station_id", "hour_of_day"], how="left")
    k = 30.0
    shw["st_hour_wx_cong"] = ((shw.n * shw.p + k * shw.st_hour_cong) / (shw.n + k)).clip(0, 1)

    lane_by_station = df.groupby("station_id").lane_count.first()
    fw_code = df.groupby("station_id").freeway_code.first()
    dr_code = df.groupby("station_id").direction_code.first()
    code_of_station = df.groupby("station_id").station_code.first()

    sd_map = {(int(a), b): float(v) for a, b, v in zip(sd.station_id, sd.day_type, sd.st_dt_cong)}
    rows = []
    for sid in sorted(df.station_id.unique()):
        for dt in DAY_TYPES:
            for hour in range(24):
                for wx in WEATHERS:
                    sh_row = sh[(sh.station_id == sid) & (sh.hour_of_day == hour)].iloc[0]
                    shw_row = shw[(shw.station_id == sid) & (shw.hour_of_day == hour)
                                  & (shw.wx == wx)]
                    wx_cong = float(shw_row.st_hour_wx_cong.iloc[0]) if len(shw_row) else sh_row.st_hour_cong
                    temp, precip, snow = WX_NUM[wx]
                    rows.append({
                        "station_id": int(sid), "day_type": dt, "hour_of_day": hour, "wx": wx,
                        "hour_sin": np.sin(2 * np.pi * hour / 24),
                        "hour_cos": np.cos(2 * np.pi * hour / 24),
                        "is_weekend": int(dt == "weekend"), "is_holiday": int(dt == "holiday"),
                        "lane_count": int(lane_by_station[sid]), "temp_c": temp,
                        "precip_mm": precip, "snow_cm": snow, "month": 11,
                        "dow": 2 if dt == "workday" else (5 if dt == "weekend" else 3),
                        "wx_code": WX_CODE[wx], "day_type_code": DAY_CODE[dt],
                        "station_code": int(code_of_station[sid]),
                        "freeway_code": int(fw_code[sid]), "direction_code": int(dr_code[sid]),
                        "st_speed": float(prof.st_speed[sid]),
                        "st_speed_std": float(prof.st_speed_std[sid]),
                        "st_fpl": float(prof.st_fpl[sid]), "st_occ": float(prof.st_occ[sid]),
                        "st_cong": float(prof.st_cong[sid]), "st_flow": float(prof.st_flow[sid]),
                        "st_hour_cong": float(sh_row.st_hour_cong),
                        "st_hour_speed": float(sh_row.st_hour_speed),
                        "st_hour_fpl": float(sh_row.st_hour_fpl),
                        "st_hour_occ": float(sh_row.st_hour_occ),
                        "st_dt_cong": sd_map.get((int(sid), dt), float(prof.st_cong[sid])),
                        "st_hour_wx_cong": wx_cong,
                    })
    grid = pd.DataFrame(rows)
    grid["prob"] = clf.predict_proba(grid[feats])[:, 1] * 100
    reg_pred = reg.predict(grid[feats])
    grid["speed"], grid["fpl"], grid["occ"] = reg_pred[:, 0], reg_pred[:, 1], reg_pred[:, 2]
    grid["speed"] = grid.speed.clip(5, 130)
    grid["fpl"] = grid.fpl.clip(0, 2500)
    grid["occ"] = grid.occ.clip(0, 95)

    stations = {}
    for r in roads:
        sid = mapping[r["idx"]]
        sub = grid[grid.station_id == sid]
        block = {}
        for dt in DAY_TYPES:
            per_wx = {}
            for wx in WEATHERS:
                s = sub[(sub.day_type == dt) & (sub.wx == wx)].sort_values("hour_of_day")
                per_wx[wx] = [[int(round(f)), round(sp, 1), round(oc, 1), round(pr, 1)]
                              for f, sp, oc, pr in zip(s.fpl, s.speed, s.occ, s.prob)]
            block[dt] = per_wx
        work = sub[sub.day_type == "workday"]
        hourly = [round(float(work[work.hour_of_day == h].prob.mean()), 1) for h in range(24)]
        clear = work[work.wx == "Clear"].sort_values("hour_of_day")
        snow = work[work.wx == "HeavySnow"].sort_values("hour_of_day")
        peak = int(np.argmax(hourly))
        stations[r["sid"]] = {
            "station_id": sid,
            "baseSpeed": round(float(prof.st_speed[sid]), 1),
            "baseFlow": int(round(prof.st_flow[sid])),
            "baseOcc": round(float(prof.st_occ[sid]), 1),
            "congRate": round(float(prof.st_cong[sid]) * 100, 1),
            "peakHour": peak,
            "hourly": hourly,
            "wxSensitivity": round(float(snow.prob.mean() - clear.prob.mean()), 1),
            "grid": block,
        }

    # 从 路段.json 的旧 hourly 看：新画像对同一断面的平均概率是否同量级
    old = {r["sid"]: sum(r["hourly"]) / 24 * 100 for r in roads}
    new = {sid: sum(v["hourly"]) / 24 for sid, v in stations.items()}
    diffs = [abs(new[s] - old[s]) for s in old]
    model_desc = ("随机森林：断面身份 + 断面基线 + 断面×时段 + 断面×时段×天气"
                  if MODEL_NAME == "rf"
                  else "HistGradientBoosting：断面身份 + 断面基线 + 断面×时段 + 断面×时段×天气")
    meta = {
        "source": "断面检测线圈 + 逐小时气象（2018-11 ~ 2020-05）",
        "model": model_desc, "modelKey": MODEL_NAME,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "weathers": WEATHERS, "dayTypes": DAY_TYPES,
        "metrics": results,
        "hourlyDiffToLegacy": round(float(np.mean(diffs)), 2),
        "stationCount": len(stations),
    }
    OUT_PROFILE.write_text(json.dumps({"meta": meta, "stations": stations},
                                      ensure_ascii=False, separators=(",", ":")),
                           encoding="utf-8")
    print(f"断面画像已导出：{OUT_PROFILE}（{OUT_PROFILE.stat().st_size // 1024} KB，"
          f"与旧 hourly 平均差 {meta['hourlyDiffToLegacy']:.1f} 个百分点）")

    joblib.dump({"clf": clf, "reg": reg, "features": feats, "dayTypes": DAY_TYPES,
                 "weathers": WEATHERS}, OUT_MODEL)
    print(f"B 模型已保存：{OUT_MODEL}")


if __name__ == "__main__":
    main()
