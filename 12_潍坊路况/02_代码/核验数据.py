# ===================== 核验潍坊历史路况数据 =====================
# 输入：12_潍坊路况/01_原始数据/*.csv（下载脚本产出）
# 输出：03_清洗数据/潍坊路况_清洗.csv(.gz)、数据核验.json、控制台摘要
#
# 用法：python3 12_潍坊路况/02_代码/核验数据.py

from pathlib import Path
import glob
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "01_原始数据"
CLEAN = ROOT / "03_清洗数据"
META = RAW / "文件清单.json"

COLS = ["道路名称", "拥堵指数", "平均速度", "时间"]


def read_csv(path):
    for enc in ("gbk", "gb18030", "utf-8-sig"):
        try:
            df = pd.read_csv(path, encoding=enc, dtype=str)
            if len(df.columns) == 4:
                df.columns = COLS
                return df, enc
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"无法解码 {path}")


def main():
    manifest = {x["fileName"]: x for x in json.loads(META.read_text(encoding="utf-8"))}
    files = sorted(glob.glob(str(RAW / "*.csv")))
    print(f"发现 {len(files)} 个 CSV")

    frames = []
    file_rows = []
    for f in files:
        df, enc = read_csv(f)
        name = Path(f).name
        snap = manifest.get(name, {}).get("snapshot", "")
        df["来源文件"] = name
        df["快照时间"] = snap
        frames.append(df)
        file_rows.append({"file": name, "encoding": enc, "rows": len(df),
                          "snapshot": snap,
                          "timeMin": df["时间"].min(), "timeMax": df["时间"].max()})
        print(f"{name}: {len(df):,} 行，编码 {enc}，时间 {df['时间'].min()} ~ {df['时间'].max()}")

    df = pd.concat(frames, ignore_index=True)
    raw_rows = len(df)
    print(f"\n合并原始行数：{raw_rows:,}")

    # 清洗
    df["道路名称"] = df["道路名称"].astype(str).str.strip().str.strip('"')
    df["拥堵指数"] = pd.to_numeric(df["拥堵指数"], errors="coerce")
    df["平均速度"] = pd.to_numeric(df["平均速度"], errors="coerce")
    df["时间"] = pd.to_datetime(df["时间"], errors="coerce")

    invalid_time = int(df["时间"].isna().sum())
    invalid_index = int(df["拥堵指数"].isna().sum())
    invalid_speed = int(df["平均速度"].isna().sum())
    df = df.dropna(subset=["时间", "道路名称"])

    # 多份快照会重叠：同一道路同一时间只保留最新快照
    df["快照时间"] = pd.to_datetime(df["快照时间"], errors="coerce")
    df = df.sort_values(["快照时间"]).drop_duplicates(["道路名称", "时间"], keep="last")

    # 去掉明显异常值（指数 0~10，速度 0~150）
    bad_index = int(((df["拥堵指数"] <= 0) | (df["拥堵指数"] > 10)).sum())
    bad_speed = int(((df["平均速度"] <= 0) | (df["平均速度"] > 150)).sum())
    df.loc[(df["拥堵指数"] <= 0) | (df["拥堵指数"] > 10), "拥堵指数"] = np.nan
    df.loc[(df["平均速度"] <= 0) | (df["平均速度"] > 150), "平均速度"] = np.nan

    # 时间粒度：同一道路相邻记录间隔的中位数
    gaps = (df.sort_values(["道路名称", "时间"])
              .groupby("道路名称")["时间"].diff().dt.total_seconds().dropna())
    gap_mode = gaps.mode()
    median_gap = float(gaps.median()) if len(gaps) else np.nan

    roads = df["道路名称"].nunique()
    days = (df["时间"].max() - df["时间"].min()).total_seconds() / 86400
    per_road = df.groupby("道路名称").agg(
        n=("拥堵指数", "size"),
        meanIndex=("拥堵指数", "mean"),
        p95Index=("拥堵指数", lambda s: s.quantile(0.95)),
        meanSpeed=("平均速度", "mean"),
        first=("时间", "min"), last=("时间", "max"),
    ).reset_index()
    per_road["spanDays"] = (per_road["last"] - per_road["first"]).dt.total_seconds() / 86400
    per_road["日均记录"] = (per_road["n"] / per_road["spanDays"].clip(lower=1)).round(1)
    per_road["覆盖率"] = (per_road["n"] / per_road["n"].max()).round(3)
    per_road["等级"] = pd.cut(per_road["n"], [0, 100, 1000, 10000, np.inf],
                              labels=["稀疏", "一般", "较完整", "完整"])
    per_road = per_road.sort_values("meanIndex", ascending=False)

    # 只有样本足够的道路才参与"常堵排名"，避免 5 条记录的小路拉高均值
    top10 = per_road[per_road["n"] >= 500].head(10).copy()
    top10["meanIndex"] = top10["meanIndex"].round(3)
    top10["p95Index"] = top10["p95Index"].round(3)
    top10["meanSpeed"] = top10["meanSpeed"].round(1)
    top10["spanDays"] = top10["spanDays"].round(1)

    daily = df.groupby(df["时间"].dt.date).agg(
        rows=("拥堵指数", "size"), roads=("道路名称", "nunique"))
    all_days = pd.date_range(df["时间"].min().normalize(),
                             df["时间"].max().normalize(), freq="D").date
    missing_days = [str(d) for d in all_days if d not in set(daily.index)]
    daily.index = [str(d) for d in daily.index]

    df["是否高速"] = df["道路名称"].str.contains("高速|高架")
    tier = df.groupby("是否高速").agg(
        n=("拥堵指数", "size"), roads=("道路名称", "nunique"),
        meanIndex=("拥堵指数", "mean"),
        p95Index=("拥堵指数", lambda s: s.quantile(0.95)),
        meanSpeed=("平均速度", "mean"))
    tier.index = ["城市道路" if not k else "高速/高架" for k in tier.index]
    tier = tier.round(3).reset_index().rename(columns={"index": "类型"})

    hourly = df.assign(hour=df["时间"].dt.hour).groupby("hour")["拥堵指数"].mean().round(3)
    weekday = df.assign(dow=df["时间"].dt.dayofweek).groupby("dow")["拥堵指数"].mean().round(3)
    peak_hour = int(hourly.idxmax())
    by_speed = df[["拥堵指数", "平均速度"]].dropna()
    corr = float(by_speed["拥堵指数"].corr(by_speed["平均速度"])) if len(by_speed) else np.nan

    result = {
        "来源": "山东公共数据开放网 · 潍坊市交通局 · 历史交通路况信息",
        "catalog": "https://data.sd.gov.cn/portal/catalog/1019d73a27254a04933223e0f9039d9c",
        "原始行数": int(raw_rows),
        "去重后行数": int(len(df)),
        "道路数": int(roads),
        "时间范围": [str(df["时间"].min()), str(df["时间"].max())],
        "日历跨度天数": round(float(days), 1),
        "有数据天数": int(len(daily)),
        "缺失日期": missing_days,
        "时间粒度_中位秒": median_gap,
        "时间粒度_众数秒": float(gap_mode.iloc[0]) if len(gap_mode) else None,
        "缺失": {"时间": invalid_time, "拥堵指数": invalid_index, "平均速度": invalid_speed},
        "异常值": {"指数越界": bad_index, "速度越界": bad_speed},
        "拥堵指数": {
            "均值": round(float(df["拥堵指数"].mean()), 3),
            "中位数": round(float(df["拥堵指数"].median()), 3),
            "P95": round(float(df["拥堵指数"].quantile(0.95)), 3),
            "最大": round(float(df["拥堵指数"].max()), 3),
        },
        "平均速度_均值": round(float(df["平均速度"].mean()), 2),
        "指数与速度相关系数": round(corr, 3),
        "高峰小时": peak_hour,
        "每小时均值": {int(k): float(v) for k, v in hourly.items()},
        "每周几均值": {int(k): float(v) for k, v in weekday.items()},
        "道路分级数量": {str(k): int(v) for k, v in per_road["等级"].value_counts().items()},
        "高速与城市道路": tier.to_dict(orient="records"),
        "Top10拥堵道路": top10.to_dict(orient="records"),
        "文件明细": file_rows,
    }

    CLEAN.mkdir(parents=True, exist_ok=True)
    out = CLEAN / "潍坊路况_清洗.csv.gz"
    df[["道路名称", "拥堵指数", "平均速度", "时间", "来源文件", "快照时间"]].to_csv(
        out, index=False, encoding="utf-8-sig", compression="gzip")
    per_road.to_csv(CLEAN / "道路清单.csv", index=False, encoding="utf-8-sig")
    daily.rename(columns={"rows": "记录数", "roads": "道路数"}).to_csv(
        CLEAN / "每日覆盖.csv", encoding="utf-8-sig")
    (ROOT / "数据核验.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(f"\n去重后 {len(df):,} 行｜{roads} 条道路｜"
          f"{result['时间范围'][0]} ~ {result['时间范围'][1]}"
          f"（日历 {days:.1f} 天，有数据 {len(daily)} 天）")
    print(f"时间粒度中位数 {median_gap:.0f} 秒；指数均值 {result['拥堵指数']['均值']}，"
          f"P95 {result['拥堵指数']['P95']}；指数与速度相关 {corr:.3f}；高峰 {peak_hour} 点")
    print(f"道路分级：{result['道路分级数量']}；缺失日期：{len(missing_days)} 天")
    print("\n高速/高架 vs 城市道路")
    print(tier.to_string(index=False))
    print("\nTop10 常堵道路（样本≥500）")
    print(top10[["道路名称", "meanIndex", "p95Index", "meanSpeed", "n", "spanDays", "覆盖率"]].to_string(index=False))
    print("\n每小时平均拥堵指数")
    print(hourly.to_string())
    print(f"\n清洗数据：{out}")


if __name__ == "__main__":
    main()
