# ===================== 画像 + 外推模型：双轨制可以同时用 =====================
# 规则：目标格子的历史样本够 → 信画像；样本少 → 信外推模型；中间按 n/(n+10) 混合。
# 外推模型用逻辑回归，特征只用“预测时刻已知、且对新路/新天气仍然成立”的量：
#   道路历史拥堵率、目标时段、是否周末、天气强度；不把道路编号做成 one-hot。
# 评测：同一严格切分（<2026-10-26 训练），整体 / 稀疏格子(n<10) / 空格子(n=0)。
#
# 用法：python3 02_代码/评测_画像加外推模型.py
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gen", BASE/"12_潍坊路况/02_代码/生成指挥平台数据.py")
g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
OUT = Path(__file__).resolve().parent/"评测_预测层"; OUT.mkdir(exist_ok=True)
CUT = pd.Timestamp("2026-10-26"); H = 60; K = 10.0
WX_ORD = {"Clear":0,"Cloudy":1,"LightRain":2,"HeavyRain":3,"LightSnow":4,"HeavySnow":5}

df = g.load_data()
l1,l2,_ = g.pick_roads(df); roads = l1+l2
df = df[df["道路名称"].isin(roads)].copy()
df["wx_ord"] = df["wx"].map(WX_ORD).fillna(0)
df["cong"] = (df["拥堵指数"] >= 1.5).astype(int)
df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24); df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)
df["weekend"] = (df["day_type"]=="weekend").astype(int)

train = df[df["时间"] < CUT]; test = df[df["时间"] >= CUT]
g_prior = train.cong.mean(); road_mean = train.groupby("道路名称").cong.mean()

# 画像：道路 × 日型 × 天气 × 小时，收缩 k=30，保留样本数 n
cell = train.groupby(["道路名称","day_type","wx","hour"]).cong.agg(["sum","size"]).reset_index()
cell["prior"] = cell["道路名称"].map(road_mean).fillna(g_prior)
cell["p"] = (cell["sum"] + 30*cell["prior"]) / (cell["size"] + 30)
cell = cell.rename(columns={"size":"n"})[["道路名称","day_type","wx","hour","p","n"]]

def pairs(d):
    left = d[["道路名称","时间","hour_sin","hour_cos","weekend","wx_ord","拥堵指数","cong"]].copy()
    left["t"] = left["时间"] + pd.Timedelta(minutes=H)
    right = d[["道路名称","时间","cong","day_type","wx","hour"]].rename(
        columns={"时间":"ta","cong":"y","day_type":"t_dt","wx":"t_wx","hour":"t_hour"})
    out = pd.merge_asof(left.sort_values("t"), right.sort_values("ta"),
                        left_on="t", right_on="ta", by="道路名称",
                        tolerance=pd.Timedelta("15min"), direction="nearest").dropna(subset=["y"])
    out["road_mean"] = out["道路名称"].map(road_mean)
    out["t_hour_sin"] = np.sin(2*np.pi*out["t_hour"]/24)
    out["t_hour_cos"] = np.cos(2*np.pi*out["t_hour"]/24)
    out["t_weekend"] = (out["t_dt"]=="weekend").astype(int)
    out["t_wx_ord"] = out["t_wx"].map(WX_ORD).fillna(0)
    return out.dropna(subset=["road_mean"])

tr = pairs(train); te = pairs(test)
FEAT = ["road_mean","t_hour_sin","t_hour_cos","t_weekend","t_wx_ord"]
lr = LogisticRegression(max_iter=2000).fit(tr[FEAT], tr.y)
te["p_model"] = lr.predict_proba(te[FEAT])[:,1]

te = te.merge(cell, left_on=["道路名称","t_dt","t_wx","t_hour"],
              right_on=["道路名称","day_type","wx","hour"], how="left")
te["n"] = te["n"].fillna(0)
te["p_prof"] = te["p"].fillna(te["道路名称"].map(road_mean).fillna(g_prior))
w = te["n"]/(te["n"]+K)
te["p_hybrid"] = w*te["p_prof"] + (1-w)*te["p_model"]

def ev(d, col):
    y=d.y.values; p=d[col].values
    idx=np.clip((p*10).astype(int),0,9)
    ece=sum((idx==b).mean()*abs(y[idx==b].mean()-p[idx==b].mean()) for b in range(10) if (idx==b).sum())*100
    return {"n":int(len(d)),"auc":round(float(roc_auc_score(y,p)),4),
            "pr_auc":round(float(average_precision_score(y,p)),4),
            "brier":round(float(np.mean((p-y)**2)),4),"ece_pp":round(float(ece),2)}

res={"overall":{},"sparse_n<10":{},"empty_n=0":{}}
for tag,col in (("画像","p_prof"),("外推模型","p_model"),("双轨混合","p_hybrid")):
    res["overall"][tag]=ev(te,col)
    sp=te[te["n"]<10]
    if len(sp): res["sparse_n<10"][tag]=ev(sp,col)
    em=te[te["n"]==0]
    if len(em): res["empty_n=0"][tag]=ev(em,col)
# 按样本数分层：看画像从多少条开始比模型稳
bins=[(-1,0,'n=0'),(1,4,'n=1-4'),(5,9,'n=5-9'),(10,29,'n=10-29'),(30,99,'n=30-99'),(100,10**9,'n>=100')]
by={}
for lo,hi,name in bins:
    sub=te[(te["n"]>lo)&(te["n"]<=hi)]
    if len(sub)<50: continue
    by[name]={"n":int(len(sub)),"画像":ev(sub,"p_prof"),"外推模型":ev(sub,"p_model")}
res["by_n"]=by
print(json.dumps(res,ensure_ascii=False,indent=1))
(OUT/"画像加外推模型.json").write_text(json.dumps(res,ensure_ascii=False,indent=1),encoding="utf-8")
