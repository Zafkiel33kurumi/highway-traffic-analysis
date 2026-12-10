# -*- coding: utf-8 -*-
"""生成报告新增图表：项目演进、B 层消融、长 horizon 三折、多数据集热力图、系统架构。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"

OUT = Path("/Users/yangmuxuan/项目/数据分析/13_数据分析比赛/01_项目汇报/图表")
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2F5D8A"
TEAL = "#2E8B6E"
ORANGE = "#E08A2E"
RED = "#B03A2E"
GRAY = "#8A8F98"
DARK = "#1F3A5F"
LIGHT_BLUE = "#E8F0F8"
LIGHT_TEAL = "#E6F6EF"


def rounded_box(ax, x, y, w, h, fc, ec, lw=1.4, alpha=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=lw, edgecolor=ec, facecolor=fc, alpha=alpha,
    )
    ax.add_patch(box)
    return box


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=1.6, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=14,
        linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    return arr


# ---------------------------------------------------------------- 图 1A：项目演进路线
def chart_roadmap():
    fig, ax = plt.subplots(figsize=(7.9, 3.7))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.02, 0.95, "项目演进：三次关键问题驱动的迭代", fontsize=14, fontweight="bold", color=DARK)
    ax.text(0.02, 0.885, "每一阶段都不是提前计划好的，而是上一阶段暴露的问题逼出来的。", fontsize=8.5, color="#555555")

    stages = [
        dict(x=0.03, title="四输入基线", time="2018-11 – 2019-06",
             work="时段 · 天气\n日期 · 车道", metric="AUC 0.826",
             trigger="触发：只能回答“什么条件下容易堵”",
             fc=LIGHT_BLUE, ec=BLUE, tc=DARK),
        dict(x=0.36, title="特征增强", time="2019-06 – 2020-01",
             work="B 断面画像", metric="AUC 0.936",
             trigger="触发：高 AUC 里混着持续性",
             fc=LIGHT_TEAL, ec=TEAL, tc=DARK),
        dict(x=0.69, title="调度闭环", time="2020-01 – 2025-04",
             work="预测查询页\n+ 警力调度台", metric="从概率到动作",
             trigger="触发：预测必须变成可执行动作",
             fc=DARK, ec=DARK, tc="white"),
    ]
    w, h, y = 0.28, 0.42, 0.36
    for i, s in enumerate(stages):
        rounded_box(ax, s["x"], y, w, h, s["fc"], s["ec"], lw=1.5)
        ax.text(s["x"] + 0.018, y + 0.35, f"阶段 {i+1}", fontsize=7.2, color=s["tc"], alpha=0.85)
        ax.text(s["x"] + 0.018, y + 0.265, s["title"], fontsize=11.5, fontweight="bold", color=s["tc"])
        ax.text(s["x"] + 0.018, y + 0.205, s["time"], fontsize=6.8, color=s["tc"], alpha=0.85)
        ax.text(s["x"] + 0.018, y + 0.115, s["work"], fontsize=8.5, color=s["tc"], linespacing=1.5)
        ax.text(s["x"] + 0.018, y + 0.035, s["metric"], fontsize=9.5, fontweight="bold", color=s["tc"])
        ax.text(s["x"] + 0.005, y - 0.075, s["trigger"], fontsize=7.8, color="#555555", style="italic")
        if i < len(stages) - 1:
            arrow(ax, s["x"] + w + 0.005, y + h / 2, stages[i + 1]["x"] - 0.005, y + h / 2, color="#9AA5B1", lw=1.8)

    # 底部三层
    ax.text(0.02, 0.12, "规律层", fontsize=7.5, color=BLUE, fontweight="bold")
    ax.text(0.36, 0.12, "预测层", fontsize=7.5, color=TEAL, fontweight="bold")
    ax.text(0.69, 0.12, "动作层", fontsize=7.5, color=DARK, fontweight="bold")
    arrow(ax, 0.09, 0.135, 0.33, 0.135, color="#C3CBD5", lw=1.2, style="-|>")
    arrow(ax, 0.42, 0.135, 0.66, 0.135, color="#C3CBD5", lw=1.2, style="-|>")

    fig.savefig(OUT / "图1A_项目演进路线.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图 6A：B 层消融
def chart_ablation():
    labels = ["B 全量（28 列）", "B 去断面身份（27 列）", "B 去断面历史统计（16 列）", "B 去天气（24 列）", "A 基准（13 列）"]
    deltas = [0.0, 0.0030, 0.0113, 0.0021, -0.0899]
    aucs = [0.9195, 0.9225, 0.9308, 0.9216, 0.8296]
    colors = ["#C9D6E4", "#4E9F7E", "#2E8B6E", "#7FB89E", "#C0392B"]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(labels))[::-1]
    bars = ax.barh(y, deltas, color=colors, height=0.58, edgecolor="white")
    ax.axvline(0, color="#555555", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(-0.105, 0.025)
    ax.set_xlabel("相对 B 全量的 AUC 变化", fontsize=8.5)
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)

    for yi, d, a in zip(y, deltas, aucs):
        if abs(d) < 0.0005:
            ax.text(0.0015, yi, f"{a:.3f}（基准）", va="center", fontsize=8.5, color="#333333")
        elif d > 0:
            ax.text(d + 0.0015, yi, f"{a:.3f}  +{d:.4f}", va="center", fontsize=8.5, color="#1E6B50")
        else:
            ax.text(d + 0.002, yi, f"{a:.3f}  {d:.4f}", va="center", ha="left", fontsize=8.5, color="white")

    ax.set_title("B 层消融：去掉一组信息，AUC 并没有变差", fontsize=13, fontweight="bold", loc="left", color=DARK, pad=30)
    ax.text(0, 1.005, "B 全量 0.9195；断面身份与断面历史高度冗余，只有同时去掉才回到 0.83。",
            transform=ax.transAxes, fontsize=8.5, color="#555555", va="bottom")
    fig.savefig(OUT / "图6A_B层消融.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图 7：长 horizon 三折
def chart_long_horizon():
    folds = {
        "F1 跨期 2019 冬": {
            "rf": [0.9726, 0.9493, 0.9392, 0.9255],
            "hgb": [0.9407, 0.9241, 0.9195, 0.9217],
            "pers": [0.8553, 0.7252, 0.6555, 0.5353],
        },
        "F2 域内 2019-20 初": {
            "rf": [0.9782, 0.9597, 0.9548, 0.9615],
            "hgb": [0.9789, 0.9553, 0.9430, 0.9596],
            "pers": [0.8781, 0.7618, 0.6701, 0.5588],
        },
        "F3 滚动 2020 初": {
            "rf": [0.9839, 0.9736, 0.9717, 0.9678],
            "hgb": [0.9853, 0.9741, 0.9723, 0.9705],
            "pers": [0.8633, 0.7428, 0.6778, 0.5703],
        },
    }
    h = [1, 3, 6, 12]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.5), sharey=True)
    for ax, (title, d) in zip(axes, folds.items()):
        ax.plot(h, d["rf"], "-o", color=BLUE, lw=2.2, ms=5.5, label="随机森林")
        ax.plot(h, d["hgb"], "-s", color=ORANGE, lw=2.0, ms=5.0, label="HGB")
        ax.plot(h, d["pers"], "--^", color=GRAY, lw=1.7, ms=4.8, label="持续法")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=DARK)
        ax.set_xticks(h); ax.set_xticklabels(["1h", "3h", "6h", "12h"], fontsize=8)
        ax.set_ylim(0.50, 1.02)
        ax.set_xlabel("提前量", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.40, 0.06, f"12h：RF {d['rf'][-1]:.3f}\nHGB {d['hgb'][-1]:.3f} / 持续 {d['pers'][-1]:.3f}",
                transform=ax.transAxes, fontsize=7, color="#555555")
    axes[0].set_ylabel("AUC", fontsize=8.5)
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=False)
    fig.suptitle("提前 1–12 小时：RF 与 HGB 都远高于持续法", fontsize=12, fontweight="bold", color=DARK, y=1.02)
    fig.text(0.5, -0.02,
             "F1 跨期折上 HGB 从 0.941 降到 0.922，RF 从 0.973 降到 0.926；F2/F3 两者几乎重合。",
             ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "图7_长horizon三折_RF_HGB_持续法.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图 8A：多数据集热力图
def chart_multidataset():
    models = ["随机森林", "HGB", "极端随机树", "MLP", "逻辑回归", "单棵树"]
    cols = ["波特兰\n域内\n(预测)", "波特兰\n跨期\n(预测)", "METR-LA\n1h\n(预测)", "METR-LA\n3h\n(预测)",
            "加州\n5min\n(nowcast)", "潍坊\n快照\n(nowcast)", "UCI\nI-94\n(代理)"]
    data = np.array([
        [0.9785, 0.9747, 0.9297, 0.8559, 0.9636, 0.9916, 0.9846],
        [0.9781, 0.9377, 0.9301, 0.8511, 0.9624, 0.9922, 0.9835],
        [0.9737, 0.9701, 0.9282, 0.8543, 0.9625, 0.9881, 0.9818],
        [0.9768, 0.9345, 0.9070, 0.8091, 0.9593, 0.9833, 0.9795],
        [0.9559, 0.9247, 0.8996, 0.7902, 0.9652, 0.9833, 0.8289],
        [0.9479, 0.9210, 0.8894, 0.7976, 0.9535, 0.9828, 0.9798],
    ])
    annot = np.empty_like(data, dtype=object)
    best = data.argmax(axis=0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            annot[i, j] = f"{data[i, j]:.3f}"

    fig, ax = plt.subplots(figsize=(8.6, 5.1))
    sns.heatmap(data, annot=annot, fmt="", cmap="YlGnBu", vmin=0.78, vmax=1.0,
                linewidths=0.8, linecolor="white", cbar_kws={"label": "AUC", "shrink": 0.78},
                annot_kws={"fontsize": 9.5}, ax=ax)
    ax.set_xticklabels(cols, fontsize=8.2, rotation=0)
    ax.set_yticklabels(models, fontsize=9.2, rotation=0)
    ax.set_ylabel("")
    ax.axvline(4, color="white", lw=3.5)
    ax.axvline(4, color="#555555", lw=1.0, ls="--")

    # 真预测 / nowcast 分组标题
    ax.annotate("真预测", xy=(0.0, 1.025), xycoords=("axes fraction", "axes fraction"),
                fontsize=9, fontweight="bold", color=BLUE, ha="left")
    ax.annotate("nowcast / 代理", xy=(0.575, 1.025), xycoords=("axes fraction", "axes fraction"),
                fontsize=9, fontweight="bold", color="#8A6D3B", ha="left")

    # 每列第一加红框
    for j, i in enumerate(best):
        ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor=RED, lw=2.2))

    ax.set_title("换 7 个数据集：RF 最稳，HGB 上限高但会掉队",
                 fontsize=13, fontweight="bold", loc="left", color=DARK, pad=34)
    fig.text(0.01, -0.02,
             "红框 = 该数据集 AUC 第一。加州、潍坊、UCI 是当前状态识别或代理任务，不能当预测能力；METR-LA 为外部真预测。",
             fontsize=7.8, color="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "图8A_多数据集稳健性.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图 10A：系统架构
def chart_architecture():
    fig, ax = plt.subplots(figsize=(8.3, 3.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.02, 0.95, "系统架构：离线训练，在线查表", fontsize=14, fontweight="bold", color=DARK)
    ax.text(0.02, 0.885, "模型不在线跑；训练完把组合算好，前端只查表。", fontsize=8.5, color="#555555")

    cols = [
        dict(x=0.02, title="数据层", lines=["波特兰 652,384 条", "潍坊 209,548 条", "METR-LA 外部验证"], fc=LIGHT_BLUE, ec=BLUE),
        dict(x=0.215, title="特征层", lines=["A 四输入", "B + 断面画像"], fc=LIGHT_TEAL, ec=TEAL),
        dict(x=0.410, title="模型层", lines=["RF / HGB 对照", "严格时间切分", "概率 / 流量 / 车速"], fc="#F4EBDD", ec=ORANGE),
        dict(x=0.605, title="固化层", lines=["1,728 组合查表", "prediction_data.js", "潍坊道路画像"], fc="#EDEAF5", ec="#6B5B95"),
        dict(x=0.800, title="应用层", lines=["预测查询页", "警力调度台 8766", "任务 / 派警 / 回看"], fc=DARK, ec=DARK),
    ]
    w, h, y = 0.17, 0.44, 0.34
    for i, c in enumerate(cols):
        tc = "white" if c["fc"] == DARK else DARK
        rounded_box(ax, c["x"], y, w, h, c["fc"], c["ec"], lw=1.4)
        ax.text(c["x"] + 0.015, y + h - 0.065, c["title"], fontsize=10, fontweight="bold", color=tc)
        for k, line in enumerate(c["lines"]):
            ax.text(c["x"] + 0.015, y + h - 0.145 - k * 0.085, line, fontsize=8.2, color=tc)
        if i < len(cols) - 1:
            arrow(ax, c["x"] + w + 0.004, y + h / 2, cols[i + 1]["x"] - 0.004, y + h / 2, color="#9AA5B1", lw=1.5)

    # 离线 / 在线分隔
    ax.axvline(0.792, ymin=0.30, ymax=0.82, color="#BBBBBB", lw=1.0, ls="--")
    ax.text(0.02, 0.81, "离线训练与固化", fontsize=7.8, color=BLUE, fontweight="bold")
    ax.text(0.805, 0.81, "在线使用", fontsize=7.8, color=DARK, fontweight="bold")

    # 反馈回路
    arrow(ax, 0.885, 0.30, 0.105, 0.30, color="#9AA5B1", lw=1.4, style="-|>", rad=-0.18)
    ax.text(0.50, 0.19, "任务快照 / 回看 → 下一轮评估与训练", ha="center", fontsize=7.5, color="#555555")

    ax.text(0.02, 0.11, "两条应用线：查询页解释“条件 → 概率”，调度台把概率变成“派几组、派到哪、何时撤”。",
            fontsize=7.5, color="#555555")
    fig.savefig(OUT / "图10A_系统架构.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 图 2A：单棵决策树
def chart_decision_tree():
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.02, 0.965, "单棵决策树：把“什么条件下容易堵”拆成一串判断",
            fontsize=13.5, fontweight="bold", color=DARK)
    ax.text(0.02, 0.915, "每个内部节点只问一个输入的一个切分点；样本落到叶节点后，用叶子里的拥堵比例作为概率。",
            fontsize=8.3, color="#555555")

    def node(cx, cy, text, fc, ec, tc, w=0.21, h=0.072, fs=9.0, bold=False):
        rounded_box(ax, cx - w / 2, cy - h / 2, w, h, fc, ec, lw=1.4)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold" if bold else "normal")

    # 节点坐标
    root = (0.50, 0.775)
    l1_l, l1_r = (0.300, 0.600), (0.715, 0.600)
    l2_a, l2_b = (0.190, 0.425), (0.420, 0.425)
    l2_c, l2_d = (0.590, 0.425), (0.840, 0.425)
    l3_a, l3_b = (0.100, 0.245), (0.280, 0.245)

    node(*root, "时段 ∈ {7–8, 17–18}？", DARK, DARK, "white", w=0.26, fs=9.4)
    node(*l1_l, "工作日？", LIGHT_BLUE, BLUE, DARK)
    node(*l1_r, "天气 = 雨/雪？", LIGHT_BLUE, BLUE, DARK)
    node(*l2_a, "雨/雪？", LIGHT_BLUE, BLUE, DARK, w=0.17)
    node(*l2_b, "拥堵概率 0.18", LIGHT_TEAL, TEAL, DARK, w=0.18)
    node(*l2_c, "拥堵概率 0.22", LIGHT_TEAL, TEAL, DARK, w=0.18)
    node(*l2_d, "拥堵概率 0.07", LIGHT_TEAL, TEAL, DARK, w=0.18)
    node(*l3_a, "拥堵概率 0.62", "#FBE9D7", ORANGE, ORANGE, w=0.16, bold=True)
    node(*l3_b, "拥堵概率 0.41", LIGHT_TEAL, TEAL, DARK, w=0.16)

    def edge(parent, child, label, off=0.0):
        ax.plot([parent[0], child[0]], [parent[1] - 0.036, child[1] + 0.036],
                color="#9AA5B1", lw=1.3, zorder=1)
        mx, my = (parent[0] + child[0]) / 2, (parent[1] + child[1]) / 2
        ax.text(mx + off, my, label, fontsize=7.4, color="#6B7280",
                ha="center", va="center", backgroundcolor="white")

    edge(root, l1_l, "是", -0.018)
    edge(root, l1_r, "否", 0.018)
    edge(l1_l, l2_a, "是", -0.014)
    edge(l1_l, l2_b, "否", 0.014)
    edge(l2_a, l3_a, "是", -0.012)
    edge(l2_a, l3_b, "否", 0.012)
    edge(l1_r, l2_c, "是", -0.014)
    edge(l1_r, l2_d, "否", 0.014)

    # 结构标注
    ax.annotate("根节点", xy=(root[0] + 0.135, root[1] + 0.005), xytext=(root[0] + 0.20, root[1] + 0.095),
                fontsize=7.6, color="#6B7280", arrowprops=dict(arrowstyle="-", color="#C3CBD5", lw=0.9))
    ax.annotate("内部节点", xy=(l1_l[0] - 0.105, l1_l[1]), xytext=(l1_l[0] - 0.255, l1_l[1] + 0.035),
                fontsize=7.6, color="#6B7280", arrowprops=dict(arrowstyle="-", color="#C3CBD5", lw=0.9))
    ax.annotate("叶节点", xy=(l2_d[0] + 0.09, l2_d[1]), xytext=(l2_d[0] + 0.02, l2_d[1] - 0.095),
                fontsize=7.6, color="#6B7280", arrowprops=dict(arrowstyle="-", color="#C3CBD5", lw=0.9))

    ax.text(0.02, 0.075,
            "单棵树的缺点是方差大：换一批训练数据，切分特征和叶子概率都可能跳。随机森林把很多棵这样的树平均起来，噪声互相抵消。",
            fontsize=7.8, color="#555555")

    fig.savefig(OUT / "图2A_单棵决策树.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    chart_roadmap()
    chart_decision_tree()
    chart_ablation()
    chart_long_horizon()
    chart_multidataset()
    chart_architecture()
    for p in sorted(OUT.glob("图*_*.png")):
        print(p.name, p.stat().st_size)
