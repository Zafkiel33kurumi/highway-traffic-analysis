# -*- coding: utf-8 -*-
"""生成报告流程图：随机森林、服务数据流、派警逻辑、设备检测。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "Songti SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"

OUT = Path("/Users/yangmuxuan/项目/数据分析/13_数据分析比赛/01_项目汇报/图表")
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1F2937"
MUTED = "#6B7280"
LINE = "#D1D5DB"
ARROW = "#94A3B8"
NODE = "#F3F4F6"
DECISION = "#EEF2F7"
GREEN = "#ECFDF5"
GREEN_EDGE = "#2E7D32"
GREEN_INK = "#166534"
AMBER = "#FFF7ED"
AMBER_EDGE = "#F59E0B"
AMBER_INK = "#9A3412"
NOTE = "#F8FAFC"


def card(title, subtitle=None, caption=None):
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    frame = FancyBboxPatch(
        (1, 1), 98, 60,
        boxstyle="round,pad=0,rounding_size=1.8",
        linewidth=1.1, edgecolor="#E5E7EB", facecolor="#FCFCFD", zorder=0,
    )
    ax.add_patch(frame)
    ax.text(3.4, 59.4, title, fontsize=13.2, fontweight="bold", color=INK, va="top", zorder=5)
    if subtitle:
        ax.text(3.4, 56.4, subtitle, fontsize=8.4, color=MUTED, va="top", zorder=5)
    if caption:
        ax.text(3.4, 2.2, caption, fontsize=8.0, color=MUTED, va="bottom", zorder=5)
    return fig, ax


def box(ax, cx, cy, w, h, text, fill=NODE, edge=LINE, ink=INK, fs=9.4, bold=False, lw=1.0, z=4):
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0,rounding_size=0.9",
        linewidth=lw, edgecolor=edge, facecolor=fill, zorder=z,
    )
    ax.add_patch(patch)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=ink,
            fontweight="bold" if bold else "normal", linespacing=1.35, zorder=z + 1)
    return patch


def diamond(ax, cx, cy, w, h, text, fs=9.2):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=DECISION, edgecolor="#94A3B8",
                         linewidth=1.1, zorder=4))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK,
            linespacing=1.3, zorder=5)


def arrow(ax, x1, y1, x2, y2, color=ARROW, lw=1.2, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=2,
    ))


def poly_arrow(ax, pts, color=ARROW, lw=1.2, ls="-"):
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, linestyle=ls, zorder=2)
    x1, y1 = pts[-2]
    x2, y2 = pts[-1]
    arrow(ax, x1, y1, x2, y2, color=color, lw=lw, ls=ls)


def dashed_group(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=1.0, edgecolor="#CBD5E1", facecolor="none",
        linestyle=(0, (4, 3)), zorder=1,
    ))
    ax.text(x + 1.4, y + h - 1.5, label, fontsize=8.2, color=MUTED, va="top", zorder=5)


# ---------------------------------------------------------------- 图 3A 随机森林
def rf_flow():
    fig, ax = card(
        "随机森林：训练与预测流程",
        "与 sklearn RandomForestClassifier 的实现一一对应；核心是 bootstrap 抽样 + 随机特征分裂 + 概率平均。",
        "随机样本降低方差，随机特征降低树之间的相关性，概率平均让输出可以直接接阈值分级。",
    )
    box(ax, 37, 49.0, 48, 6.2, "输入：训练集 D（n 条样本，p 个特征）", fs=9.6, bold=True)
    box(ax, 37, 41.2, 48, 5.8, "对 t = 1 … T 重复建立单棵树", fill="#F8FAFC", fs=9.6, bold=True)
    dashed_group(ax, 10, 5.8, 54, 31.2, "单棵树 t")
    box(ax, 37, 30.2, 44, 5.6, "有放回抽样：D_t ← |D| 条 bootstrap 样本")
    box(ax, 37, 21.2, 44, 7.6,
        "递归建树：每个节点随机抽 m = √p 个特征\n枚举切分点，选不纯度下降最多的一组")
    box(ax, 37, 11.6, 44, 7.4,
        "停止条件：样本数 < L 或节点已纯\n→ 记录每个叶子的正例比例")

    arrow(ax, 37, 45.9, 37, 44.2)
    arrow(ax, 37, 38.3, 37, 33.0)
    arrow(ax, 37, 27.4, 37, 25.0)
    arrow(ax, 37, 17.4, 37, 15.3)
    poly_arrow(ax, [(10, 11.6), (6.2, 11.6), (6.2, 41.2), (12.8, 41.2)])
    ax.text(4.9, 26.4, "t < T", rotation=90, fontsize=8.2, color=MUTED, ha="center", va="center")

    box(ax, 82, 31.0, 30, 9.2,
        "T 棵树概率平均\nP(y=1|x) = (1/T) Σ Leaf_t(x)",
        fill=GREEN, edge=GREEN_EDGE, ink=GREEN_INK, fs=9.2, bold=True)
    arrow(ax, 64.4, 31.0, 66.8, 31.0)

    box(ax, 82, 14.8, 30, 14.0,
        "为什么有效\n• 随机样本 → 降低方差\n• 随机特征 → 降低相关性\n• 概率平均 → 可分级输出",
        fill=NOTE, edge="#E2E8F0", fs=8.6)
    fig.savefig(OUT / "图3A_随机森林算法流程.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------- 图 6B 服务与数据流
def service_flow():
    fig, ax = card(
        "两页背后的服务与数据流",
        "一个单文件 Flask 服务，数据全部落在本地文件；没有数据库，也没有运行时训练。",
    )
    ax.add_patch(FancyBboxPatch(
        (6, 38.5), 88, 15.0, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=1.0, edgecolor="#E2E8F0", facecolor="#F8FAFC", zorder=1,
    ))
    ax.text(8, 51.8, "浏览器", fontsize=8.6, color=MUTED, va="top", zorder=5)
    box(ax, 30, 45.0, 34, 7.2, "预测查询页\n静态 HTML + prediction_data.js", fs=9.0)
    box(ax, 70, 45.0, 34, 7.2, "指挥台\nHTML + SVG 路网", fs=9.0)

    box(ax, 50, 31.2, 64, 6.4, "Flask 服务（服务.py，端口 8766）", fill="#E8F0F8",
        edge="#93B4D4", fs=10.0, bold=True, lw=1.2)
    arrow(ax, 30, 41.4, 30, 34.4)
    arrow(ax, 70, 41.4, 70, 34.4)
    ax.plot([30, 70], [35.2, 35.2], color=ARROW, linewidth=1.0, zorder=2)
    ax.text(50.5, 35.9, "每 2 秒 POST /api/tasks/<id>/tick", fontsize=8.2, color=MUTED,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FCFCFD", edgecolor="none"))

    ax.add_patch(FancyBboxPatch(
        (6, 7.4), 88, 18.6, boxstyle="round,pad=0,rounding_size=1.2",
        linewidth=1.0, edgecolor="#E2E8F0", facecolor="#F8FAFC", zorder=1,
    ))
    ax.text(8, 24.6, "Flask 模块", fontsize=8.6, color=MUTED, va="top", zorder=5)
    mods = [
        (14.3, "时钟与任务\n30 分钟 / tick"),
        (32.1, "派警\n段合并 → 保底\n→ 富余预置"),
        (49.9, "设备\n掉零 / 冻结\n/ 尖峰 / 漂移"),
        (67.7, "历史\n任务 JSON\n+ tick JSONL"),
        (85.5, "导出\nPDF / XLSX"),
    ]
    for cx, text in mods:
        box(ax, cx, 15.0, 15.2, 12.2, text, fs=8.5)
    arrow(ax, 50, 28.0, 50, 22.2)
    ax.plot([14.3, 85.5], [22.2, 22.2], color=ARROW, linewidth=1.0, zorder=2)
    for cx, _ in mods:
        arrow(ax, cx, 22.2, cx, 21.2)

    box(ax, 50, 4.2, 72, 4.6, "本地文件：任务 JSON / tick JSONL / 导出 PDF、XLSX（无数据库）",
        fill="#FFFFFF", edge="#CBD5E1", fs=8.4, lw=1.0)
    arrow(ax, 50, 7.4, 50, 6.6, ls=(0, (3, 2)))
    fig.savefig(OUT / "图6B_两页服务与数据流.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------- 图 6C 派警逻辑
def dispatch_flow():
    fig, ax = card(
        "派警逻辑：从概率到任务单",
        "规则参数全部可查；目标是先保证每段有覆盖，再把富余警力放到下一小时热点。",
    )
    box(ax, 32, 50.6, 54, 6.0, "输入：86 条路概率 p[r]、警组 G、策略 policy", fs=9.2, bold=True)
    steps = [
        (43.4, "选路：p[r] ≥ 0.30 进入派警池，按（重点，p）降序"),
        (36.2, "段合并：相邻且都在池里的路合成一段，每段至少 1 组"),
        (29.0, "加派：p ≥ 0.50 或重点路 → 建议组数 +1，单段上限 3"),
        (21.8, "第一轮：每段 1 组"),
    ]
    for cy, text in steps:
        box(ax, 32, cy, 54, 5.8, text, fs=8.8)
    for y1, y2 in [(47.6, 46.3), (40.5, 39.1), (33.3, 31.9), (26.1, 24.7)]:
        arrow(ax, 32, y1, 32, y2)

    diamond(ax, 32, 14.4, 25, 8.4, "警组够用？")
    arrow(ax, 32, 18.9, 32, 18.6)
    box(ax, 74, 14.4, 26, 6.8, "第二轮：给建议组数\n更高的段补人", fs=8.6)
    arrow(ax, 44.5, 14.4, 61.0, 14.4)
    ax.text(52.5, 15.6, "是", fontsize=8.4, color=MUTED, ha="center")
    ax.text(36.0, 10.2, "否", fontsize=8.4, color=MUTED, ha="left")

    box(ax, 32, 6.2, 52, 5.6, "一人绑定最多 8 条高概率路，按概率降序分配", fs=8.8)
    arrow(ax, 32, 10.2, 32, 9.0)
    box(ax, 74, 6.2, 24, 5.6, "输出派警方案\n（任务单）", fill=GREEN, edge=GREEN_EDGE,
        ink=GREEN_INK, fs=9.0, bold=True)
    arrow(ax, 74, 11.0, 74, 9.0)

    box(ax, 82, 40.0, 28, 19.0,
        "执行与撤单\n到场：1 + 距离/15 tick（1–6）\n处置：3 tick；返回：1 tick\n"
        "自动单：抵达前 p < 0.14 撤单\n手动单：一律不撤",
        fill=NOTE, edge="#E2E8F0", fs=8.4)
    fig.savefig(OUT / "图6D_派警逻辑流程.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# ---------------------------------------------------------------- 图 6D 设备检测
def device_flow():
    fig, ax = card(
        "设备故障检测：四条独立判据",
        "目的是避免把传感器故障当成真拥堵；任一判据命中，就进入人工复核。",
    )
    box(ax, 50, 49.0, 68, 6.0, "当前 tick：86 条路的速度 v、流量 q、历史窗口中位数", fs=9.0, bold=True)
    ax.plot([18, 82], [42.8, 42.8], color=ARROW, linewidth=1.0, zorder=2)
    arrow(ax, 50, 46.0, 50, 42.8)
    conds = [
        (18, "速度掉零\nv < 3 km/h\n且 q > 0"),
        (39, "数据冻结\n连续 4 个 tick\nv、q 都不变"),
        (61, "数值尖峰\nv > 1.7 ×\n基线"),
        (82, "概率漂移\n|近几时段中位数 − 当前|\n> 22 个百分点"),
    ]
    for cx, text in conds:
        arrow(ax, cx, 42.8, cx, 39.2)
        box(ax, cx, 32.6, 19, 13.0, text, fs=8.2)
        arrow(ax, cx, 26.1, cx, 23.0, lw=1.0)
    ax.plot([18, 82], [23.0, 23.0], color=ARROW, linewidth=1.0, zorder=2)
    arrow(ax, 50, 23.0, 50, 20.2)
    diamond(ax, 50, 15.0, 25, 9.0, "任一条件命中？", fs=9.2)
    ax.text(63.0, 15.8, "是", fontsize=8.4, color=MUTED, ha="left")
    ax.text(37.0, 15.8, "否", fontsize=8.4, color=MUTED, ha="right")

    box(ax, 78, 7.0, 30, 7.4, "标记异常断面\n图上闪烁 + 派警前人工复核",
        fill=AMBER, edge=AMBER_EDGE, ink=AMBER_INK, fs=8.5, bold=True)
    box(ax, 22, 7.0, 26, 6.4, "正常断面\n进入派警", fill=GREEN, edge=GREEN_EDGE,
        ink=GREEN_INK, fs=9.0, bold=True)
    poly_arrow(ax, [(62.5, 15.0), (78, 15.0), (78, 10.8)])
    poly_arrow(ax, [(37.5, 15.0), (22, 15.0), (22, 10.3)])
    fig.savefig(OUT / "图6C_设备检测流程.png", dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    rf_flow()
    service_flow()
    dispatch_flow()
    device_flow()
    for p in sorted(OUT.glob("图*流程.png")) + sorted(OUT.glob("图6B_*.png")):
        print(p.name, round(p.stat().st_size / 1024, 1), "KB")
