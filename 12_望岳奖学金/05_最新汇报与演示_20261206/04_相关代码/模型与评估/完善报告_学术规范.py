# -*- coding: utf-8 -*-
import re
import docx
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

P = "/Users/yangmuxuan/项目/数据分析/13_数据分析比赛/01_项目汇报/项目汇报_面谈修订版_20261206.docx"
d = docx.Document(P)

def set_text(p, text):
    if not p.runs:
        r = p.add_run(text); return r
    p.runs[0].text = text
    for r in p.runs[1:]:
        r.text = ""
    return p.runs[0]

def find(prefix):
    for p in d.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    return None

# ---------- 1. 图注：加数据源与 N ----------
FIG = {
1:"图 1  8 种分类器在“当前是否拥堵”上 AUC 全部 ≥0.97，说明任务本身太容易（数据源：28,000 条，5 折分层，正例 24.8%）",
2:"图 2  6 种预测方案：C 的 AUC 0.978，只比“看当前状态”高 0.028（数据源：168,262 条测试，正例 12.33%）",
3:"图 3  B 在高概率端系统性低估、C 修正后贴近对角线（数据源：168,262 条测试，5 折预测）",
4:"图 4  规则法误报最低，学习型检测器召回高但误报 1.7–2.0%（数据源：86 断面 × 5 类故障）",
5:"图 5  时段聚类在 k=2 时轮廓系数最高，与人工“高峰/平峰”一致（数据源：24 时段 × 86 断面）",
6:"图 6  AUC 提升阶梯：换模型几乎不动，补信息才跳升（数据源：652,384 条；训练 314,935、测试 173,208）",
7:"图 7  提前 1–12 小时：RF 从 0.973 缓降到 0.926，持续法从 0.855 崩到 0.535（数据源：三折，测试 72,758 / 117,173 / 105,097 条）",
8:"图 8  换城市（METR-LA）：模型 1h 0.930、3h 0.856，仍高于持续法（数据源：40 线圈，测试 84,320 / 84,000 行）",
9:"图 9  画像长什么样：Top20 道路的拥堵概率集中在 7–8 时和 17–18 时（数据源：潍坊 86 路，工作日晴天，85 天）",
10:"图 10  当前交付的潍坊版任务工作台（数据源：8766 运行界面，2026-12-06）",
11:"图 11  预测查询页：四个输入条件与结果区（数据源：prediction_data.js，1,728 个组合）",
12:"图 12  单一条件对比：天气、日期类型、车道数的边际影响（数据源：同上）",
13:"图 13  AI 布警设置（默认“均匀覆盖”：35% / 50% / 20% → 单警 7 条、待命 26%、保留 4 组；数据源：8766 设置面板）",
14:"图 14  切到“提前预派”：待命阈值 22%、保留 10 组（数据源：同上）",
15:"图 15  指挥台监测界面：六项 KPI、示意路网与实时事件流（数据源：演示数据，非真实检测值）",
16:"图 16  需派警断面表与警组状态看板（数据源：同上）",
}
for p in d.paragraphs:
    m = re.match(r'^图\s*(\d+)\s', p.text.strip())
    if m:
        n = int(m.group(1))
        if n in FIG:
            set_text(p, FIG[n])

# ---------- 2. 表题：按文档顺序插到每张表前 ----------
TITLES = [
"表 1  项目经历三个阶段：四输入基线 → 特征增强 → 调度闭环（数据源：本项目实验记录）",
"表 2  清洗后数据规模：652,384 条、86 断面、362 天（数据源：波特兰高速检测数据）",
"表 3  三类日期的拥堵率相差不到 1.5 个百分点（数据源：同上，N=652,384）",
"表 4  物理量可解释性：流量 R² 0.605 最好、车速 0.246 最弱（数据源：B 层模型，86 断面）",
"表 5  9 组随机森林参数：AUC 极差 0.0003，调参不是杠杆（数据源：173,208 条测试）",
"表 6  四级概率阈值与对应动作（口径：按训练集概率分布标定）",
"表 7  派警四条规则：段合并、保底覆盖、富余预置、最小改动",
"表 8  八组实验一览：问题、数据、模型与结论（数据源：本报告第四章）",
"表 9  8 种分类器 AUC 全部 ≥0.97（数据源：28,000 条，5 折分层，正例 24.8%）",
"表 10  6 种预测方案：C 0.978，持续法已 0.950（数据源：168,262 条测试，正例 12.33%）",
"表 11  困难子组：当前畅通组 C 0.961 vs 基线 0.875（数据源：同上，N=147,525 / 20,737）",
"表 12  三个滚动窗口：C 的增量 +0.007~+0.038（数据源：96,376 / 104,385 / 168,262 条测试）",
"表 13  特征消融：加 hour 直接 1.000，属泄漏（数据源：28,000 条，5 折）",
"表 14  5 种异常检测器：规则误报 0.01%，学习型 1.7–2.0%（数据源：86 断面 × 5 类故障）",
"表 15  四种聚类：k=2 轮廓系数最高（数据源：24 时段 × 86 断面）",
"表 16  六组实验交叉验证：同一结论有第二组实验兜底",
"表 17  AUC 提升阶梯：0.8253 → 0.9356 → 0.9797（数据源：652,384 条；训练 314,935、测试 173,208）",
"表 18  B 层消融：去掉任一组信息 AUC 仍 ≥0.92（数据源：同上）",
"表 19  提前 1–12 小时：RF 0.973→0.926，持续法 0.855→0.535（数据源：三折，测试 72,758 / 117,173 / 105,097）",
"表 20  METR-LA 外部验证：1h 0.9297、3h 0.8559（数据源：40 线圈，测试 84,320 / 84,000 行）",
"表 21  八条被否方案及实测依据（数据源：本项目实验记录）",
"表 22  与文献方法对照：口径不同，不能直接比大小（数据源：各论文 METR-LA 结果；本项目实验）",
"表 23  八个环节的选型与依据（数据源：本报告第四章实测）",
"表 24  画像 vs 随机森林 vs 外推：精度相当、成本不同（数据源：86 条路，测试 51,212 条）",
"表 25  功能与算法对应关系（数据源：本报告第 6 章）",
"表 26  两个页面的技术栈与职责",
"表 27  模块体积（数据源：磁盘实际文件）",
"表 28  页面依赖的 8 个核心接口",
"表 29  五种设置下的派警结果：覆盖换机动（数据源：20 组、18:30 快照，N=86 路）",
"表 30  三个滑杆到派警参数的换算（口径：见 6.4.1 实测）",
"表 31  四类设备故障判据",
"表 32  派警参数与作用",
"表 33  六项 KPI 的口径",
"表 34  回看快照的字段",
"表 35  8766 三类请求实测耗时（本机、3 次取中位）",
"表 36  六条工程取舍与代价",
"表 37  数据字段与口径",
"表 38  主要文件与作用",
"表 39  指标速查",
"表 40  术语表",
"表 41  数据来源与开放属性",
]
for i, t in enumerate(d.tables):
    cap = OxmlElement('w:p')
    pPr = OxmlElement('w:pPr')
    jc = OxmlElement('w:jc'); jc.set(qn('w:val'), 'center'); pPr.append(jc)
    sp = OxmlElement('w:spacing'); sp.set(qn('w:before'), '120'); sp.set(qn('w:after'), '40'); pPr.append(sp)
    cap.append(pPr)
    r = OxmlElement('w:r'); rPr = OxmlElement('w:rPr')
    rf = OxmlElement('w:rFonts'); rf.set(qn('w:ascii'), '宋体'); rf.set(qn('w:eastAsia'), '宋体'); rPr.append(rf)
    sz = OxmlElement('w:sz'); sz.set(qn('w:val'), '18'); rPr.append(sz)
    r.append(rPr)
    tt = OxmlElement('w:t'); tt.text = TITLES[i] if i < len(TITLES) else f"表 {i+1}"; tt.set(qn('xml:space'), 'preserve')
    r.append(tt); cap.append(r)
    t._tbl.addprevious(cap)

# ---------- 3. 摘要重写 ----------
ABSTRACT = ("本报告用两份数据回答一个问题：只用容易拿到的条件，能不能把“哪里会堵”算准，并把它变成警力调度动作。"
            "潍坊 85 天、209,548 条真实路况用来做交付版：画像查表 1 小时 AUC 0.955、Brier 0.043，"
            "优于持续法（0.738）与道路均值（0.866）；把画像换成随机森林只提高 0.003，加上“当前状态”才到 0.968，"
            "说明瓶颈是信息量而不是模型。波特兰 652,384 条检测记录用来做方法论证：补上断面画像与时序邻站后，"
            "AUC 从 0.825 升到 0.9356 与 0.9797，但持续法已有 0.950，增量主要来自拥堵的持续性；换到 METR-LA 外部数据，"
            "1 小时 0.930、3 小时 0.856，仍高于持续法（0.888 / 0.734）。工程上交付 8766 指挥台：画像给概率、贪心规则派警、"
            "AI 布警设置把同一套警力在“覆盖”与“机动”之间移动——20 组、18:30 时，全中性设置未覆盖需求 20、预置 0，"
            "保守值守未覆盖 41、预置 10。所有数字均可由附录 F 的数据与脚本复现。")
p = find('这份报告完整记录')
if p:
    set_text(p, ABSTRACT)

# ---------- 4. 清理过程性表述 ----------
REPL = [
 ("报告日期：2026 年 12 月 6 日（2026-11-29 面谈后修订）", "报告日期：2026 年 12 月 6 日"),
 ("4.9 面谈补实验：把 AUC 从 0.826 推到 0.93", "4.9 提升实验：把 AUC 从 0.826 推到 0.93"),
 ("4.9.5 对老师三个问题的直接回答", "4.9.5 三条建议的实测结论"),
 ("面谈时老师问“0.826 怎么提到 0.9”，并建议试小神经网络、特征乘积、归一化。这一节把三条建议逐条做成对照实验",
  "为回答“0.826 如何提到 0.9”，本节把三条常见建议（小神经网络、特征乘积、归一化）逐条做成对照实验"),
 ("今天 9 组参数、2 种模型都验证了这一点", "本项目 9 组参数、2 种模型都验证了这一点"),
 ("按 2026-11-29 面谈意见补做的对照实验（4.9）证明", "对照实验（4.9）证明"),
 ("这一点也解释了老师说的“2012 年前拼特征工程、之后靠深度学习”",
  "这也对应一条常见的经验：2012 年前依赖特征工程、之后依赖深度学习"),
]
for p in d.paragraphs:
    t = p.text
    for old, new in REPL:
        if old in t:
            set_text(p, t.replace(old, new))
            break

# ---------- 5. 文献定位（4.12 末尾） ----------
anchor = find('诚实的一面')
if anchor is not None:
    p = anchor.insert_paragraph_before('')
    p.paragraph_format.first_line_indent = Pt(21); p.paragraph_format.line_spacing = 1.45
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("把这些结果放回文献脉络：其一，印证了交通预测文献对朴素基线的要求——DCRNN、STGCN、Graph WaveNet 等工作都以历史均值/持续性类基线作对照，本项目同样发现持续法已有 0.950，因此任何“高 AUC”都必须与它相减才有意义；其二，修正了一个隐含前提——那些方法默认 5 分钟连续序列与完整邻接矩阵，而本项目的稀疏快照（每路日均约 21 条）上，4 输入模型的上限只有 0.83，说明数据密度而非模型复杂度决定了精度天花板；其三，揭示了一个常被忽略的维度：在数据稀疏时，“概率是否可标定、能否直接接调度阈值”比多 0.01 的 AUC 更有价值（本项目 ECE 1.67 个百分点）。")
    r.font.name = '宋体'; r.font.size = Pt(10.5)
    r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '宋体')

# ---------- 6. 参考文献 G ----------
def add_head(text):
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(16); p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text); r.font.name = '黑体'; r.font.size = Pt(13); r.font.bold = True
    r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '黑体')

def add_ref(text):
    p = d.add_paragraph()
    p.paragraph_format.line_spacing = 1.3; p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text); r.font.name = '宋体'; r.font.size = Pt(9.5)
    r._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), '宋体')

add_head('G. 参考文献与数据')
for t in [
 "[1] Li Y., Yu R., Shahabi C., Liu Y. Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting. ICLR 2018.",
 "[2] Yu B., Yin H., Zhu Z. Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting. IJCAI 2018.",
 "[3] Wu Z., Pan S., Long G., Jiang J., Zhang C. Graph WaveNet for Deep Spatial-Temporal Graph Modeling. IJCAI 2019.",
 "[4] Wu Z., Pan S., Long G., Jiang J., Chang X., Zhang C. Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks. KDD 2020.",
 "[5] Bai L., Yao L., Li C., Wang X., Wang C. Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting. NeurIPS 2020.",
 "[6] 潍坊市交通局. 历史交通路况信息[DB/OL]. 山东公共数据开放网, 2026. https://data.sd.gov.cn/portal/catalog/1019d73a27254a04933223e0f9039d9c",
 "[7] Li Y. et al. METR-LA & PEMS-BAY 交通数据集[DB/OL]. Zenodo, DOI: 10.5281/zenodo.5146275.",
 "[8] Open-Meteo. Historical Weather API[DB/OL]. https://open-meteo.com/",
]:
    add_ref(t)

# ---------- 7. 过期表述 ----------
NEWDELIV = "最终交付包括：一份可复现的实验记录、一个按模型概率查表的预测查询页、一个运行在 8766 端口的警力调度指挥台（任务、派警、改派、回看、设备状态），以及这份把探索过程和结论写清楚的报告。指挥台在 2026-11-29 切换为潍坊真实路况版（画像查表 + OSM 路网），并加入 AI 布警设置；预测查询页仍为早期完成版。报告同时覆盖两条线：波特兰数据用于方法论证，潍坊数据用于交付。"
for p in d.paragraphs:
    if p.text.strip().startswith("最终交付包括"):
        set_text(p, NEWDELIV)
STALE = [
 ("系统由两个页面组成，都是早期完成版，后续没有再改版：",
  "系统由两个页面组成：预测查询页是早期完成版；指挥台已切换为潍坊真实数据版（画像查表 + OSM 路网），前端结构不变："),
 ("指挥台在早期完成后保持原样，报告不包含后续新增模块。",
  "指挥台已切换为潍坊真实路况版（画像查表 + OSM 路网），并新增 AI 布警设置。"),
]
for p in d.paragraphs:
    for old, new in STALE:
        if old in p.text:
            set_text(p, p.text.replace(old, new)); break

d.save(P)
print('fixed')

