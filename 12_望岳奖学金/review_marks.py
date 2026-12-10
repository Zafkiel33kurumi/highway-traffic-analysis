# -*- coding: utf-8 -*-
"""给 AI 划词版加“批注视图”：黄色=按 U 盘红字改过的段落，红色=原红字批注。"""
from lxml import html, etree

P='/Users/yangmuxuan/项目/数据分析/12_望岳奖学金/项目汇报_AI划词版.html'
doc=html.fromstring(open(P,encoding='utf-8').read())

css=doc.xpath('//style')[0]
css.text=(css.text or '')+r'''
/* ===== 批注视图 ===== */
.edit-hl{background:#fff7cc;box-shadow:inset 0 0 0 2px #f2d16b;border-radius:5px}
.rednote{margin:6px 0 14px;padding:7px 11px;border-left:3px solid #d33;background:#fff5f5;
  color:#b3261e;font-size:12px;line-height:1.65;border-radius:4px}
@media print{.edit-hl{background:#fff}.rednote{background:#fff}}
'''

HIGHLIGHT=[
 '本报告以潍坊路况为主数据、波特兰数据做方法验证，只用容易拿到的条件',
 '工程上交付 8766 指挥台',
 '5 种预测方案的跨年同季评估、以及特征消融',
 '缺点：主要是三点',
 '基线参数：n_estimators=300',
 '高速公路和城市快速路的拥堵治理有两个硬约束',
 '数据来源与使用许可',
 '路网图由两层组成',
 '这份报告和代码大量借助 AI 完成',
 '典型返工有四类',
 '处理办法是固定的',
]
NOTES=[
 ('本报告以潍坊路况为主数据、波特兰数据做方法验证', '红字：同信息下历史频率基线 0.955，只差 0.005；加上“当前状态”才到 0.968，说明瓶颈是信息量而不是模型。已核对，正文即此口径。'),
 ('交付版使用潍坊市交通局公开的《历史交通路况信息》', '红字：训练时有加入天气信息吗？已答：加了，6 级天气/五档天气；潍坊 0.960，不加天气 0.957。'),
 ('数据来源与使用许可', '红字：波特兰不是公开数据吗？报告里有提到加州数据吗？已答：波特兰线圈本身是公开数据，我们用比赛数据包整理版；加州 28,000 只用于 3.5 多数据集对照。'),
 ('探索二：天气的“条件效应”', '红字：这段让潍坊数据接入天气测试。已改：2.4 整节换成潍坊数据（四档天气，8–11 月无雪）；晴 9.5%、小雨 14.1%、工作日高峰 37.2% 对 43.8%。'),
 ('状态输入：当前速度', '红字：这个起什么作用？已答：检测任务里把 AUC 推到 0.99（同义反复）；预测任务里把同信息 RF 从 0.958 提到 0.968。'),
 ('缺点：主要是三点', '红字：前文不是才说它好解释吗？已改口径：单棵树可解释，整体只能给特征重要性与阈值切片。'),
 ('基线参数：n_estimators=300', '红字：这两层不是删去了吗？已答：是，B/C 两层 160 棵树已删，句子也已删除。'),
 ('为每个断面建立', '红字：断面历史特征到底是什么？已答：断面 × 时段 × 天气 × 日期类型的历史拥堵频率表；潍坊版是 86 路 × 3 类日期 × 5 档天气 × 24 小时。'),
 ('5 种预测方案', '红字：这五种方案哪个是 RF？已答：B（断面历史特征）与 C（时序）都是 RF。'),
 ('结论是：随机森林比基线高', '红字：其他指标像事故、车道数没参与预测吗？HGB 候选怎么候选？已答：潍坊无车道数与事故字段；HGB 仅报告对照，网页端不提供模型切换。'),
 ('三个滚动窗口', '红字：滚动窗口是什么？已答：多个互不重叠时间段分别训练/测试；潍坊用 10-06、10-16、10-26 三个切分复核。'),
 ('校准检查：可靠性曲线', '红字：校准检查是什么逻辑？已答：分箱比较预测均值与实测频率，ECE 看加权偏差，斜率/截距看是否过 0/1。'),
 ('路网图由两层组成', '红字：这两个地图分别起什么作用？已答：高德=街道底图瓦片；OSM=86 条道路的线形几何。'),
 ('这份报告和代码大量借助 AI 完成', '红字：这一段加上和 AI 对话中的矛盾、困难和返工等实际编写中的困难。已加 5.7。'),
 ('预测查询页：可视化系统', '红字：现在报告有提到这个吗？已答：有，1.2 交付物、1.3、4.6 数据链路与附录 B 都提到。'),
]

def paras():
    return [e for e in doc.xpath('//p|//li|//h3|//h4|//figcaption') if not e.xpath('ancestor::nav')]

for d in doc.xpath('//div[contains(@class,"rednote")]'): d.getparent().remove(d)
for e in doc.xpath('//*[contains(@class,"edit-hl")]'):
    e.set('class', ' '.join(c for c in (e.get('class') or '').split() if c != 'edit-hl'))
ps=paras()
def find(snippet):
    for p in ps:
        if snippet in ' '.join(p.text_content().split()):
            return p
    return None

hl=0
for s in HIGHLIGHT:
    p=find(s)
    if p is not None:
        p.set('class', (p.get('class') or '')+' edit-hl'); hl+=1
    else:
        print('未找到高亮:', s)

n=0
for anchor, note in NOTES:
    p=find(anchor)
    if p is None:
        print('未找到批注:', anchor); continue
    box=html.Element('div'); box.set('class','rednote'); box.text=note
    p.addnext(box); n+=1

for sp in doc.xpath('//div[contains(@class,"ann-bar")]//span'):
    sp.text='AI 划词版 · 黄底=按批注改过，红框=原红字批注 · 选中词句点「AI 解释」'
open(P,'w',encoding='utf-8').write(etree.tostring(doc, method='html', encoding='unicode'))
print('highlight', hl, 'notes', n)
