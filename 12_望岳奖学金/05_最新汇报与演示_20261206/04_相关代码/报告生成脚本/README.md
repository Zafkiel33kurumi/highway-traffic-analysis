# 报告生成脚本

这组脚本用于生成图表、把 DOCX 转成导航版 HTML，并打印为 PDF。

| 脚本 | 作用 |
|---|---|
| `make_report_charts.py` | 用 matplotlib 生成项目演进、消融、多数据集、系统架构等图表 |
| `make_flowcharts.py` | 生成随机森林、服务数据流、设备检测、派警逻辑四张流程图 |
| `build_report_html.py` | 用 mammoth 把 `项目汇报_面谈修订版_20261206_网页同步版.docx` 转成带目录、搜索、灯箱的单文件 HTML |

依赖：`python-docx`、`matplotlib`、`seaborn`、`mammoth`、`beautifulsoup4`；
打印版 PDF 还需要 Playwright（`channel="chrome"`）。

脚本里的输入/输出路径是按当时项目目录写的，重新运行前请先改成你本机的实际路径。
