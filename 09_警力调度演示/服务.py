# ===== 交警警力调度演示 · 服务端 =====
# 演示系统：所有数据由"预测网格 + 道路基线"模拟生成，不依赖外部接口。
# 三个模块：警力分配与调动、任务下发与监控、设备状态监测。
#
# 运行：python3 服务.py   然后打开 http://127.0.0.1:8766

import atexit
import base64
import copy
import gzip
import hashlib
import hmac
import html as html_lib
import io
import json
import math
import os
import random
import re
import secrets
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

BASE = Path(__file__).resolve().parent
# 数据集：默认潍坊真实数据；设 TRAFFIC_DATASET=portland 可切回原来的波特兰演示。
DATA_MODE = os.environ.get("TRAFFIC_DATASET", "weifang")
WEIFANG = DATA_MODE == "weifang"
if WEIFANG:
    ROADS = json.loads((BASE / "数据" / "潍坊道路.json").read_text(encoding="utf-8"))
    PROFILE_FILE = BASE / "数据" / "潍坊道路画像.json"
else:
    ROADS = json.loads((BASE / "数据" / "路段.json").read_text(encoding="utf-8"))
    PROFILE_FILE = BASE / "数据" / "断面画像.json"
GRID = json.loads((BASE / "数据" / "网格.json").read_text(encoding="utf-8"))

# ===== 随机森林导出查表（道路 × 周末 × 小时），没有文件则退回画像 =====
try:
    _rf = json.loads((BASE / "数据" / "潍坊RF预测_含天气.json").read_text(encoding="utf-8"))
    RF_PRED = _rf.get("stations") or {}
except Exception:
    try:
        _rf = json.loads((BASE / "数据" / "潍坊RF预测.json").read_text(encoding="utf-8"))
        RF_PRED = _rf.get("stations") or {}
    except Exception:
        RF_PRED = {}

# 画像：道路 × 日期类型 × 天气 × 24 小时的拥堵指数/车速/严重概率/拥堵概率。
PROFILE = (json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
           if PROFILE_FILE.exists() else {"meta": {}, "stations": {}})
PROFILE_META = PROFILE.get("meta", {})
# 道路真实线形（OpenStreetMap，按路名匹配）；没有时前端回退到原来的示意路网。
GEO_FILE = BASE / "数据" / ("潍坊道路坐标.json" if WEIFANG else "道路坐标.json")
ROAD_GEO = (json.loads(GEO_FILE.read_text(encoding="utf-8"))
            if GEO_FILE.exists() else {"meta": {}, "roads": {}})
# 道路坐标只读，压缩结果提前算好，避免每次请求都压一遍
GEO_BODY = json.dumps(ROAD_GEO, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
GEO_GZIP = gzip.compress(GEO_BODY, 6)
TILE_DIR = BASE / "数据" / "底图缓存"

STEP_MIN = 30                     # 一个 tick = 30 分钟
DAY_TICKS = 48                    # 一天 48 个时段（只用于显示今日进度，不强制任务在第 48 个时段结束）
GROUP_COUNT = 20                  # 警组编制
ONSITE_TICKS = 3                  # 到场后处置 3 个 tick
RETURN_TICKS = 1
COVER_MAX = 8                     # 一名警员最多负责的连续拥堵道路数（缺人时自动拉大）
MAX_PER_AREA = 3                  # 同一拥堵段最多投入几个警组
STANDBY_AHEAD = 2                 # 提前 2 个时段（1 小时）预测待命点
STANDBY_PROB = 30                 # 预测概率达到多少才去预置待命
RECORD_FILE = BASE / "数据" / ("潍坊任务记录.json" if WEIFANG else "任务记录.json")
# 每个任务两份文件：<id>.json 存元数据+当前状态，<id>.ticks.jsonl 每个时段追加一行快照。
# 这样推进一个时段只追加 ~70KB，不用每次重写整份历史（旧格式跑到几万条后会越来越卡）。
RECORD_DIR = BASE / "数据" / "任务记录"
MAX_TICKS = 480                   # 最多保留 480 个时段（10 天），防止长时间开着无限涨
AI_FILE = BASE / "数据" / "AI配置.json"
NOTIFY_FILE = BASE / "数据" / "通知配置.json"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# 工单时效：从派单到到场允许几个时段（P1 最紧），超时自动升级
SLA_TICKS = {1: 2, 2: 3, 3: 4}
PRIORITY_CN = {1: "P1 紧急", 2: "P2 重要", 3: "P3 一般"}
SOURCE_CN = {"auto": "自动派警", "manual": "手动改派", "110": "110 接警",
             "video": "视频巡查", "device": "设备告警", "patrol": "路面巡逻"}
STATUS_CN = {"pending": "待派警", "enroute": "前往中", "onsite": "现场处置",
             "done": "已完结", "cancel": "已撤单"}

OFFICER_NAMES = ["张伟", "李强", "王磊", "刘洋", "陈晨", "杨帆", "赵鹏", "周凯",
                 "吴昊", "徐斌", "孙浩", "马超", "朱峰", "胡军", "郭亮", "何涛",
                 "高翔", "林峰", "罗刚", "郑毅", "梁静", "宋涛", "谢楠", "韩冰",
                 "唐磊", "冯军", "董强", "程鹏", "曹阳", "袁伟", "邓超", "许峰"]

LANDMARKS = ["人民路口", "火车站东广场", "市政府门前", "第一医院", "实验中学",
             "长途汽车站", "商业中心", "高速入口", "体育中心", "老城区十字街",
             "客运码头", "开发区管委会", "农贸市场", "地铁站出口"]

INCIDENT_TYPES = [
    # (类型, 基础优先级, 高峰权重, 平峰权重)
    ("交通事故", 1, 30, 16),
    ("车辆故障", 2, 18, 14),
    ("违停处置", 3, 24, 26),
    ("信号灯故障", 2, 10, 8),
    ("群众求助", 3, 10, 16),
    ("拥堵疏导", 2, 8, 20),
]

RESULTS = {
    "交通事故": ["现场勘查完毕，车辆已撤离，恢复通行", "轻微事故快处快赔，已移交事故中队", "现场清理完毕，交通逐步恢复"],
    "车辆故障": ["故障车已拖离，道路恢复通行", "协助更换轮胎后驶离，未造成积压"],
    "违停处置": ["违停车辆已劝离并处罚", "联系车主挪车，道路恢复畅通"],
    "信号灯故障": ["已切换人工指挥，运维到场修复", "现场核查为跳闸，已恢复信号"],
    "群众求助": ["已协助群众解决，恢复正常巡控", "联系相关单位处置，群众已离开"],
    "拥堵疏导": ["疏导完毕，车流恢复正常", "分流管控解除，通行恢复"],
    "设备故障": ["已上报运维并临时人工管控", "现场核查为误报，设备已复位"],
}

# ===== AI 布警助手 =====
# 本地规则兜底；配置了大模型（OpenAI 兼容接口）时用来润色对话，不直接决定派警。
AI_PRESETS = {
    "balanced": {"label": "均匀覆盖", "bias": 0.35, "standby": 0.5, "reserve": 0.2,
                 "note": "每个拥堵段先保证有人，再按严重程度加人"},
    "focus": {"label": "重点保障", "bias": 0.85, "standby": 0.4, "reserve": 0.15,
              "note": "警力向高风险段集中，一段可以多放几组"},
    "standby": {"label": "提前预派", "bias": 0.4, "standby": 0.85, "reserve": 0.5,
                "note": "多留警力，按预测提前到可能拥堵的位置待命"},
    "conservative": {"label": "保守值守", "bias": 0.35, "standby": 0.6, "reserve": 0.6,
                     "note": "优先保留机动警力，只处理明确拥堵"},
    "custom": {"label": "自定义", "bias": 0.5, "standby": 0.5, "reserve": 0.25,
               "note": "按对话或手动设置的参数执行"},
}
AI_DEFAULT = {
    "preset": "balanced",
    "bias": 0.35,          # 0 均匀 ←→ 1 集中
    "standby": 0.5,        # 0 现场处置 ←→ 1 提前待命
    "reserve": 0.2,        # 保留不出警的警力比例
    "focus": [],           # 重点道路 idx
    "note": "",
    "memory": [],          # 回看确认后沉淀的长期要求
    "llm": {"enabled": False, "baseUrl": "https://api.deepseek.com", "model": "deepseek-chat"},
}

LEVELS = [(50, "严重拥堵"), (30, "拥堵"), (14, "缓行"), (0, "畅通")]
LEVEL_KEY = {"严重拥堵": "bad", "拥堵": "warn", "缓行": "slow", "畅通": "ok"}

# 人为注入的设备故障：(道路序号, 类型, 开始时, 持续小时)
FAULTS = [
    (7, "stuck", 7, 5),
    (33, "zero", 8, 3),
    (19, "spike", 14, 4),
    (51, "bias", 16, 6),
    (68, "stuck", 18, 5),
]
# 潍坊数据没有检测器故障记录，保留注入用于演示；页面标注“演示注入”
FAULT_LABEL = {"stuck": "数据冻结", "zero": "速度掉零", "spike": "数值尖峰", "bias": "数值越界"}

app = Flask(__name__, template_folder="模板")
app.config["TEMPLATES_AUTO_RELOAD"] = True   # 改了页面刷新就能看到，不用重启服务


@app.after_request
def _gzip_text(resp):
    """HTML / JSON 压缩后再发：道路坐标 280KB→约 60KB，页面 120KB→约 25KB。"""
    if resp.direct_passthrough or resp.status_code != 200:
        return resp
    if resp.headers.get("Content-Encoding"):
        return resp
    if "gzip" not in (request.headers.get("Accept-Encoding") or "").lower():
        return resp
    ctype = (resp.content_type or "").lower()
    if not (ctype.startswith("application/json") or ctype.startswith("text/")):
        return resp
    data = resp.get_data()
    if len(data) < 1024:
        return resp
    resp.set_data(gzip.compress(data, 5))
    resp.headers["Content-Encoding"] = "gzip"
    resp.headers["Content-Length"] = str(len(resp.get_data()))
    resp.headers.add("Vary", "Accept-Encoding")
    return resp
STATE = {}          # 当前打开任务的状态（计算函数都读它）
TASKS = {}          # 全部任务：id -> {id,name,lines,groupCount,status,createdAt,state,ticks}
AI = {}             # 全局 AI 设置：偏好、记忆、大模型开关（不含 Key）
NOTIFY = {}         # 通知渠道配置：飞书 / 企业微信群机器人
NOTIFY_LOG = []     # 最近的发送记录（只放内存，够演示和排查）
SEQ = 0             # 任务编号
LOCK = threading.Lock()   # 多个页面同时推进时串行处理，避免互相踩状态
NOTIFY_LOCK = threading.Lock()


def weather_at(hour):
    if WEIFANG:
        return (globals().get("STATE") or {}).get("weather", "Clear")
    if hour < 6:
        return "Clear"
    if hour < 10:
        return "Cloudy"
    if hour < 16:
        return "LightRain"
    if hour < 20:
        return "HeavyRain"
    return "LightSnow"


WEATHER_CN = {"Clear": "晴", "Cloudy": "多云", "LightRain": "小雨",
              "HeavyRain": "大雨", "LightSnow": "小雪", "HeavySnow": "大雪"}

# ===== 实况天气：Open-Meteo 免费接口（无需 key），失败自动回退 =====
WEATHER_LIVE = {"value": None, "at": "", "ok": False, "err": ""}
WEATHER_POINT = (36.7069, 119.1617)      # 演示城市坐标
WEATHER_REFRESH = 900                    # 15 分钟刷新一次


def _wmo_to_weather(code, precip, snow):
    """WMO 天气码 + 降水/降雪 → 画像的六档天气。"""
    if snow and snow > 0:
        return "HeavySnow" if snow >= 0.5 else "LightSnow"
    if precip and precip > 0:
        return "HeavyRain" if precip >= 2.5 else "LightRain"
    if code in (2, 3, 45, 48):           # 多云 / 阴 / 雾
        return "Cloudy"
    return "Clear"


def fetch_live_weather():
    url = ("https://api.open-meteo.com/v1/forecast?latitude=%.4f&longitude=%.4f"
           "&current=weather_code,precipitation,snowfall&timezone=Asia%%2FShanghai"
           % WEATHER_POINT)
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cur = data.get("current") or {}
        wx = _wmo_to_weather(int(cur.get("weather_code") or 0),
                             float(cur.get("precipitation") or 0),
                             float(cur.get("snowfall") or 0))
        WEATHER_LIVE.update(value=wx, at=str(cur.get("time") or "")[11:16],
                            ok=True, err="")
        return wx
    except Exception as exc:            # 断网、超时、字段变化都不影响演示
        WEATHER_LIVE.update(ok=False, err=str(exc)[:80])
        return None


def live_weather_loop():
    time.sleep(3)
    while True:
        wx = fetch_live_weather()
        st = globals().get("STATE")
        if wx and isinstance(st, dict) and not st.get("weatherManual"):
            st["weather"] = wx
            st["weatherSource"] = "live"
        time.sleep(WEATHER_REFRESH)
DAY_TYPE_CN = {"workday": "工作日", "weekend": "周末", "holiday": "节假日"}


def _is_holiday(d):
    """节假日：潍坊数据用中国法定节假日，波特兰演示保留美国联邦假日。"""
    if WEIFANG:
        cn = set()
        for day in range(25, 28):
            cn.add(date(2026, 9, day))
        for day in range(1, 8):
            cn.add(date(2026, 10, day))
        return d in cn
    if (d.month, d.day) in ((1, 1), (7, 4), (11, 11), (12, 25)):
        return True
    if d.month == 1 and d.weekday() == 0 and 15 <= d.day <= 21:     # 马丁·路德·金日
        return True
    if d.month == 2 and d.weekday() == 0 and 15 <= d.day <= 21:     # 总统日
        return True
    if d.month == 5 and d.weekday() == 0 and d.day >= 25:           # 阵亡将士纪念日
        return True
    if d.month == 9 and d.weekday() == 0 and d.day <= 7:            # 劳动节
        return True
    if d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28:    # 感恩节
        return True
    return False


def day_type_at(date_str, offset=0):
    """任务开始日期 + 第几天 → 工作日/周末/节假日。"""
    try:
        d = date.fromisoformat(str(date_str)[:10]) + timedelta(days=int(offset))
    except (TypeError, ValueError):
        d = date.today()
    if _is_holiday(d):
        return "holiday"
    return "weekend" if d.weekday() >= 5 else "workday"


def level_of(prob):
    for cut, name in LEVELS:
        if prob >= cut:
            return name
    return "畅通"


def nearest_hour(minutes):
    h = (minutes % (24 * 60)) / 60.0
    return min(23, max(0, int(round(h))))


def grid_row(hour, wx, lanes, road=None, day_type="workday"):
    """返回 (行, 是否用了道路画像)。行 = [拥堵指数, 车速, 严重概率, 拥堵概率%]。

    有道路画像时直接用该道路自己的取值（画像已按日期类型×天气×24 小时算好），
    没有时退回旧的全局网格，保证旧任务和缺数据道路仍能跑。
    """
    info = PROFILE.get("stations", {}).get(road["sid"]) if road else None
    if info:
        block = info.get("grid", {}).get(day_type) or info.get("grid", {}).get("workday")
        row = (block.get(wx) or block.get("Clear")) if block else None
        if row and len(row) > hour:
            return row[hour], True
    lane = min(5, max(2, int(lanes)))
    row = GRID.get(f"{hour}|{wx}|{day_type}|{lane}")
    if row is None:
        row = GRID.get(f"{hour}|{wx}|workday|{lane}")
    if row is None:
        row = GRID.get(f"{hour}|Clear|workday|{lane}") or [300, 85, 20, 10]
    return row, False


def fault_at(idx, hour):
    """返回该道路此刻被注入的故障类型（没有则 None）。"""
    for sid, kind, start, dur in FAULTS:
        if sid == idx and start <= hour < start + dur:
            return kind
    return None


def apply_fault(kind, flow, speed, occ, base, tick):
    """把故障叠加到观测值上，返回 (flow, speed, occ)。"""
    if kind == "zero":
        return flow, 0.0, max(0.2, occ * 0.3)
    if kind == "spike":
        return flow * 1.15, min(160.0, speed * 2.6), occ
    if kind == "bias":
        # 数值越界：严重概率写成 135%，不可能出现；流量与车速保持正常
        return flow, speed, 135.0
    if kind == "stuck":
        return base["baseFlow"], base["baseSpeed"], base["baseOcc"]   # 停在基线上不动
    return flow, speed, occ


def new_state(group_count=GROUP_COUNT, jurisdiction=None, policy=None, start_minutes=None):
    jurisdiction = list(jurisdiction or [r["idx"] for r in ROADS])
    if start_minutes is None:            # 新任务从实际添加时间开始，向下对齐到整半点
        now = datetime.now()
        start_minutes = ((now.hour * 60 + now.minute) // STEP_MIN) * STEP_MIN
    start_minutes = max(0, min(24 * 60 - STEP_MIN, int(start_minutes)))
    groups = []
    for i in range(group_count):
        teams = ["一中队", "二中队", "三中队", "四中队"]
        home = jurisdiction[min(len(jurisdiction) - 1,
                                int(round((i + 0.5) * len(jurisdiction) / group_count)))]
        off_duty = i in (4, 13)                  # 轮休/培训，不参与派警
        groups.append({
            "id": f"QG-{i + 1:02d}",
            "name": f"{teams[i % 4]}·第{i // 4 + 1}警组",
            "home": home,
            "status": "idle",          # idle / enroute / onsite / returning
            "station": None,
            "taskId": None,
            "eta": 0,
            "remain": 0,
            "done": 0,
            "post": None,              # 预置待命点（道路 idx），None 表示在驻地待命
            # 警力资源台账：车辆、警员、是否在岗、车辆状态
            "car": f"警A·{i + 1:03d}",
            "carStatus": "保养" if i == 9 else "正常",
            "officers": [OFFICER_NAMES[(i * 2) % len(OFFICER_NAMES)],
                         OFFICER_NAMES[(i * 2 + 1) % len(OFFICER_NAMES)]],
            "onDuty": not off_duty,
            "dutyNote": "轮休" if off_duty else "在岗",
            "shift": "白班" if i % 5 != 4 else "夜班",
        })
    return {
        "tick": 0,
        "minutes": start_minutes,    # 从任务实际添加时间开始
        "startMinutes": start_minutes,
        "token": secrets.token_hex(6),   # 只允许当前页面推进时钟，避免多个标签页同时加速
        "day": 1,
        "startDate": date.today().isoformat(),   # 日期类型按任务实际开始日期推算
        "dayType": day_type_at(date.today().isoformat()),
        "weather": WEATHER_LIVE.get("value") or "Clear",
        "weatherSource": "live" if WEATHER_LIVE.get("value") else "manual",
        "weatherManual": False,
        "playing": True,
        "seq": 0,
        "taskId": "", "taskName": "", "taskStatus": "running",
        "jurisdiction": jurisdiction,
        "groups": groups,
        "tasks": [],
        "events": [],
        "stationState": {},     # idx -> {assigned, lastSpeeds, health, fault}
        "lastStations": [],
        "kpiHistory": [],
        "policy": policy or policy_of(AI, group_count),
    }


def ensure_station(idx):
    st = STATE["stationState"].setdefault(idx, {
        "assigned": 0, "speeds": [], "flows": [], "occs": [], "health": 100, "detected": None, "alarm": 0,
    })
    return st


def log(text, kind="info"):
    events = STATE["events"]
    events.insert(0, {
        "t": f"{STATE['minutes'] // 60:02d}:{STATE['minutes'] % 60:02d}",
        "text": text, "kind": kind, "tick": STATE["tick"],
    })
    del events[120:]


def clock_at(minutes, day=1):
    minutes = int(minutes or 0)
    return f"第{day}天 {minutes // 60:02d}:{minutes % 60:02d}"


def clock_str(minutes=None, day=None):
    """统一的时间写法：第 1 天 08:30，报告和通知里都用它。"""
    minutes = STATE["minutes"] if minutes is None else minutes
    day = STATE.get("day", 1) if day is None else day
    return clock_at(minutes, day)


def group_available(g):
    """能不能马上派出去：在岗、车辆正常、当前空闲。"""
    return (g.get("status") == "idle" and g.get("onDuty", True)
            and g.get("carStatus", "正常") == "正常")


def available_groups():
    return [g for g in STATE["groups"] if group_available(g)]


def group_base_idx(g):
    """警组当前位置（警组卡 / 派警距离都按它算）。"""
    if g.get("station"):
        cur = next((r["idx"] for r in ROADS if r["sid"] == g["station"]), None)
        if cur is not None:
            return cur
    if g.get("post") is not None:
        return g["post"]
    return g["home"]


# ---------- AI 设置与记忆 ----------

def clampf(v, lo=0.0, hi=1.0, default=0.5):
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return default


def default_ai():
    cfg = copy.deepcopy(AI_DEFAULT)
    cfg["presets"] = {k: dict(v, key=k) for k, v in AI_PRESETS.items()}
    return cfg


def normalize_ai(raw):
    """只保留认识的字段，数值全部夹到合理范围，避免前端传坏数据。"""
    cfg = default_ai()
    if not isinstance(raw, dict):
        return cfg
    preset = raw.get("preset")
    if preset in AI_PRESETS:
        cfg.update({k: AI_PRESETS[preset][k] for k in ("bias", "standby", "reserve")})
    cfg["preset"] = preset if preset in AI_PRESETS else "balanced"
    cfg["bias"] = clampf(raw.get("bias"), 0, 1, cfg["bias"])
    cfg["standby"] = clampf(raw.get("standby"), 0, 1, cfg["standby"])
    cfg["reserve"] = clampf(raw.get("reserve"), 0, 0.8, cfg["reserve"])
    cfg["note"] = str(raw.get("note") or "")[:300]
    focus = []
    for v in raw.get("focus") or []:
        try:
            i = int(v)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(ROADS):
            focus.append(i)
    cfg["focus"] = sorted(set(focus))
    mem = []
    for item in (raw.get("memory") or [])[:60]:
        if not isinstance(item, dict) or not item.get("text"):
            continue
        rule = item.get("rule") if isinstance(item.get("rule"), dict) else {}
        mem.append({
            "id": str(item.get("id") or secrets.token_hex(4)),
            "text": str(item["text"])[:160],
            "rule": rule,
            "source": str(item.get("source") or "手动")[:60],
            "createdAt": str(item.get("createdAt") or datetime.now().strftime("%Y-%m-%d %H:%M")),
            "enabled": bool(item.get("enabled", True)),
        })
    cfg["memory"] = mem
    llm = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
    cfg["llm"] = {
        "enabled": bool(llm.get("enabled")),
        "baseUrl": str(llm.get("baseUrl") or AI_DEFAULT["llm"]["baseUrl"])[:200],
        "model": str(llm.get("model") or AI_DEFAULT["llm"]["model"])[:80],
    }
    return cfg


def load_ai():
    global AI
    raw = {}
    if AI_FILE.exists():
        try:
            raw = json.loads(AI_FILE.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
    AI = normalize_ai(raw)
    return AI


def save_ai(cfg):
    global AI
    AI = normalize_ai(cfg)
    AI_FILE.parent.mkdir(parents=True, exist_ok=True)
    AI_FILE.write_text(json.dumps(AI, ensure_ascii=False, indent=2), encoding="utf-8")
    return AI


def policy_of(cfg=None, group_count=GROUP_COUNT):
    """把"集中/均匀、提前/现场、保警力"翻译成派警参数；记忆里的长期要求最后覆盖。"""
    cfg = normalize_ai(cfg if cfg is not None else AI)
    bias = cfg["bias"]
    standby = cfg["standby"]
    reserve = cfg["reserve"]
    focus = set(cfg["focus"])
    zone_max = None
    for item in cfg["memory"]:
        if not item.get("enabled"):
            continue
        rule = item.get("rule") or {}
        if "bias" in rule:
            bias = clampf(rule["bias"], 0, 1, bias)
        if "standby" in rule:
            standby = clampf(rule["standby"], 0, 1, standby)
        if "reserve" in rule:
            reserve = clampf(rule["reserve"], 0, 0.8, reserve)
        if "zoneMax" in rule:
            try:
                zone_max = max(2, min(COVER_MAX, int(rule["zoneMax"])))
            except (TypeError, ValueError):
                pass
        if isinstance(rule.get("focus"), list):
            for v in rule["focus"]:
                try:
                    i = int(v)
                except (TypeError, ValueError):
                    continue
                if 1 <= i <= len(ROADS):
                    focus.add(i)
    cover_max = zone_max or max(3, min(COVER_MAX, int(round(COVER_MAX - 4 * bias))))
    return {
        "preset": cfg["preset"],
        "presetLabel": AI_PRESETS.get(cfg["preset"], {}).get("label", "自定义"),
        "bias": round(bias, 2),
        "standby": round(standby, 2),
        "reserve": round(reserve, 2),
        "focus": sorted(focus),
        "coverMax": cover_max,
        "maxPerArea": max(2, min(6, int(round(MAX_PER_AREA + 3 * bias)))),
        "standbyProb": int(round(32 - 12 * standby)),
        "reserveGroups": int(round(group_count * reserve)),
        "note": cfg.get("note", ""),
    }


def compute_stations(detect=True):
    """按当前时间算出 86 条道路的观测值、拥堵等级与设备健康度。
    detect=False 时只取值、不推进设备判据（用于页面刷新，避免重复计数）。
    """
    hour = STATE["minutes"] / 60.0
    h = nearest_hour(STATE["minutes"])
    wx = weather_at(int(hour))
    day_type = STATE.get("dayType") or "workday"
    # 潍坊数据没有检测器状态，这里用“演示注入”启用判据，页面会标注

    out = []
    for r in ROADS:
        row, own = grid_row(h, wx, r["lanes"], r, day_type)
        fpl, speed, occ, prob_row = row[:4]
        rng = random.Random(STATE["tick"] * 977 + r["idx"])
        if own:
            # 画像已经区分了道路、日期类型和天气，不再乘全局比例
            base_prob = prob_row
            if WEIFANG:
                # 潍坊画像：[拥堵指数×100, 平均速度, 严重概率%, 拥堵概率%]
                flow = fpl
                speed = speed * (1 + rng.uniform(-0.02, 0.02))
                occ = occ
            else:
                flow = fpl * r["lanes"] * (1 + rng.uniform(-0.05, 0.05))
                speed = speed * (1 + rng.uniform(-0.03, 0.03))
                occ = occ * (1 + rng.uniform(-0.05, 0.05))
        else:
            clear, _ = grid_row(h, "Clear", r["lanes"], r, day_type)
            # 天气影响 = 同条件下有雨雪 / 晴天的概率之比，限制在 0.5~2.5 倍
            factor = 1.0
            if clear[3] > 1:
                factor = max(0.5, min(2.5, prob_row / clear[3]))
            base_prob = r["hourly"][h] * 100 * factor
            flow = fpl * r["lanes"] * r["flowRatio"] * (1 + rng.uniform(-0.05, 0.05))
            speed = speed * r["speedRatio"] * (1 + rng.uniform(-0.03, 0.03))
            occ = occ * r["occRatio"] * (1 + rng.uniform(-0.05, 0.05))
        # 随机森林查表（含天气字段）：站点 × 日期类型 × 天气 × 小时
        rf = RF_PRED.get(r["sid"]) if WEIFANG else None
        if rf:
            block = rf.get(day_type) or rf.get("workday") or {}
            seq = block.get(wx) or block.get("Clear") or []
            if h < len(seq):
                base_prob = float(seq[h])
        prob = max(0.0, min(96.0, base_prob * (1 + rng.uniform(-0.06, 0.06))))

        st = ensure_station(r["idx"])
        kind = fault_at(r["idx"], hour)
        flow, speed, occ = apply_fault(kind, flow, speed, occ, r, STATE["tick"])

        # --- 设备诊断：规则 + 与近几个时段的偏离 ---
        detected, penalty = None, 0
        if detect:
            st["speeds"] = (st["speeds"] + [round(speed, 1)])[-6:]
            st["flows"] = (st["flows"] + [int(flow)])[-6:]
            st["occs"] = (st["occs"] + [round(occ, 1)])[-6:]
            same_speed = len(st["speeds"]) >= 4 and len(set(st["speeds"][-4:])) == 1
            same_flow = len(st["flows"]) >= 4 and len(set(st["flows"][-4:])) == 1
            if speed < 3 and flow > 50:
                detected, penalty = "zero", 60
            elif same_speed and same_flow:
                detected, penalty = "stuck", 55
            elif speed > r["baseSpeed"] * 1.7:
                detected, penalty = "spike", 50
            elif (occ < 0.0 or occ > 100.0 or flow < 0.0
                  or speed < 0.0 or speed > 180.0):
                # 数值越界：只判“现实里不可能出现”的值，不再做中位数偏移
                detected, penalty = "bias", 45
            health = max(0, 100 - penalty) if detected else 100
            if detected and st["detected"] != detected:
                log(f"{r['sid']} 设备异常：{FAULT_LABEL[detected]}（健康度 {health}）", "alarm")
                new_ticket("device", "设备故障", 2, r["idx"],
                           f"{r['line']}{r['sid']}（{FAULT_LABEL[detected]}）",
                           "监测系统自动上报", level=level_of(prob))
            st["detected"], st["health"] = detected, health
        else:
            detected, health = st["detected"], st["health"]

        level = level_of(prob)
        need = 2 if prob >= 50 else (1 if prob >= 30 else 0)
        out.append({
            "idx": r["idx"], "sid": r["sid"], "line": r["line"], "dir": r["dir"],
            "lanes": r["lanes"], "speed": round(speed, 1), "flow": int(flow),
            "occ": round(occ, 1), "prob": round(prob, 1), "level": level,
            "levelKey": LEVEL_KEY[level], "need": need,
            "assigned": st["assigned"], "health": health,
            "detected": detected, "fault": FAULT_LABEL.get(detected, ""),
        })
    return out


def forecast_prob(road, minutes, day_type=None, wx=None):
    """预测指定时刻的拥堵概率。

    优先用道路画像（道路 × 日期类型 × 天气 × 时段）；没有画像时退回旧的
    整体规律网格 × 该道路的小时基线。跨午夜时自动换到第二天的日期类型。
    """
    h = nearest_hour(minutes)
    if wx is None:
        wx = weather_at(int((minutes / 60.0) % 24))
    if day_type is None:
        extra = minutes // (24 * 60)
        day_type = day_type_at(STATE.get("startDate") or date.today().isoformat(),
                               max(0, int(STATE.get("day", 1)) - 1 + extra))
    row, own = grid_row(h, wx, road["lanes"], road, day_type)
    if own:
        return max(0.0, min(96.0, row[3]))
    clear, _ = grid_row(h, "Clear", road["lanes"], road, day_type)
    factor = 1.0
    if clear[3] > 1:
        factor = max(0.5, min(2.5, row[3] / clear[3]))
    return max(0.0, min(96.0, road["hourly"][h] * 100 * factor))


def active_tasks():
    return [t for t in STATE["tasks"] if t["status"] in ("enroute", "onsite")]


def coverage_of(task):
    return task.get("zone") or [task["idx"]]


def recompute_coverage(stations):
    """在岗警力按"负责路段"算覆盖：一名警员管一段，段内道路都算已覆盖。"""
    by_idx = {s["idx"]: s for s in stations}
    for s in stations:
        s["assigned"] = 0
    for t in active_tasks():
        for idx in coverage_of(t):
            if idx in by_idx:
                by_idx[idx]["assigned"] += 1
    for s in stations:
        st = STATE["stationState"].get(s["idx"])
        if st:
            st["assigned"] = s["assigned"]


def hot_areas(stations):
    """把辖区里连续的拥堵道路（≥30%）合成一段；间隔 1 道路也并进来。
    返回按严重程度排序的路段，每段带建议投入警组数（受 AI 偏好影响）。
    """
    policy = STATE.get("policy") or policy_of(AI)
    focus = set(policy.get("focus") or [])
    max_area = int(policy.get("maxPerArea") or MAX_PER_AREA)
    bias = float(policy.get("bias") or 0)
    juris = set(STATE["jurisdiction"])
    raw = []
    if WEIFANG:
        # 潍坊数据没有道路拓扑/坐标，不按"连续段"合并：每条拥堵道路单独成一个任务
        raw = [[s] for s in stations if s["prob"] >= 30 and s["idx"] in juris]
    else:
        for line in ("城区道路", "高速外围"):
            seq = sorted([s for s in stations if s["line"] == line and s["idx"] in juris],
                         key=lambda s: s["idx"])
            cur = []
            for s in seq:
                if s["prob"] >= 30:
                    if cur and s["idx"] - cur[-1]["idx"] > 2:
                        raw.append(cur)
                        cur = []
                    cur.append(s)
                elif cur:
                    raw.append(cur)
                    cur = []
            if cur:
                raw.append(cur)

    areas = []
    for st in raw:
        mx = max(s["prob"] for s in st)
        ids = [s["idx"] for s in st]
        hit_focus = bool(focus & set(ids))
        demand = 1
        if mx >= 55 and len(st) >= 3:
            demand += 1                       # 特别严重的段加一组
        if len(st) >= COVER_MAX:
            demand += 1                       # 很长的段加一组
        if hit_focus:
            demand += 1                       # AI 记忆 / 设置里的重点路段
        if bias >= 0.75 and mx >= 50:
            demand += 1                       # 偏好"集中"时，高风险段再加一组
        areas.append({
            "line": st[0]["line"],
            "stations": st,
            "ids": ids,
            "maxProb": mx,
            "focus": hit_focus,
            "demand": min(max_area, demand),
        })
    areas.sort(key=lambda a: (0 if a["focus"] else 1, -a["maxProb"], -len(a["stations"])))
    return areas


def choose_zone(area, covered_ids, span=None):
    """在没有被覆盖的部分里，挑一段连续的道路交给这名警员（长度受 AI 偏好影响）。"""
    ids = area["ids"]
    span = max(1, min(span or COVER_MAX, len(ids)))
    prob_of = {s["idx"]: s["prob"] for s in area["stations"]}
    best, best_score = ids[:span], None
    for lo in range(0, len(ids) - span + 1):
        win = ids[lo:lo + span]
        score = (sum(1 for i in win if i not in covered_ids),
                 max(prob_of[i] for i in win))
        if best_score is None or score > best_score:
            best, best_score = win, score
    return best


def new_ticket(source, type_, priority, idx, addr, caller, level=None, zone=None):
    """建一张工单（110 接警 / 视频巡查 / 设备告警），先进入"待派警"队列。"""
    road = next((r for r in ROADS if r["idx"] == idx), None)
    if not road:
        return None
    level = level or "缓行"
    priority = max(1, min(3, int(priority or 3)))
    STATE["seq"] += 1
    tid = f"GD{STATE['day']:02d}{STATE['seq']:03d}"
    t = {
        "id": tid, "sid": road["sid"], "idx": idx, "line": road["line"],
        "level": level, "levelKey": LEVEL_KEY.get(level, "warn"),
        "group": None, "groupName": "待派",
        "status": "pending", "eta": 0, "remain": ONSITE_TICKS,
        "created": STATE["minutes"], "createdClock": clock_str(),
        "arrived": None, "arrivedClock": "", "closed": None, "closedClock": "",
        "zone": list(zone or [idx]), "manual": source == "manual",
        "source": source, "type": type_, "priority": priority,
        "sla": SLA_TICKS[priority], "dueTick": STATE["tick"] + SLA_TICKS[priority],
        "createdTick": STATE["tick"], "arrivedTick": None, "closedTick": None,
        "escalated": 0, "result": "", "addr": addr, "caller": caller,
    }
    STATE["tasks"].insert(0, t)
    log(f"新工单 {tid}：{addr} {type_}（{PRIORITY_CN[priority]}，{SOURCE_CN.get(source, source)}）", "alarm")
    notify("device" if source == "device" else "incident",
           f"新工单 {tid} · {PRIORITY_CN[priority]}",
           [f"类型：{type_}", f"地点：{addr}", f"来源：{SOURCE_CN.get(source, source)}",
            f"接警：{t['createdClock']}", f"时限：{SLA_TICKS[priority] * STEP_MIN} 分钟内到场"],
           priority)
    return t


def assign_ticket(t, g):
    """把待派工单交给一个警组，进入前往状态。"""
    dist = abs(group_base_idx(g) - t["idx"])
    eta = max(1, min(6, 1 + dist // 15))
    t.update(status="enroute", eta=eta, group=g["id"], groupName=g["name"],
             dueTick=STATE["tick"] + int(t.get("sla") or SLA_TICKS[t["priority"]]))
    g.update(status="enroute", station=t["sid"], taskId=t["id"], eta=eta, post=None)
    log(f"派单 {t['id']}：{g['name']} 前往 {t['addr']}（预计 {eta * STEP_MIN} 分钟到场）", "dispatch")
    if t["priority"] == 1:
        notify("dispatch", f"紧急工单 {t['id']} 已派警",
               [f"类型：{t['type']}", f"地点：{t['addr']}", f"警组：{g['name']}（{g.get('car', '—')}）",
                f"预计到场：{eta * STEP_MIN} 分钟"], t["priority"])
    return t


def send_task(g, hot, zone, manual=False):
    """自动/手动派警：现场生成一张工单，直接进入前往状态。"""
    dist = abs(group_base_idx(g) - hot["idx"])
    eta = max(1, min(6, 1 + dist // 15))
    pri = 1 if hot["prob"] >= 60 else (2 if hot["prob"] >= 45 else 3)
    STATE["seq"] += 1
    tid = f"GD{STATE['day']:02d}{STATE['seq']:03d}"
    task = {
        "id": tid, "sid": hot["sid"], "idx": hot["idx"], "line": hot["line"],
        "level": hot["level"], "levelKey": hot["levelKey"],
        "group": g["id"], "groupName": g["name"],
        "status": "enroute", "eta": eta, "remain": ONSITE_TICKS,
        "created": STATE["minutes"], "createdClock": clock_str(),
        "arrived": None, "arrivedClock": "", "closed": None, "closedClock": "",
        "zone": zone, "manual": manual,
        "source": "manual" if manual else "auto", "type": "拥堵疏导",
        "priority": pri, "sla": SLA_TICKS[pri],
        "dueTick": STATE["tick"] + SLA_TICKS[pri], "createdTick": STATE["tick"],
        "arrivedTick": None, "closedTick": None, "escalated": 0, "result": "",
        "addr": f"{hot['line']}{hot['sid']} 附近",
        "caller": "手动改派" if manual else "系统自动派警",
    }
    STATE["tasks"].insert(0, task)
    g.update(status="enroute", station=hot["sid"], taskId=tid, eta=eta, post=None)
    span = ""
    if len(zone) > 1:
        first = next(r["sid"] for r in ROADS if r["idx"] == min(zone))
        last = next(r["sid"] for r in ROADS if r["idx"] == max(zone))
        span = f"，负责 {first}–{last} 共 {len(zone)} 道路"
    log(f"{'手动改派' if manual else '派单'} {tid}：{g['name']} 前往 "
        f"{hot['line']}{hot['sid']}（{hot['level']}，{hot['prob']}%）{span}", "dispatch")
    if manual or pri == 1:
        notify("dispatch", f"{'手动改派' if manual else '紧急派单'} {tid}",
               [f"地点：{task['addr']}", f"警组：{g['name']}（{g.get('car', '—')}）",
                f"路况：{hot['level']}，拥堵概率 {hot['prob']}%"], pri)
    return task


def pick_result(t):
    pool = RESULTS.get(t.get("type"), ["处置完毕，恢复正常"])
    rng = random.Random(sum(ord(c) for c in str(t.get("id", ""))))
    return rng.choice(pool)


def simulate_incidents(stations):
    """模拟 110 接警 / 视频巡查 / 路面巡逻上报，每 30 分钟可能来一两单。"""
    hour = STATE["minutes"] / 60.0
    peak = (7 <= hour < 9) or (17 <= hour < 19)
    rng = random.Random(STATE["tick"] * 7919 + STATE["day"] * 131 + len(STATE["tasks"]))
    p = 0.85 if peak else (0.5 if 6 <= hour < 22 else 0.12)
    pending = [t for t in STATE["tasks"] if t["status"] == "pending"]
    if len(pending) >= 6:
        return
    n = 0
    if rng.random() < p:
        n = 2 if (peak and rng.random() < 0.35) else 1
    juris = set(STATE["jurisdiction"])
    roads = [r for r in ROADS if r["idx"] in juris]
    hot = [s for s in stations if s["idx"] in juris and s["prob"] >= 30]
    if not roads:
        return
    for _ in range(n):
        kinds = [k for k, pr, hp, op in INCIDENT_TYPES]
        weights = [(hp if peak else op) for k, pr, hp, op in INCIDENT_TYPES]
        typ = rng.choices(kinds, weights=weights, k=1)[0]
        pri = next(pr for k, pr, hp, op in INCIDENT_TYPES if k == typ)
        if typ == "交通事故" and peak and rng.random() < 0.35:
            pri = 1
        if hot and rng.random() < 0.6:
            st = rng.choice(hot)
            idx, level = st["idx"], st["level"]
        else:
            r = rng.choice(roads)
            idx = r["idx"]
            level = next((s["level"] for s in stations if s["idx"] == idx), "缓行")
        road = next(r for r in ROADS if r["idx"] == idx)
        landmark = rng.choice(LANDMARKS)
        source = ("110" if typ in ("交通事故", "群众求助", "违停处置")
                  else ("video" if typ == "车辆故障" else "patrol"))
        caller = rng.choice([f"群众 138****{rng.randint(0, 9999):04d}", "122 指挥中心转接",
                             "路面巡逻民警", "视频巡查员"])
        new_ticket(source, typ, pri, idx, f"{road['line']}{road['sid']}（{landmark}）",
                   caller, level=level)


def dispatch(stations):
    """按 AI 偏好派警：先保每个拥堵段有人，再按严重程度和重点路段加人。
    警力不足时一名警员负责一整段；偏好"保警力"时始终留一部分组不出警。
    """
    if not stations:
        return
    policy = STATE.get("policy") or policy_of(AI)

    # 第一优先：接警 / 设备告警产生的待派工单，按优先级和接警先后占用空闲警组
    pending = sorted([t for t in STATE["tasks"] if t["status"] == "pending"],
                     key=lambda t: (t.get("priority", 3), t.get("createdTick", 0), t["id"]))
    for t in pending:
        idle_now = available_groups()
        if not idle_now:
            break
        g = min(idle_now, key=lambda x: abs(group_base_idx(x) - t["idx"]))
        assign_ticket(t, g)

    # 重点保障：先把 focus 道路垫到最多 3 组，再按均衡覆盖铺其余道路
    focus = [int(x) for x in (policy.get("focus") or []) if str(x).isdigit()]
    if focus:
        reserve = int(policy.get("reserveGroups") or 0)
        for f in focus:
            hot = next((s for s in stations if s["idx"] == f), None)
            if hot is None or hot["prob"] < 45:
                continue
            while len(available_groups()) > reserve and len([t for t in active_tasks()
                    if f in (t.get("zone") or [t["idx"]])]) < 3:
                g = min(available_groups(), key=lambda x: abs(
                    (x["post"] if x.get("post") is not None else x["home"]) - f))
                send_task(g, hot, [f])

    areas = hot_areas(stations)
    active = active_tasks()
    idle = available_groups()
    reserve = int(policy.get("reserveGroups") or 0)
    cover_max = int(policy.get("coverMax") or COVER_MAX)

    for rnd in range(1, int(policy.get("maxPerArea") or MAX_PER_AREA) + 1):
        for a in areas:
            if a["demand"] < rnd:
                continue
            ids = set(a["ids"])
            here = [t for t in active if t["idx"] in ids]
            if len(here) >= rnd:
                continue
            # 先按覆盖情况补人；但达到保留数就停手，留机动警力
            if len(idle) <= reserve:
                return
            covered = set()
            for t in here:
                covered |= set(coverage_of(t))
            zone = choose_zone(a, covered, span=cover_max)
            hot = max([s for s in a["stations"] if s["idx"] in zone],
                      key=lambda s: s["prob"])
            g = min(idle, key=lambda x: abs(
                (x["post"] if x.get("post") is not None else x["home"]) - hot["idx"]))
            idle.remove(g)
            active.append(send_task(g, hot, zone))



def plan_standby(stations):
    """用模型预测 1 小时后可能拥堵的地方，把还没出警的警组预置到附近待命。
    待命门槛和力度受 AI 偏好影响：越倾向"提前预派"，越愿意提前占位。
    """
    policy = STATE.get("policy") or policy_of(AI)
    threshold = float(policy.get("standbyProb") or STANDBY_PROB)
    juris = set(STATE["jurisdiction"])
    idle = available_groups()
    if not idle:
        return
    ahead = STATE["minutes"] + STANDBY_AHEAD * STEP_MIN
    roads = {r["idx"]: r for r in ROADS if r["idx"] in juris}
    covered = set()
    for t in active_tasks():
        covered |= set(coverage_of(t))

    cand = []
    for idx, r in roads.items():
        if idx in covered:
            continue
        p = forecast_prob(r, ahead)
        if p >= threshold:
            cand.append((p, idx))
    cand.sort(reverse=True)

    taken = set()
    for g in idle:                       # 原来的待命点还有效就保留，避免来回折腾
        post = g.get("post")
        if post is None or post not in roads:
            g["post"] = None
            continue
        p = forecast_prob(roads[post], ahead)
        if p >= threshold - 5 and post not in covered:
            taken.add(post)
        else:
            g["post"] = None

    free = [g for g in idle if g.get("post") is None]
    for p, idx in cand:
        if not free or idx in taken or idx in covered:
            continue
        g = min(free, key=lambda x: abs(x["home"] - idx))
        g["post"] = idx
        free.remove(g)
        taken.add(idx)


def advance_tasks(stations):
    by_idx = {s["idx"]: s for s in stations}
    prob_of = {s["idx"]: s["prob"] for s in stations}
    groups = {g["id"]: g for g in STATE["groups"]}

    for t in list(STATE["tasks"]):
        if t["status"] in ("done", "cancel"):
            continue
        g = groups.get(t.get("group")) if t.get("group") else None

        if t["status"] == "enroute" and g:
            t["eta"] -= 1
            g["eta"] = t["eta"]
            auto_source = t.get("source", "auto") in ("auto", "")
            if prob_of.get(t["idx"], 0) < 14 and auto_source and not t.get("manual"):
                t["status"] = "cancel"
                t["result"] = "路况缓解，自动撤单"
                t["closed"] = STATE["minutes"]
                t["closedClock"] = clock_str()
                t["closedTick"] = STATE["tick"]
                g.update(status="returning", remain=RETURN_TICKS)
                by_idx[t["idx"]]["assigned"] = max(0, by_idx[t["idx"]]["assigned"] - 1)
                ensure_station(t["idx"])["assigned"] = by_idx[t["idx"]]["assigned"]
                log(f"{t['id']} 撤单：{t['sid']} 路况已缓解，{t['group']} 返回待命", "cancel")
            elif t["eta"] <= 0:
                t["status"] = "onsite"
                t["arrived"] = STATE["minutes"]
                t["arrivedClock"] = clock_str()
                t["arrivedTick"] = STATE["tick"]
                g["status"] = "onsite"
                late = t["arrivedTick"] > t.get("createdTick", 0) + t.get("sla", 3)
                log(f"{t['id']} 到场：{t['group']} 已在 {t['sid']} 现场处置"
                    + ("（超时到场）" if late else ""), "arrive")
        elif t["status"] == "onsite" and g:
            t["remain"] -= 1
            if t["remain"] <= 0:
                t["status"] = "done"
                t["result"] = pick_result(t)
                t["closed"] = STATE["minutes"]
                t["closedClock"] = clock_str()
                t["closedTick"] = STATE["tick"]
                g.update(status="returning", remain=RETURN_TICKS)
                g["done"] = int(g.get("done", 0)) + 1
                by_idx[t["idx"]]["assigned"] = max(0, by_idx[t["idx"]]["assigned"] - 1)
                ensure_station(t["idx"])["assigned"] = by_idx[t["idx"]]["assigned"]
                log(f"{t['id']} 完结：{t['groupName']} 在 {t['addr']} {t['result']}", "done")
                if t.get("priority") == 1:
                    notify("done", f"紧急工单 {t['id']} 处置完毕",
                           [f"地点：{t['addr']}", f"警组：{t['groupName']}",
                            f"结果：{t['result']}", f"时间：{t['closedClock']}"], 1)

        # 超时升级：待派或前往超过时限，就升一级，最多升 3 次
        if t["status"] in ("pending", "enroute") and t.get("escalated", 0) < 3:
            if STATE["tick"] > t.get("dueTick", STATE["tick"]):
                old = t.get("priority", 3)
                t["priority"] = max(1, old - 1)
                t["escalated"] = t.get("escalated", 0) + 1
                t["sla"] = SLA_TICKS[t["priority"]]
                t["dueTick"] = STATE["tick"] + t["sla"]
                if t["priority"] != old:
                    text = (f"{t['id']} 超时升级：{t['type']} 由 P{old} 升为 P{t['priority']}"
                            f"，请优先处置（{t['addr']}）")
                else:
                    text = f"{t['id']} 再次超时：已是 P1，已通报值班领导（{t['addr']}）"
                log(text, "alarm")
                notify("overdue", f"工单超时 {t['id']}",
                       [f"类型：{t['type']}", f"地点：{t['addr']}",
                        f"当前优先级：{PRIORITY_CN[t['priority']]}",
                        f"已升级 {t['escalated']} 次"], t["priority"])

    for g in STATE["groups"]:
        if g["status"] == "returning":
            g["remain"] -= 1
            if g["remain"] <= 0:
                g.update(status="idle", station=None, taskId=None, remain=0)


def tick():
    STATE["minutes"] += STEP_MIN
    if STATE["minutes"] >= 24 * 60:
        STATE["minutes"] = 0
        STATE["day"] += 1
        STATE["dayType"] = day_type_at(STATE.get("startDate") or date.today().isoformat(),
                                       STATE["day"] - 1)
        log(f"进入第 {STATE['day']} 天（{DAY_TYPE_CN.get(STATE['dayType'], '工作日')}），班次交接", "info")
    STATE["tick"] += 1
    stations = compute_stations()
    advance_tasks(stations)
    simulate_incidents(stations)      # 模拟接警，生成待派工单
    recompute_coverage(stations)     # 先把"谁管哪段"算清楚
    dispatch(stations)               # 先派急单，再按均衡覆盖补人
    recompute_coverage(stations)
    plan_standby(stations)           # 剩余警力去预测热点预置待命
    STATE["lastStations"] = stations
    active = [t for t in STATE["tasks"] if t["status"] in ("enroute", "onsite")]
    STATE["kpiHistory"] = (STATE["kpiHistory"] + [{
        "t": STATE["minutes"], "cong": sum(1 for s in stations if s["prob"] >= 45),
        "active": len(active),
    }])[-48:]
    return stations


def snapshot():
    stations = STATE.get("lastStations") or compute_stations()
    managed = set(STATE["jurisdiction"])
    for s in stations:                      # 警力占用以最新派单结果为准
        s["assigned"] = ensure_station(s["idx"])["assigned"]
        s["managed"] = s["idx"] in managed
    active = [t for t in STATE["tasks"] if t["status"] in ("enroute", "onsite")]
    pending = [t for t in STATE["tasks"] if t["status"] == "pending"]
    done = [t for t in STATE["tasks"] if t["status"] == "done"]
    idle = [g for g in STATE["groups"] if g.get("status") == "idle"]
    available = available_groups()
    demand = sum(s["need"] for s in stations if s["idx"] in managed)
    onsite = [t for t in active if t["status"] == "onsite"]
    arrive = [max(0, (t["arrived"] or 0) - t["created"]) for t in STATE["tasks"] if t["arrived"]]
    alarms = [s for s in stations if s["detected"] and s["idx"] in managed]
    hour = STATE["minutes"] // 60

    # 预测热点：用训练好的整体规律模型看 1 小时后哪里可能堵，给待命和提前布警用
    ahead_min = STATE["minutes"] + STANDBY_AHEAD * STEP_MIN
    road_by_idx = {r["idx"]: r for r in ROADS}
    for s in stations:
        r = road_by_idx.get(s["idx"])
        if r:
            s["prob1h"] = round(forecast_prob(r, STATE["minutes"] + 60), 1)
    pts = sorted(((forecast_prob(r, ahead_min), r) for r in ROADS if r["idx"] in managed),
                 key=lambda x: -x[0])[:6]
    forecast = {
        "source": "历史画像（道路 × 时段 × 天气 × 日期类型）",
        "ahead": f"{STANDBY_AHEAD * STEP_MIN} 分钟后",
        "points": [{"sid": r["sid"], "line": r["line"], "prob": round(p, 1)} for p, r in pts],
    }

    # 给前端补上"预置待命点"的道路编号和预测概率
    groups = []
    for g in STATE["groups"]:
        gg = dict(g)
        post = g.get("post")
        if post is not None and post in road_by_idx:
            gg["postSid"] = road_by_idx[post]["sid"]
            gg["postProb"] = round(forecast_prob(road_by_idx[post], ahead_min), 1)
        # 老任务没有资源台账字段，这里补齐，回看时也能看到车辆和警员
        n = int(g["id"].split("-")[-1]) if g["id"].split("-")[-1].isdigit() else 1
        gg["car"] = g.get("car") or f"警A·{n:03d}"
        gg["carStatus"] = g.get("carStatus") or "正常"
        gg["officers"] = g.get("officers") or [
            OFFICER_NAMES[(n * 2 - 2) % len(OFFICER_NAMES)],
            OFFICER_NAMES[(n * 2 - 1) % len(OFFICER_NAMES)]]
        gg["onDuty"] = g.get("onDuty", True)
        gg["dutyNote"] = g.get("dutyNote") or ("在岗" if gg["onDuty"] else "轮休")
        gg["shift"] = g.get("shift") or "白班"
        gg["available"] = group_available(gg)
        groups.append(gg)

    snap_tasks = ([t for t in STATE["tasks"] if t["status"] in ("pending", "enroute", "onsite")]
                  + [t for t in STATE["tasks"] if t["status"] not in ("pending", "enroute", "onsite")])[:48]
    ticket_summary = {"total": len(STATE["tasks"]),
                      "overdue": sum(1 for t in STATE["tasks"] if t.get("escalated")),
                      "bySource": {}}
    for t in STATE["tasks"]:
        ticket_summary[t["status"]] = ticket_summary.get(t["status"], 0) + 1
        src = t.get("source") or "auto"
        ticket_summary["bySource"][src] = ticket_summary["bySource"].get(src, 0) + 1

    return {
        "taskId": STATE.get("taskId", ""),
        "taskName": STATE.get("taskName", ""),
        "status": STATE.get("taskStatus", "running"),
        "tick": STATE["tick"],
        "totalTicks": STATE["tick"],
        "startMinutes": STATE.get("startMinutes", 6 * 60),
        "clock": f"{hour:02d}:{STATE['minutes'] % 60:02d}",
        "day": STATE["day"],
        "token": STATE["token"],
        "jurisdiction": STATE["jurisdiction"],
        "groupCount": len(STATE["groups"]),
        "policy": copy.deepcopy(STATE.get("policy") or policy_of(AI, len(STATE["groups"]))),
        "weather": WEATHER_CN[weather_at(hour)],
        "weatherRaw": weather_at(hour),
        "durationTicks": int(STATE.get("durationTicks") or 0),
        "remainingTicks": (max(0, int(STATE["durationTicks"]) - STATE["tick"])
                           if STATE.get("durationTicks") else None),
        "deviceDetect": True,
        "deviceDemo": WEIFANG,
        "weatherSource": STATE.get("weatherSource", "manual"),
        "weatherUpdated": WEATHER_LIVE.get("at", ""),
        "dayType": STATE.get("dayType", "workday"),
        "dayTypeCn": DAY_TYPE_CN.get(STATE.get("dayType", "workday"), "工作日"),
        "playing": STATE["playing"],
        "kpi": {
            "congested": sum(1 for s in stations if s["prob"] >= 30 and s["idx"] in managed),
            "severe": sum(1 for s in stations if s["prob"] >= 50 and s["idx"] in managed),
            "demand": demand,
            "assigned": len(active),
            "idle": len(available),
            "onsite": len(onsite),
            "pending": len(pending),
            "onDuty": sum(1 for g in STATE["groups"] if g.get("onDuty", True)),
            "available": len(available),
            "overdue": sum(1 for t in STATE["tasks"] if t.get("escalated")),
            "tickets": len(STATE["tasks"]),
            "doneToday": len(done),
            "avgArrive": round(sum(arrive) / len(arrive)) if arrive else 0,
            "faults": len(alarms),
        },
        "stations": stations,
        "groups": groups,
        "forecast": forecast,
        "tasks": snap_tasks,
        "ticketSummary": ticket_summary,
        "events": STATE["events"][:50],
        "alarms": [{"sid": s["sid"], "line": s["line"], "fault": s["fault"],
                    "health": s["health"], "key": s["detected"]} for s in alarms],
        "trend": STATE["kpiHistory"],
    }


# ===== 任务工作台：新建 / 打开 / 推进 / 回看 / 归档 =====

def default_name(lines, count):
    scope = "全线" if len(lines) > 1 else (lines[0] if lines else "全线")
    return f"{scope} · {count} 组"


def task_meta(t):
    """任务列表用的摘要：不把 86 条道路全塞进去。"""
    snap = t["ticks"][-1] if t.get("ticks") else None
    kpi = (snap or {}).get("kpi") or {}
    events = (snap or {}).get("events") or []
    return {
        "id": t["id"], "name": t["name"], "lines": t["lines"],
        "groupCount": t["groupCount"], "status": t["status"],
        "createdAt": t["createdAt"],
        "clock": (snap or {}).get("clock", "06:00"),
        "day": (snap or {}).get("day", 1),
        "tick": total_ticks(t),
        "totalTicks": total_ticks(t),
        "startClock": clock_at((t.get("state") or {}).get("startMinutes", 6 * 60), 1),
        "kpi": kpi,
        "lastEvent": events[0]["text"] if events else "",
        "snapshots": len(t.get("ticks") or []),
        "durationTicks": int((t.get("state") or {}).get("durationTicks") or 0),
    }


def _log_task_policy(policy):
    """在事件流里留一句，方便回看时解释"为什么这样布警"。"""
    try:
        label = policy.get("presetLabel") or "自定义"
        focus = policy.get("focus") or []
        extra = f"，重点 {len(focus)} 道路" if focus else ""
        log(f"AI 布警偏好：{label}（集中度 {policy.get('bias'):.2f}、"
            f"待命倾向 {policy.get('standby'):.2f}、保留 {policy.get('reserve'):.2f}）{extra}", "info")
    except Exception:
        pass


def _make_group(i, count, jurisdiction):
    """补一个警组（用于布置后调整警力数），字段与 new_state 保持一致。"""
    teams = ["一中队", "二中队", "三中队", "四中队"]
    home = jurisdiction[min(len(jurisdiction) - 1,
                            int(round((i + 0.5) * len(jurisdiction) / max(1, count))))]
    off_duty = False
    return {
        "id": f"QG-{i + 1:02d}",
        "name": f"{teams[i % 4]}·第{i // 4 + 1}警组",
        "home": home,
        "status": "idle", "station": None, "taskId": None,
        "eta": 0, "remain": 0, "done": 0, "post": None,
        "car": f"警A·{i + 1:03d}", "carStatus": "正常",
        "officers": [OFFICER_NAMES[(i * 2) % len(OFFICER_NAMES)],
                     OFFICER_NAMES[(i * 2 + 1) % len(OFFICER_NAMES)]],
        "onDuty": not off_duty, "dutyNote": "在岗",
        "shift": "白班" if i % 5 != 4 else "夜班",
    }


def create_task(name, lines, groups, ai=None, start_minutes=None, duration_hours=None):
    global STATE, SEQ
    lines = [x for x in (lines or []) if x in ("城区道路", "高速外围")] or ["城区道路", "高速外围"]
    try:
        count = int(groups or GROUP_COUNT)
    except (TypeError, ValueError):
        count = GROUP_COUNT
    count = max(4, min(40, count))
    allowed = [r["idx"] for r in ROADS if r["line"] in lines]

    cfg = AI
    if isinstance(ai, dict) and ai:
        merged = copy.deepcopy(AI)
        for key in ("preset", "bias", "standby", "reserve", "focus", "note"):
            if key in ai:
                merged[key] = ai[key]
        cfg = normalize_ai(merged)
    policy = policy_of(cfg, count)

    SEQ += 1
    tid = f"T{SEQ:03d}"
    name = (name or "").strip()[:40] or default_name(lines, count)

    st = new_state(group_count=count, jurisdiction=allowed, policy=policy,
                   start_minutes=start_minutes)
    try:
        dur_h = float(duration_hours or 0)
    except (TypeError, ValueError):
        dur_h = 0
    st["durationTicks"] = max(0, int(round(dur_h * 60 / STEP_MIN)))  # 0 = 不设上限
    st["taskId"], st["taskName"], st["taskStatus"] = tid, name, "running"
    STATE = st
    _log_task_policy(policy)
    log(f"任务创建：{name} · 辖区 {'+'.join(lines)} · {count} 个警组待命", "info")
    log(f"任务从 {clock_at(st['startMinutes'])} 开始，可一直运行，结束后手动归档", "info")
    notify("newTask", "新建值守任务",
           [f"名称：{name}", f"编号：{tid}", f"辖区：{' + '.join(lines)}",
            f"警力：{count} 个警组", f"创建时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}"], 3)
    st["lastStations"] = compute_stations(detect=False)   # 添加时刻的初始画面

    t = {
        "id": tid, "name": name, "lines": lines, "groupCount": count,
        "status": "running",
        "createdAt": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "state": st,
        "policy": policy,
        "ticks": [copy.deepcopy(snapshot())],   # 下标 = 第几个时段，0 就是任务开始时刻
    }
    TASKS[tid] = t
    save_task(t, ticks=True)
    return t


def record_tick(t):
    """推进一个时段，并把这一刻的完整画面追加进历史；不设固定结束时间。"""
    global STATE
    STATE = t["state"]
    tick()
    dur = int(STATE.get("durationTicks") or 0)
    if dur and t["status"] == "running" and STATE["tick"] >= dur:
        t["status"] = "done"
        STATE["taskStatus"] = "done"
        log(f"任务已到设定时长（{dur} 个时段），自动归档", "info")
    snap = copy.deepcopy(snapshot())
    t["ticks"].append(snap)
    _append_tick(t, snap)
    # 只保留最近 MAX_TICKS 个时段，超了成批裁掉，避免长期运行内存和回放文件无限涨
    if len(t["ticks"]) > MAX_TICKS + 48:
        cut = len(t["ticks"]) - MAX_TICKS
        t["ticks"] = t["ticks"][cut:]
        t["tickBase"] = t.get("tickBase", 0) + cut
        _write_ticks(t)
    _write_meta(t)
    return snap


def _task_paths(tid):
    return RECORD_DIR / f"{tid}.json", RECORD_DIR / f"{tid}.ticks.jsonl"


def _task_meta_disk(t):
    return {k: t.get(k) for k in
            ("id", "name", "lines", "groupCount", "status", "createdAt", "state", "policy",
             "tickBase")}


def _atomic_write(path, text):
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_meta(t):
    meta_path, _ = _task_paths(t["id"])
    _atomic_write(meta_path, json.dumps(_task_meta_disk(t), ensure_ascii=False, separators=(",", ":")))


def _write_ticks(t):
    _, ticks_path = _task_paths(t["id"])
    lines = "".join(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + "\n"
                    for s in (t.get("ticks") or []))
    _atomic_write(ticks_path, lines)


def _append_tick(t, snap):
    _, ticks_path = _task_paths(t["id"])
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    with ticks_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(snap, ensure_ascii=False, separators=(",", ":")) + "\n")


def total_ticks(t):
    """回放总时段数（含被裁掉的历史偏移）。"""
    return max(0, int(t.get("tickBase") or 0) + len(t.get("ticks") or []) - 1)


def save_task(t, ticks=False):
    _write_meta(t)
    if ticks:
        _write_ticks(t)


def save_records():
    """只写任务元数据；回放快照按追加写，不再整份重写。"""
    for t in list(TASKS.values()):
        _write_meta(t)


def load_records():
    global TASKS, SEQ
    TASKS = {}
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    loaded = False
    for meta_path in sorted(RECORD_DIR.glob("*.json")):
        try:
            t = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not t.get("id") or not t.get("state"):
            continue
        _, ticks_path = _task_paths(t["id"])
        ticks = []
        if ticks_path.exists():
            try:
                for line in ticks_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line:
                        ticks.append(json.loads(line))
            except (OSError, ValueError):
                ticks = []
        if not ticks:
            continue
        t["ticks"] = ticks
        t.setdefault("tickBase", 0)
        TASKS[t["id"]] = t
        loaded = True
    if not loaded:
        _migrate_legacy_records()
    nums = [int(k[1:]) for k in TASKS if k[1:].isdigit()]
    SEQ = max(nums or [0])


def _migrate_legacy_records():
    """把旧的单文件记录拆成每任务两份文件，然后把旧文件改名留底。"""
    global TASKS
    if not RECORD_FILE.exists():
        return
    try:
        data = json.loads(RECORD_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for t in data.get("tasks", []):
        if not t.get("ticks") or not t.get("state"):
            continue
        t.setdefault("tickBase", 0)
        TASKS[t["id"]] = t
        _write_meta(t)
        _write_ticks(t)
    try:
        RECORD_FILE.rename(RECORD_FILE.with_name(RECORD_FILE.name + ".bak"))
    except OSError:
        pass


# ===== AI 布警助手：本地规则 + 可选大模型 =====

SID2IDX = {r["sid"]: r["idx"] for r in ROADS}
IDX2SID = {r["idx"]: r["sid"] for r in ROADS}
CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}


def cn_int(text):
    """把“16”“十六”“二十”都转成整数。"""
    text = str(text or "").strip()
    if text.isdigit():
        return int(text)
    if "十" in text:
        left, _, right = text.partition("十")
        tens = CN_DIGITS.get(left, 1) if left else 1
        ones = CN_DIGITS.get(right, 0) if right else 0
        return tens * 10 + ones
    return CN_DIGITS.get(text, 0)


def _sid_num(token):
    m = re.fullmatch(r"[Ss]?0*(\d{1,3})", str(token).strip())
    if not m:
        return None
    n = int(m.group(1))
    return n if 1 <= n <= len(ROADS) else None


def parse_ai_text(text):
    """从大白话里抽辖区、警力、重点道路和三个偏好；只返回真正说到的字段。"""
    raw = str(text or "")
    out = {}

    lines = []
    if re.search(r"全线|两条|全部道路|所有道路", raw):
        lines = ["城区道路", "高速外围"]
    else:
        if re.search(r"城区道路|一线|1号线|第一条", raw):
            lines.append("城区道路")
        if re.search(r"高速外围|二线|2号线|第二条", raw):
            lines.append("高速外围")
    if lines:
        out["lines"] = lines

    # 警力：16 组 / 十六个警组 / 投入 20 人
    m = re.search(r"(\d{1,2}|[一二两三四五六七八九十]+)\s*(?:个|名)?\s*(?:警组|组|警力|人)", raw)
    if m:
        n = cn_int(m.group(1))
        if 4 <= n <= 40:
            out["groups"] = n

    # 重点道路：S021-S030、S021 到 S030、道路 21~30
    focus = []
    for a, b in re.findall(r"[Ss]?0*(\d{1,3})\s*(?:-|~|—|到|至)\s*[Ss]?0*(\d{1,3})", raw):
        x, y = _sid_num(a), _sid_num(b)
        if x is not None and y is not None:
            lo, hi = sorted((x, y))
            focus.extend(range(lo, hi + 1))
    for token in re.findall(r"[Ss]0*(\d{1,3})", raw):
        i = _sid_num(token)
        if i is not None:
            focus.append(i)
    if re.search(r"道路\s*0*(\d{1,3})", raw):
        for token in re.findall(r"道路\s*0*(\d{1,3})", raw):
            i = _sid_num(token)
            if i is not None:
                focus.append(i)
    # 潍坊道路名：直接在大白话里出现路名就纳入重点
    for r in ROADS:
        if r["sid"] and r["sid"] in raw:
            focus.append(r["idx"])
    if focus:
        out["focus"] = sorted(set(focus))

    bias = None
    if re.search(r"不集中|别都堆|别集中|不要堆|不要集中", raw):
        bias = 0.25
    elif re.search(r"均匀|平均|摊开|分散|每段都|都有人", raw):
        bias = 0.25
    elif re.search(r"集中|重点|优先保|堆|压上去|重点段", raw):
        bias = 0.85
    if bias is not None:
        out["bias"] = bias

    standby = None
    if re.search(r"提前|预派|预置|前置|待命|早点去", raw):
        standby = 0.85
    if re.search(r"不提前|别提前|不要预|现场|就近|守在|驻地", raw):
        standby = 0.2
    if standby is not None:
        out["standby"] = standby

    reserve = None
    if re.search(r"保留|留几组|留点|机动|不出警|应急", raw):
        reserve = 0.5
    if re.search(r"全投|都派|不要留|不留", raw):
        reserve = 0.05
    if reserve is not None:
        out["reserve"] = reserve

    if "保守" in raw:
        out["preset"] = "conservative"
    elif "提前" in raw and "预派" in raw:
        out["preset"] = "standby"
    elif "均匀" in raw:
        out["preset"] = "balanced"

    m = re.search(r"任务名(?:叫|为)?[:：]?\s*([^\n，。;；]{2,30})", raw)
    if not m:
        m = re.search(r"“([^”]{2,30})”", raw)
    if m:
        out["name"] = m.group(1).strip()
    return out


def policy_text(bias, standby, reserve):
    b = "偏均匀" if bias < 0.4 else ("偏集中" if bias > 0.65 else "均衡")
    s = "偏提前待命" if standby > 0.65 else ("偏现场处置" if standby < 0.35 else "待命和现场兼顾")
    r = "多留机动" if reserve >= 0.45 else ("不保留" if reserve <= 0.1 else "留少量机动")
    return f"{b}、{s}、{r}"


def llm_request(messages, llm, timeout=25):
    """调用 OpenAI 兼容接口；Key 只从前端本次请求传入，不落盘。失败返回 None。"""
    if not isinstance(llm, dict) or not llm.get("enabled") or not llm.get("apiKey"):
        return None
    base = str(llm.get("baseUrl") or "").strip().rstrip("/")
    model = str(llm.get("model") or "").strip()
    if not base.startswith(("http://", "https://")) or not model:
        return None
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.2,
    }).encode("utf-8")
    req = urllib.request.Request(
        base + "/chat/completions", data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {llm.get('apiKey')}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return (body.get("choices") or [{}])[0].get("message", {}).get("content")
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, KeyError):
        return None


def public_ai():
    cfg = normalize_ai(AI)
    cfg["policyPreview"] = policy_of(cfg, GROUP_COUNT)
    cfg["presets"] = {k: dict(v, key=k) for k, v in AI_PRESETS.items()}
    return cfg


@app.get("/api/ai/settings")
def api_ai_settings():
    with LOCK:
        return jsonify(public_ai())


@app.post("/api/ai/settings")
def api_ai_save():
    data = request.get_json(silent=True) or {}
    with LOCK:
        cfg = normalize_ai(data)
        cfg["memory"] = normalize_ai({"memory": data.get("memory")})["memory"]
        save_ai(cfg)
        return jsonify(public_ai())


@app.post("/api/ai/memory")
def api_ai_memory():
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "add")
    with LOCK:
        cfg = normalize_ai(AI)
        mem = cfg["memory"]
        if action == "add":
            text = str(data.get("text") or "").strip()[:160]
            rule = data.get("rule") if isinstance(data.get("rule"), dict) else {}
            if not text:
                return jsonify({"error": "缺少建议内容"}), 400
            if any(x["text"] == text for x in mem):
                return jsonify(public_ai())
            mem.insert(0, {
                "id": secrets.token_hex(4), "text": text, "rule": rule,
                "source": str(data.get("source") or "回看诊断")[:60],
                "createdAt": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "enabled": True,
            })
        elif action == "toggle":
            for x in mem:
                if x["id"] == data.get("id"):
                    x["enabled"] = not x["enabled"]
        elif action == "delete":
            cfg["memory"] = [x for x in mem if x["id"] != data.get("id")]
        else:
            return jsonify({"error": "未知操作"}), 400
        save_ai(cfg)
        return jsonify(public_ai())


def _merge_slots(slots, parsed):
    out = dict(slots or {})
    for key, value in (parsed or {}).items():
        if key in ("lines", "focus"):
            if value:
                out[key] = value
        elif value not in (None, ""):
            out[key] = value
    return out


@app.post("/api/ai/parse")
def api_ai_parse():
    """把设置里的自然语言翻译成偏好参数，只回显，不直接保存。"""
    data = request.get_json(silent=True) or {}
    parsed = parse_ai_text(str(data.get("text") or ""))
    out = {k: parsed[k] for k in ("bias", "standby", "reserve", "focus") if k in parsed}
    bits = []
    if "bias" in out:
        bits.append("更" + ("集中" if out["bias"] > 0.6 else "均匀"))
    if "standby" in out:
        bits.append("更" + ("愿意提前待命" if out["standby"] > 0.6 else "倾向现场处置"))
    if "reserve" in out:
        bits.append("保留更多机动" if out["reserve"] >= 0.4 else "尽量全部投入")
    if out.get("focus"):
        bits.append(f"重点 {len(out['focus'])} 道路")
    reply = ("我理解为：" + "、".join(bits) + "。") if bits else "没太听出偏好，可以试试“尽量均匀”“提前待命”“重点保民生东街”。"
    return jsonify({"parsed": out, "reply": reply})


@app.post("/api/ai/test")
def api_ai_test():
    """测试大模型连通性；Key 只在本次请求里用。"""
    data = request.get_json(silent=True) or {}
    content = llm_request([{"role": "user", "content": "只回复两个字：可用"}],
                          data.get("llm") or {}, timeout=15)
    return jsonify({"ok": bool(content), "reply": (content or "")[:100]})


@app.post("/api/ai/chat")
def api_ai_chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages") or []
    slots = data.get("slots") if isinstance(data.get("slots"), dict) else {}
    llm = data.get("llm") if isinstance(data.get("llm"), dict) else {}
    text = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
    parsed = parse_ai_text(text)
    slots = _merge_slots(slots, parsed)

    lines = [x for x in (slots.get("lines") or []) if x in ("城区道路", "高速外围")]
    groups = slots.get("groups")
    if not isinstance(groups, int) or not (4 <= groups <= 40):
        groups = None
    if groups is None:
        slots.pop("groups", None)

    llm_used = False
    reply = ""
    if llm.get("enabled") and llm.get("apiKey"):
        sys_prompt = (
            "你是交警警力调度助手。用中文、口语化、简短地回答。"
            "只输出 JSON：{\"reply\":\"给用户看的话\",\"slots\":{...}}。"
            "slots 只允许 lines(数组，取值 城区道路/高速外围)、groups(4-40 整数)、"
            "name(字符串)；不要编造道路编号，不要输出其他字段。"
            f"当前已收集：{json.dumps({'lines': lines, 'groups': groups}, ensure_ascii=False)}"
        )
        hist = [{"role": "system", "content": sys_prompt}]
        for m in messages[-8:]:
            role = m.get("role")
            if role in ("user", "assistant"):
                hist.append({"role": role, "content": str(m.get("content") or "")[:800]})
        content = llm_request(hist, llm)
        if content:
            try:
                payload = json.loads(content[content.index("{"): content.rindex("}") + 1])
                if isinstance(payload.get("slots"), dict):
                    slots = _merge_slots(slots, {k: payload["slots"][k] for k in ("lines", "groups", "name")
                                                 if k in payload["slots"]})
                if isinstance(payload.get("reply"), str):
                    reply = payload["reply"].strip()[:400]
                    llm_used = True
                lines = [x for x in (slots.get("lines") or []) if x in ("城区道路", "高速外围")]
                groups = slots.get("groups")
                if not isinstance(groups, int) or not (4 <= groups <= 40):
                    groups = None
            except (ValueError, KeyError):
                pass

    if not lines:
        ask = "先确认一下辖区：这次管城区道路、高速外围，还是只保其中一条？"
        return jsonify({"reply": reply or ask, "slots": slots, "missing": "lines", "llm": llm_used})
    if not groups:
        ask = "准备投入多少个警组？给我一个 4–40 之间的数字就行，比如“16 组”。"
        return jsonify({"reply": reply or ask, "slots": slots, "missing": "groups", "llm": llm_used})

    focus = sorted(set(int(i) for i in (slots.get("focus") or [])
                       if isinstance(i, int) and 1 <= i <= len(ROADS)))
    bias = clampf(slots.get("bias"), 0, 1, AI.get("bias", 0.5))
    standby = clampf(slots.get("standby"), 0, 1, AI.get("standby", 0.5))
    reserve = clampf(slots.get("reserve"), 0, 0.8, AI.get("reserve", 0.2))
    plan = {
        "name": str(slots.get("name") or "")[:40] or default_name(lines, groups),
        "lines": lines, "groups": groups,
        "ai": {"preset": slots.get("preset") or "custom", "bias": bias,
               "standby": standby, "reserve": reserve, "focus": focus,
               "note": "来自 AI 对话"},
        "focusLabels": [IDX2SID[i] for i in focus[:12]],
        "preference": policy_text(bias, standby, reserve),
    }
    if not reply:
        reply = (f"我理解的需求：{'、'.join(lines)}，{groups} 个警组，"
                 f"{plan['preference']}" + (f"，重点 {'、'.join(plan['focusLabels'][:6])}" if focus else "")
                 + "。方案已生成，确认后我就按这个布置。")
    return jsonify({"reply": reply, "slots": slots, "plan": plan, "llm": llm_used})


def _areas_of(snap):
    """回看诊断用：把快照里的连续拥堵道路聚成段。"""
    stations = snap.get("stations") or []
    juris = set(snap.get("jurisdiction") or [])
    areas = []
    for line in ("城区道路", "高速外围"):
        seq = sorted([s for s in stations if s.get("line") == line and s.get("idx") in juris],
                     key=lambda s: s["idx"])
        cur = []
        for s in seq:
            if s.get("prob", 0) >= 30:
                if cur and s["idx"] - cur[-1]["idx"] > 2:
                    areas.append(cur)
                    cur = []
                cur.append(s)
            elif cur:
                areas.append(cur)
                cur = []
        if cur:
            areas.append(cur)
    return areas


def diagnose_snapshot(snap):
    """只基于这一刻的真实快照算，不让模型自由发挥。"""
    kpi = snap.get("kpi") or {}
    tasks = snap.get("tasks") or []
    groups = snap.get("groups") or []
    active = [t for t in tasks if t.get("status") in ("enroute", "onsite")]
    idle = [g for g in groups if g.get("status") == "idle"]
    standby = [g for g in groups if g.get("status") == "idle" and g.get("post") is not None]
    areas = _areas_of(snap)
    covered = set()
    for t in active:
        covered |= set(t.get("zone") or [t.get("idx")])

    gaps = []
    for st in areas:
        ids = [s["idx"] for s in st]
        mx = max(s.get("prob", 0) for s in st)
        demand = 1 + (1 if mx >= 55 and len(st) >= 3 else 0) + (1 if len(st) >= COVER_MAX else 0)
        have = len([t for t in active if set(t.get("zone") or [t.get("idx")]) & set(ids)])
        if have < demand:
            gaps.append({"ids": ids, "demand": demand, "have": have,
                         "sids": [st[0].get("sid"), st[-1].get("sid")], "maxProb": mx})
    gaps.sort(key=lambda g: (g["have"] - g["demand"], -g["maxProb"]))

    long_tasks = [t for t in active if len(t.get("zone") or [t["idx"]]) >= 6]
    arrive = [max(0, (t.get("arrived") or 0) - (t.get("created") or 0))
              for t in tasks if t.get("arrived")]
    avg_arrive = round(sum(arrive) / len(arrive)) if arrive else 0
    faults = int(kpi.get("faults") or 0)

    summary = (f"{snap.get('clock', '--:--')} 这一刻：辖区拥堵 {kpi.get('congested', 0)} 道路"
               f"（严重 {kpi.get('severe', 0)} 个），需要 {kpi.get('demand', 0)} 组警力，"
               f"在岗 {len(active)} 组、待命 {len(idle)} 组，平均到场 {avg_arrive} 分钟。")
    if gaps:
        g = gaps[0]
        summary += (f" 最明显的空缺在 {g['sids'][0]}–{g['sids'][1]}："
                    f"建议 {g['demand']} 组，实际只有 {g['have']} 组。")
    elif idle:
        summary += f" 目前每个拥堵段都有人，还有 {len(idle)} 组可以机动。"
    else:
        summary += " 目前警力已经全部投入，没有机动余量。"

    suggestions = []
    if gaps:
        g = gaps[0]
        suggestions.append({
            "id": "gap", "title": f"{g['sids'][0]}–{g['sids'][1]} 人手不足",
            "detail": f"需求 {g['demand']} 组，实际 {g['have']} 组。把这段设为重点，后续任务会优先补人。",
            "rule": {"focus": g["ids"]},
        })
    if long_tasks:
        suggestions.append({
            "id": "zone", "title": "有警员负责范围过长",
            "detail": f"{len(long_tasks)} 个任务一名警员管了 6 个以上道路，建议把单人负责上限压到 6 个。",
            "rule": {"zoneMax": 6},
        })
    if len(idle) <= 1 and (kpi.get("demand") or 0) > len(active):
        suggestions.append({
            "id": "reserve", "title": "机动警力被抽空",
            "detail": f"待命只剩 {len(idle)} 组，建议至少保留 30% 警力不出警，留给突发情况。",
            "rule": {"reserve": 0.3},
        })
    if avg_arrive > 90 or (kpi.get("demand") or 0) > len(active) * 2:
        suggestions.append({
            "id": "standby", "title": "提前预置不足",
            "detail": f"平均到场 {avg_arrive} 分钟，建议更积极地在预测热点提前待命。",
            "rule": {"standby": 0.75},
        })
    if faults:
        suggestions.append({
            "id": "fault", "title": f"{faults} 个设备异常",
            "detail": "异常道路的路况可能失真，派警前建议人工复核，不要只按概率下判断。",
            "rule": {},
        })
    return {"summary": summary, "facts": {
        "congested": kpi.get("congested", 0), "severe": kpi.get("severe", 0),
        "demand": kpi.get("demand", 0), "active": len(active), "idle": len(idle),
        "standby": len(standby), "avgArrive": avg_arrive, "faults": faults,
    }, "suggestions": suggestions[:4]}


@app.post("/api/ai/summary")
def api_ai_summary():
    data = request.get_json(silent=True) or {}
    tid = data.get("taskId")
    t = TASKS.get(tid)
    if not t:
        return jsonify({"error": "task not found"}), 404
    base = t.get("tickBase", 0)
    last = base + len(t["ticks"]) - 1
    try:
        i = int(data.get("tick"))
    except (TypeError, ValueError):
        i = last
    i = max(base, min(last, i))
    snap = t["ticks"][i - base]
    result = diagnose_snapshot(snap)
    result["tick"] = i
    result["taskId"] = tid
    result["clock"] = snap.get("clock", "")

    llm = data.get("llm") if isinstance(data.get("llm"), dict) else {}
    if llm.get("enabled") and llm.get("apiKey"):
        prompt = ("把下面这段交通调度诊断改写得更自然、更适合汇报，保留所有数字，"
                  "不要新增事实，不要给建议，2-3 句话：\n" + result["summary"])
        content = llm_request([{"role": "user", "content": prompt}], llm, timeout=20)
        if content:
            result["summary"] = content.strip()[:600]
            result["llm"] = True
    return jsonify(result)


# ===== 通知渠道：飞书群机器人 / 企业微信群机器人 =====
# 只发文本，不改动任务数据；webhook 由用户在设置里粘贴，发送失败会记在日志里。

NOTIFY_DEFAULT = {
    "feishu": {"enabled": False, "webhook": "", "secret": ""},
    "wecom": {"enabled": False, "webhook": ""},
    "events": {"newTask": True, "incident": True, "dispatch": True,
               "device": True, "overdue": True, "done": True, "summary": True},
    "minPriority": 3,
}
EVENT_LABEL = {"newTask": "新任务", "incident": "新接警工单", "dispatch": "紧急派单",
               "device": "设备告警", "overdue": "超时升级", "done": "紧急工单完结",
               "summary": "每日小结"}


def _notify_cfg():
    """把磁盘上的配置收拢成固定结构，坏字段一律忽略。"""
    cfg = copy.deepcopy(NOTIFY_DEFAULT)
    raw = NOTIFY if isinstance(NOTIFY, dict) else {}
    for ch in ("feishu", "wecom"):
        r = raw.get(ch) if isinstance(raw.get(ch), dict) else {}
        cfg[ch]["enabled"] = bool(r.get("enabled"))
        cfg[ch]["webhook"] = str(r.get("webhook") or "").strip()[:500]
        if ch == "feishu":
            cfg[ch]["secret"] = str(r.get("secret") or "").strip()[:200]
    ev = raw.get("events") if isinstance(raw.get("events"), dict) else {}
    for k in cfg["events"]:
        if k in ev:
            cfg["events"][k] = bool(ev[k])
    try:
        cfg["minPriority"] = max(1, min(3, int(raw.get("minPriority", 3))))
    except (TypeError, ValueError):
        pass
    return cfg


def load_notify():
    global NOTIFY
    if NOTIFY_FILE.exists():
        try:
            NOTIFY = json.loads(NOTIFY_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            NOTIFY = {}
    else:
        NOTIFY = copy.deepcopy(NOTIFY_DEFAULT)
    return NOTIFY


def save_notify(raw):
    global NOTIFY
    NOTIFY = raw if isinstance(raw, dict) else {}
    NOTIFY = _notify_cfg()
    NOTIFY_FILE.parent.mkdir(parents=True, exist_ok=True)
    NOTIFY_FILE.write_text(json.dumps(NOTIFY, ensure_ascii=False, indent=2), encoding="utf-8")
    return NOTIFY


def _http_post_json(url, payload, timeout=6):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "ignore")


def _feishu_sign(secret, timestamp):
    string_to_sign = f"{timestamp}\n{secret}"
    digest = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def _send_feishu(ch, text):
    url = ch.get("webhook") or ""
    payload = {"msg_type": "text", "content": {"text": text}}
    secret = ch.get("secret") or ""
    if secret:
        ts = str(int(datetime.now().timestamp()))
        payload["timestamp"] = ts
        payload["sign"] = _feishu_sign(secret, ts)
    body = _http_post_json(url, payload)
    try:
        data = json.loads(body)
        code = data.get("code", data.get("StatusCode", 0))
        if code not in (0, None):
            return False, f"{code}: {data.get('msg') or data.get('StatusMessage') or body[:120]}"
    except ValueError:
        pass
    return True, body[:120]


def _send_wecom(ch, text):
    url = ch.get("webhook") or ""
    body = _http_post_json(url, {"msgtype": "text", "text": {"content": text[:1800]}})
    try:
        data = json.loads(body)
        if int(data.get("errcode", 0)) != 0:
            return False, f"{data.get('errcode')}: {data.get('errmsg') or body[:120]}"
    except (ValueError, TypeError):
        pass
    return True, body[:120]


def _push_notify_log(channel, event, title, ok, detail):
    with NOTIFY_LOCK:
        NOTIFY_LOG.insert(0, {
            "at": datetime.now().strftime("%H:%M:%S"),
            "channel": "飞书" if channel == "feishu" else "企业微信",
            "event": EVENT_LABEL.get(event, event), "title": title,
            "ok": bool(ok), "detail": str(detail)[:200],
        })
        del NOTIFY_LOG[80:]


def notify(event, title, lines, priority=3):
    """按配置推送一条通知；没有启用渠道时什么都不做，不拖慢任务推进。"""
    cfg = _notify_cfg()
    if not cfg["events"].get(event, True):
        return
    try:
        if int(priority) > int(cfg["minPriority"]):
            return
    except (TypeError, ValueError):
        pass
    channels = [(name, cfg[name]) for name in ("feishu", "wecom")
                if cfg[name]["enabled"] and cfg[name]["webhook"].startswith("http")]
    if not channels:
        return
    text = f"【{title}】\n" + "\n".join(str(x) for x in lines) + "\n—— 交警警力调度指挥台"

    def work():
        for name, ch in channels:
            try:
                ok, detail = _send_feishu(ch, text) if name == "feishu" else _send_wecom(ch, text)
            except Exception as exc:          # 网络异常只记日志，不影响主流程
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            _push_notify_log(name, event, title, ok, detail)

    threading.Thread(target=work, daemon=True).start()


@app.get("/api/notify/settings")
def api_notify_get():
    with LOCK:
        return jsonify({"config": _notify_cfg(), "labels": EVENT_LABEL,
                        "log": copy.deepcopy(NOTIFY_LOG[:40])})


@app.post("/api/notify/settings")
def api_notify_save():
    data = request.get_json(silent=True) or {}
    with LOCK:
        save_notify(data)
        return jsonify({"config": _notify_cfg(), "labels": EVENT_LABEL,
                        "log": copy.deepcopy(NOTIFY_LOG[:40])})


@app.post("/api/notify/test")
def api_notify_test():
    data = request.get_json(silent=True) or {}
    channel = str(data.get("channel") or "feishu")
    cfg = _notify_cfg()
    ch = cfg.get(channel)
    if not ch or not ch.get("webhook", "").startswith("http"):
        return jsonify({"ok": False, "detail": "请先填写 Webhook 地址（以 http/https 开头）"})
    text = ("【测试】交警警力调度指挥台通知已接通。\n"
            f"时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            "收到这条说明群机器人配置正确。")
    try:
        ok, detail = _send_feishu(ch, text) if channel == "feishu" else _send_wecom(ch, text)
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    _push_notify_log(channel, "test", "测试消息", ok, detail)
    return jsonify({"ok": ok, "detail": detail})


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/api/weather")
def api_weather():
    body = request.get_json(silent=True) or {}
    if body.get("live"):                       # 切回实况
        STATE["weatherManual"] = False
        if WEATHER_LIVE.get("value"):
            STATE["weather"] = WEATHER_LIVE["value"]
            STATE["weatherSource"] = "live"
        return jsonify(ok=True, weather=STATE["weather"],
                       weatherCn=WEATHER_CN.get(STATE["weather"], STATE["weather"]),
                       source=STATE.get("weatherSource"), updated=WEATHER_LIVE.get("at", ""))
    v = body.get("weather", "Clear")
    if v not in WEATHER_CN:
        return jsonify(ok=False, error="不支持的天气")
    STATE["weather"] = v
    STATE["weatherManual"] = True              # 手动优先，不被自动刷新覆盖
    STATE["weatherSource"] = "manual"
    return jsonify(ok=True, weather=v, weatherCn=WEATHER_CN.get(v, v), source="manual")


@app.get("/api/geo")
def api_geo():
    """道路真实线形与中心点，前端只取一次；没有坐标数据时返回空。"""
    if "gzip" in (request.headers.get("Accept-Encoding") or "").lower():
        resp = Response(GEO_GZIP, mimetype="application/json")
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(GEO_GZIP))
        resp.headers.add("Vary", "Accept-Encoding")
    else:
        resp = Response(GEO_BODY, mimetype="application/json")
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@app.get("/api/tile/<int:z>/<int:x>/<int:y>.png")
def api_tile(z, x, y):
    """高德底图瓦片代理 + 本地缓存：避免浏览器直连的 Referer/CORS 问题。"""
    if not (9 <= z <= 17):
        return Response(status=404)
    n = 1 << z
    if not (0 <= x < n and 0 <= y < n):
        return Response(status=404)
    f = TILE_DIR / str(z) / str(x) / f"{y}.png"
    if f.exists():
        return send_file(f, mimetype="image/png", max_age=604800)
    url = (f"https://webrd0{(x + y) % 4 + 1}.is.autonavi.com/appmaptile"
           f"?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0", "Referer": "https://www.amap.com/"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            data = r.read()
        if not data:
            raise ValueError("empty tile")
    except Exception:
        return Response(status=502)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    return Response(data, mimetype="image/png",
                    headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/tasks")
def api_tasks():
    with LOCK:
        items = [task_meta(t) for t in reversed(list(TASKS.values()))]
        return jsonify({
            "tasks": items,
            "running": sum(1 for t in TASKS.values() if t["status"] == "running"),
            "done": sum(1 for t in TASKS.values() if t["status"] == "done"),
        })


@app.post("/api/tasks")
def api_task_create():
    data = request.get_json(silent=True) or {}
    with LOCK:
        t = create_task(data.get("name"), data.get("lines"), data.get("groups"),
                        ai=data.get("ai"), duration_hours=data.get("durationHours"))
        return jsonify({"task": task_meta(t), "snap": t["ticks"][-1]})


@app.get("/api/tasks/<tid>")
def api_task_get(tid):
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        if t["status"] == "done":          # 历史任务打开就是回看
            snap = copy.deepcopy(t["ticks"][-1])
            st = t.get("state") or {}
            try:
                hh, mm = map(int, str(snap.get("clock", "06:00")).split(":"))
                minutes = hh * 60 + mm
            except Exception:
                minutes = 6 * 60
            wx = snap.get("weatherRaw")
            day_type = st.get("dayType") or "workday"
            road_by_idx = {r["idx"]: r for r in ROADS}
            for s in snap.get("stations", []):
                r = road_by_idx.get(s["idx"])
                if r:
                    s["prob1h"] = round(forecast_prob(r, minutes + 60, day_type=day_type, wx=wx), 1)
            snap["totalTicks"] = total_ticks(t)
            return jsonify({"task": task_meta(t), "snap": snap, "replay": True})
        global STATE
        STATE = t["state"]
        if not STATE.get("weatherManual") and WEATHER_LIVE.get("value"):
            STATE["weather"] = WEATHER_LIVE["value"]
            STATE["weatherSource"] = "live"
        snap = snapshot()
        snap["totalTicks"] = total_ticks(t)
        return jsonify({"task": task_meta(t), "snap": snap, "replay": False})


@app.post("/api/tasks/<tid>/tick")
def api_task_tick(tid):
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        if t["status"] == "done":
            return jsonify(copy.deepcopy(t["ticks"][-1]))
        if request.args.get("token") != t["state"]["token"]:
            global STATE
            STATE = t["state"]
            return jsonify(snapshot())      # 不是当前页面的推进请求，只回状态
        return jsonify(copy.deepcopy(record_tick(t)))


# ===== 布置完成后的 AI 调整：自然语言改偏好 / 加减警组 / 撤任务 / 重排 =====
ADJUST_PRESET_WORDS = (
    (r"重点|集中|保重点|压上去|堆", "focus"),
    (r"均匀|平均|分散|摊开|每段都", "balanced"),
    (r"提前|预派|预置|待命|早点", "standby"),
    (r"保守|留机动|少派|机动多", "conservative"),
)


def _adjust_parse(text):
    """把调整指令拆成可执行操作；认不出的返回空，让页面给出示例。"""
    raw = str(text or "")
    ops = {}
    for pat, key in ADJUST_PRESET_WORDS:
        if re.search(pat, raw):
            ops["preset"] = key
            break
    m = re.search(r"(?:加|增加|再派|多给|补充|加派)\s*(\d{1,2}|[一二两三四五六七八九十]+)\s*(?:个)?\s*(?:警)?组", raw)
    if m:
        ops["delta"] = cn_int(m.group(1))
    m = re.search(r"(?:减|减少|撤掉|去掉|砍)\s*(\d{1,2}|[一二两三四五六七八九十]+)\s*(?:个)?\s*(?:警)?组", raw)
    if m:
        ops["delta"] = -cn_int(m.group(1))
    m = re.search(r"(?:改成|一共|总共|设置为)\s*(\d{1,2})\s*(?:个)?\s*(?:警)?组", raw)
    if m:
        ops["target"] = int(m.group(1))

    add, rem = [], []
    for r in ROADS:
        name = r.get("name") or ""
        sid = r.get("sid") or ""
        key = ""
        if name and name in raw:
            key = name
        elif sid and re.search(r"(?<![A-Za-z0-9])" + re.escape(sid) + r"(?![0-9])", raw):
            key = sid
        if not key:
            continue
        near_rem = re.search(r"(?:去掉|取消|不再|别管|撤掉|不管)[^，。；]{0,10}" + re.escape(key), raw)
        (rem if near_rem else add).append(r["idx"])
    for a, b in re.findall(r"[Ss]?0*(\d{1,3})\s*(?:-|~|—|到|至)\s*[Ss]?0*(\d{1,3})", raw):
        x, y = _sid_num(a), _sid_num(b)
        if x is not None and y is not None:
            add.extend(range(min(x, y), max(x, y) + 1))
    for token in re.findall(r"[Ss]0*(\d{1,3})", raw):
        i = _sid_num(token)
        if i is not None and 1 <= i <= len(ROADS):
            add.append(i)
    for token in re.findall(r"道路\s*0*(\d{1,3})", raw):
        i = _sid_num(token)
        if i is not None and 1 <= i <= len(ROADS):
            add.append(i)
    if add:
        ops["focus_add"] = sorted(set(add))
    if rem:
        ops["focus_remove"] = sorted(set(rem))

    if re.search(r"全部撤回|撤回所有|全部收队|撤掉所有|清空在途|都撤回", raw):
        ops["recall"] = "all"
    elif re.search(r"撤回|收队|撤掉|取消任务", raw):
        ops["recall"] = "roads"
    if re.search(r"重新|重排|重布|再排|重算", raw):
        ops["redispatch"] = True
    return ops


@app.post("/api/tasks/<tid>/adjust")
def api_task_adjust(tid):
    """布置完成后继续对话调整：改偏好、加减组、撤任务、重排，都落到当前时刻。"""
    data = request.get_json(silent=True) or {}
    text = str(data.get("text") or "").strip()[:200]
    if not text:
        return jsonify({"error": "没有输入内容"}), 400
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        if t["status"] == "done":
            return jsonify({"error": "历史任务不能调整"}), 400
        global STATE
        STATE = t["state"]
        ops = _adjust_parse(text)
        if not ops:
            return jsonify({"reply": "没太听出要改什么：可以说“加 2 组”“改成重点保障”“撤掉 S025 的任务”“重新布警”。",
                            "changes": [], "snap": snapshot()})

        changes = []
        cur = len(STATE["groups"])
        target = None
        if "target" in ops:
            target = max(4, min(40, ops["target"]))
        elif "delta" in ops:
            target = max(4, min(40, cur + ops["delta"]))
        if target is not None and target != cur:
            if target > cur:
                for i in range(cur, target):
                    STATE["groups"].append(_make_group(i, target, STATE["jurisdiction"]))
                changes.append(f"警组 {cur}→{target}")
            else:
                idle = [g for g in STATE["groups"] if g.get("status") == "idle" and g.get("onDuty", True)]
                need = cur - target
                if len(idle) < need:
                    return jsonify({"reply": f"现在只有 {len(idle)} 个空闲警组，先撤掉在途任务再减到 {target} 组。",
                                    "changes": [], "snap": snapshot()})
                for g in idle[-need:]:
                    STATE["groups"].remove(g)
                changes.append(f"警组 {cur}→{target}")
            t["groupCount"] = len(STATE["groups"])

        cfg = copy.deepcopy(AI)
        if "preset" in ops:
            p = ops["preset"]
            cfg["preset"] = p
            for k in ("bias", "standby", "reserve"):
                if k in AI_PRESETS.get(p, {}):
                    cfg[k] = AI_PRESETS[p][k]
            changes.append("偏好→" + AI_PRESETS.get(p, {}).get("label", p))
        if "focus_add" in ops:
            cfg["focus"] = sorted(set(list(cfg.get("focus") or []) + ops["focus_add"]))
            names = [r["sid"] for r in ROADS if r["idx"] in ops["focus_add"]]
            changes.append("重点+" + "/".join(names[:6]))
        if "focus_remove" in ops:
            cfg["focus"] = [x for x in (cfg.get("focus") or []) if x not in ops["focus_remove"]]
            names = [r["sid"] for r in ROADS if r["idx"] in ops["focus_remove"]]
            changes.append("重点-" + "/".join(names[:6]))
        policy = policy_of(cfg, len(STATE["groups"]))
        STATE["policy"] = policy
        t["policy"] = policy

        if ops.get("recall"):
            targets = set(ops.get("focus_remove") or []) if ops["recall"] == "roads" else None
            n = 0
            for task in STATE["tasks"]:
                if task.get("status") not in ("pending", "enroute", "onsite", "returning"):
                    continue
                if targets is None or task.get("idx") in targets or (set(task.get("zone") or []) & targets):
                    task["status"] = "done"
                    task["closed"] = STATE["minutes"]
                    task["closedClock"] = clock_str()
                    task["result"] = "AI 撤回"
                    g = next((x for x in STATE["groups"] if x["id"] == task.get("group")), None)
                    if g:
                        g.update(status="idle", taskId=None, station=None, eta=0, post=None)
                    n += 1
            if n:
                changes.append(f"撤回 {n} 个任务")

        stations = STATE.get("lastStations") or compute_stations()
        recompute_coverage(stations)
        dispatch(stations)
        recompute_coverage(stations)
        plan_standby(stations)
        STATE["lastStations"] = stations

        snap = snapshot()
        if t.get("ticks"):
            t["ticks"][-1] = copy.deepcopy(snap)
        save_task(t, ticks=True)
        log("AI 调整：" + text + " → " + ("；".join(changes) or "重排"), "info")

        managed = set(snap.get("jurisdiction") or [])
        demand = sum(s.get("need", 0) for s in snap.get("stations", []) if s.get("idx") in managed)
        assigned = sum(s.get("assigned", 0) for s in snap.get("stations", []) if s.get("idx") in managed)
        reply = ("已调整：" + ("；".join(changes) if changes else "按当前参数重排")
                 + f"。重新布警后在岗 {assigned} 组·路，缺口 {max(0, demand - assigned)}。")
        return jsonify({"reply": reply, "changes": changes, "snap": snap})


@app.post("/api/tasks/<tid>/assign")
def api_task_assign(tid):
    """手动改派：把某个警组指到指定道路，再让 AI 小改一版方案。
    重排原则：只给没人管的拥堵段补位，已经在途 / 在场的不推翻。
    """
    data = request.get_json(silent=True) or {}
    gid = data.get("group")
    try:
        idx = int(data.get("idx"))
    except (TypeError, ValueError):
        return jsonify({"error": "目标道路不合法"}), 400
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        if t["status"] == "done":
            return jsonify({"error": "历史任务不能改派"}), 400
        global STATE
        STATE = t["state"]
        g = next((x for x in STATE["groups"] if x["id"] == gid), None)
        if not g:
            return jsonify({"error": "警组不存在"}), 404
        if idx not in STATE["jurisdiction"]:
            return jsonify({"error": "目标不在辖区范围内"}), 400

        stations = STATE.get("lastStations") or compute_stations()
        hot = next((s for s in stations if s["idx"] == idx), None)
        if not hot:
            return jsonify({"error": "目标道路不存在"}), 400
        # 目标附近连续的缓行以上道路组成负责路段，最多 COVER_MAX 个
        zone = [idx]
        limit = int((STATE.get("policy") or {}).get("coverMax") or COVER_MAX)
        for step in (-1, 1):
            cur = idx + step
            while 0 <= cur < len(ROADS) and len(zone) < limit:
                nxt = next((s for s in stations if s["idx"] == cur), None)
                if not nxt or nxt["line"] != hot["line"] or nxt["prob"] < 14:
                    break
                zone.append(cur)
                cur += step
        zone.sort()

        for x in STATE["tasks"]:          # 这个组原来的活儿先撤掉
            if x["group"] == gid and x["status"] in ("enroute", "onsite"):
                x["status"] = "cancel"
        g.update(status="idle", station=None, taskId=None, eta=0, remain=0, post=None)
        log(f"手动改派：{g['name']} 被指到 {hot['line']}{hot['sid']}", "cancel")

        send_task(g, hot, zone, manual=True)
        recompute_coverage(stations)
        dispatch(stations)
        recompute_coverage(stations)
        plan_standby(stations)

        if t.get("ticks"):
            t["ticks"][-1] = copy.deepcopy(snapshot())
        save_task(t, ticks=True)
        return jsonify(copy.deepcopy(snapshot()))


@app.post("/api/tasks/<tid>/ticket/<gid>")
def api_ticket_action(tid, gid):
    """工单人工操作：升级 / 回退待派 / 人工结单。"""
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "")
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        if t["status"] == "done":
            return jsonify({"error": "历史任务不能修改工单"}), 400
        global STATE
        STATE = t["state"]
        ticket = next((x for x in STATE["tasks"] if x["id"] == gid), None)
        if not ticket:
            return jsonify({"error": "工单不存在"}), 404
        status = ticket.get("status")
        if action == "escalate":
            if status in ("done", "cancel"):
                return jsonify({"error": "已完结的工单不能再升级"}), 400
            old = int(ticket.get("priority", 3))
            ticket["priority"] = max(1, old - 1)
            ticket["escalated"] = int(ticket.get("escalated", 0)) + 1
            ticket["sla"] = SLA_TICKS[ticket["priority"]]
            ticket["dueTick"] = STATE["tick"] + ticket["sla"]
            log(f"人工升级 {gid}：由 P{old} 升为 P{ticket['priority']}（{ticket['addr']}）", "alarm")
            notify("overdue", f"工单人工升级 {gid}",
                   [f"类型：{ticket['type']}", f"地点：{ticket['addr']}",
                    f"当前优先级：{PRIORITY_CN[ticket['priority']]}"], ticket["priority"])
        elif action == "rollback":
            if status not in ("pending", "enroute", "onsite"):
                return jsonify({"error": "该工单不需要回退"}), 400
            g = next((x for x in STATE["groups"] if x["id"] == ticket.get("group")), None)
            if g:
                g.update(status="idle", station=None, taskId=None, eta=0, remain=0)
            ticket.update(status="pending", group=None, groupName="待派", eta=0,
                          dueTick=STATE["tick"] + int(ticket.get("sla") or 3),
                          arrived=None, arrivedClock="", arrivedTick=None)
            log(f"工单回退 {gid}：{ticket['addr']} 退回待派队列，等待重新派警", "cancel")
        elif action == "close":
            if status in ("done", "cancel"):
                return jsonify({"error": "工单已经结束"}), 400
            g = next((x for x in STATE["groups"] if x["id"] == ticket.get("group")), None)
            if g and g.get("status") in ("enroute", "onsite"):
                g.update(status="returning", remain=RETURN_TICKS)
            ticket["status"] = "done"
            ticket["result"] = str(data.get("result") or "人工核实后结单")[:80]
            ticket["closed"] = STATE["minutes"]
            ticket["closedClock"] = clock_str()
            ticket["closedTick"] = STATE["tick"]
            log(f"工单结单 {gid}：{ticket['result']}（{ticket['addr']}）", "done")
        else:
            return jsonify({"error": "未知操作"}), 400

        stations = STATE.get("lastStations") or compute_stations()
        recompute_coverage(stations)
        if t.get("ticks"):
            t["ticks"][-1] = copy.deepcopy(snapshot())
        save_task(t, ticks=True)
        return jsonify(copy.deepcopy(snapshot()))


@app.post("/api/tasks/<tid>/play")
def api_task_play(tid):
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        if t["status"] == "done":
            return jsonify({"playing": False, "status": "done"})
        t["state"]["playing"] = not t["state"]["playing"]
        return jsonify({"playing": t["state"]["playing"], "status": "running"})


@app.post("/api/tasks/<tid>/reset")
def api_task_reset(tid):
    global STATE
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        allowed = [r["idx"] for r in ROADS if r["line"] in t["lines"]]
        pol = t.get("policy") or policy_of(AI, t["groupCount"])
        start = (t.get("state") or {}).get("startMinutes")
        st = new_state(group_count=t["groupCount"], jurisdiction=allowed, policy=pol,
                       start_minutes=start)
        st["taskId"], st["taskName"], st["taskStatus"] = t["id"], t["name"], "running"
        STATE = st
        log(f"任务重置：{t['name']} 回到 {clock_at(st['startMinutes'])}，"
            f"{t['groupCount']} 个警组待命", "info")
        st["lastStations"] = compute_stations(detect=False)
        t["state"] = st
        t["ticks"] = [copy.deepcopy(snapshot())]
        t["tickBase"] = 0
        t["status"] = "running"
        save_task(t, ticks=True)
        return jsonify(copy.deepcopy(snapshot()))


@app.post("/api/tasks/<tid>/finish")
def api_task_finish(tid):
    """手动结束任务并归档；任务不再固定跑满 48 个时段。"""
    global STATE
    with LOCK:
        t = TASKS.get(tid)
        if not t:
            return jsonify({"error": "task not found"}), 404
        st = t["state"]
        STATE = st
        if t["status"] == "done":
            return jsonify({"status": "done", "snap": copy.deepcopy(t["ticks"][-1])})
        log("任务已手动结束，归档到历史任务", "done")
        st["taskStatus"] = "done"
        st["playing"] = False
        t["status"] = "done"
        snap = snapshot()
        if not t["ticks"] or t["ticks"][-1].get("tick") != st["tick"]:
            t["ticks"].append(copy.deepcopy(snap))
        else:
            t["ticks"][-1] = copy.deepcopy(snap)
        snap = copy.deepcopy(t["ticks"][-1])
        snap["totalTicks"] = total_ticks(t)
        save_task(t, ticks=True)
        tickets = st["tasks"]
        notify("summary", f"值守任务结束 · {t['name']}",
               [f"任务：{t['id']}，辖区 {' + '.join(t['lines'])}",
                f"运行 {st['tick']} 个时段，从 {clock_at(st.get('startMinutes', 360))} 开始",
                f"工单总数：{len(tickets)}，已完结 {sum(1 for x in tickets if x['status'] == 'done')}",
                f"超时升级：{sum(1 for x in tickets if x.get('escalated'))}",
                "完整报表可在任务页点“导出报表”生成 PDF / Excel"], 3)
        return jsonify({"status": "done", "snap": snap})


@app.get("/api/tasks/<tid>/replay/<int:i>")
def api_task_replay(tid, i):
    t = TASKS.get(tid)
    if not t:
        return jsonify({"error": "task not found"}), 404
    base = t.get("tickBase", 0)
    i = max(base, min(base + len(t["ticks"]) - 1, i))
    snap = copy.deepcopy(t["ticks"][i - base])
    snap["replay"] = True
    snap["totalTicks"] = total_ticks(t)
    return jsonify(snap)


@app.delete("/api/tasks/<tid>")
def api_task_delete(tid):
    with LOCK:
        if TASKS.pop(tid, None) is None:
            return jsonify({"error": "task not found"}), 404
        for p in _task_paths(tid):
            try:
                p.unlink()
            except OSError:
                pass
        return jsonify({"ok": True})


# ===== 报表导出：PDF（汇报版）/ Excel（明细版） =====

def _esc(v):
    return html_lib.escape(str("" if v is None else v))


def _fmt_min(m):
    if m is None:
        return ""
    m = int(m)
    return f"{m // 60:02d}:{m % 60:02d}"


def _count_by(items, key):
    out = {}
    for x in items:
        k = x.get(key) or "未知"
        out[k] = out.get(k, 0) + 1
    return out


def _norm_tickets(t):
    """把新旧工单统一成报告需要的字段。"""
    out = []
    for x in ((t.get("state") or {}).get("tasks") or []):
        d = dict(x)
        if not d.get("source"):
            d["source"] = "manual" if d.get("manual") else "auto"
        if not d.get("type"):
            d["type"] = "拥堵疏导"
        if not d.get("priority"):
            lk = d.get("levelKey")
            d["priority"] = 1 if lk == "bad" else (2 if lk == "warn" else 3)
        d["priority"] = int(d["priority"])
        if not d.get("sla"):
            d["sla"] = SLA_TICKS[d["priority"]]
        d["sla"] = int(d["sla"])
        if d.get("createdTick") is None:
            d["createdTick"] = 0
        if d.get("arrivedTick") is None and d.get("arrived") is not None:
            d["arrivedTick"] = d["createdTick"] + max(
                0, round((d.get("arrived", 0) - d.get("created", 0)) / STEP_MIN))
        d["createdClock"] = d.get("createdClock") or _fmt_min(d.get("created"))
        d["arrivedClock"] = d.get("arrivedClock") or _fmt_min(d.get("arrived"))
        d["closedClock"] = d.get("closedClock") or _fmt_min(d.get("closed"))
        d["status"] = d.get("status") or "done"
        if not d.get("result"):
            d["result"] = ("路况缓解，自动撤单" if d["status"] == "cancel"
                           else ("处置完毕" if d["status"] == "done" else ""))
        out.append(d)
    return out


def _report_stats(t):
    rows = []
    for i, snap in enumerate(t.get("ticks") or []):
        k = snap.get("kpi") or {}
        rows.append({
            "i": i, "clock": snap.get("clock", ""), "day": snap.get("day", 1),
            "congested": k.get("congested", 0), "severe": k.get("severe", 0),
            "demand": k.get("demand", 0), "assigned": k.get("assigned", 0),
            "idle": k.get("idle", 0), "onsite": k.get("onsite", 0),
            "pending": k.get("pending", 0), "avgArrive": k.get("avgArrive", 0),
            "faults": k.get("faults", 0), "tickets": k.get("tickets", 0),
            "overdue": k.get("overdue", 0),
        })
    tickets = _norm_tickets(t)
    arrived = [x for x in tickets if x.get("arrivedTick") is not None]
    durations = [max(0, (x["arrivedTick"] - x["createdTick"]) * STEP_MIN) for x in arrived]
    ontime = [x for x in arrived if x["arrivedTick"] <= x["createdTick"] + x["sla"]]
    done = [x for x in tickets if x["status"] == "done"]
    overdue = [x for x in tickets if x.get("escalated")]
    last = (t.get("ticks") or [{}])[-1]
    groups = last.get("groups") or []
    stations = last.get("stations") or []
    # 设备异常按整段任务累计，避免收尾时刻设备恢复正常时报表里看不到
    alarm_map = {}
    for snap in (t.get("ticks") or []):
        for s in snap.get("stations") or []:
            if s.get("detected"):
                alarm_map[s.get("sid")] = {
                    "sid": s.get("sid"), "line": s.get("line"), "dir": s.get("dir", ""),
                    "fault": s.get("fault"), "health": s.get("health")}
    alarms = list(alarm_map.values())
    peak = {k: max([r[k] for r in rows] or [0])
            for k in ("congested", "severe", "demand", "assigned", "pending",
                      "faults", "overdue")}
    return {
        "rows": rows, "tickets": tickets, "arrived": arrived, "done": done,
        "overdue": overdue, "alarms": alarms, "groups": groups, "stations": stations,
        "peak": peak,
        "avgArrive": round(sum(durations) / len(durations)) if durations else 0,
        "ontimeRate": round(len(ontime) / len(arrived) * 100) if arrived else 0,
        "bySource": _count_by(tickets, "source"),
        "byPriority": _count_by(tickets, "priority"),
        "byStatus": _count_by(tickets, "status"),
        "onDuty": sum(1 for g in groups if g.get("onDuty", True)),
        "available": sum(1 for g in groups if g.get("available", g.get("status") == "idle")),
        "carRepair": [g for g in groups if g.get("carStatus", "正常") != "正常"],
        "last": last,
        "range": (f"第{rows[0]['day']}天 {rows[0]['clock']} — 第{rows[-1]['day']}天 {rows[-1]['clock']}"
                  if rows else "—"),
    }


def _svg_chart(rows, series, width=720, height=190):
    """服务端直接画折线图，不依赖任何前端脚本，打印出来也不会丢。"""
    L, R, T, B = 44, 18, 26, 26
    n = max(1, len(rows) - 1)
    mx = max([r.get(k, 0) for k, _, _ in series for r in rows] + [1])

    def X(i):
        return L + (width - L - R) * (i / n)

    def Y(v):
        return T + (height - T - B) * (1 - v / mx)

    p = [f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg">']
    for g in range(5):
        v = mx * g / 4
        y = Y(v)
        p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{width - R}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        p.append(f'<text x="{L - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="8" fill="#94a3b8">{round(v)}</text>')
    for key, label, color in series:
        pts = " ".join(f"{X(i):.1f},{Y(r.get(key, 0)):.1f}" for i, r in enumerate(rows))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    for i, r in enumerate(rows):
        if i % 8 == 0 or i == len(rows) - 1:
            p.append(f'<text x="{X(i):.1f}" y="{height - 8}" text-anchor="middle" font-size="8" fill="#64748b">{_esc(r["clock"])}</text>')
    lx = L
    for key, label, color in series:
        p.append(f'<rect x="{lx}" y="7" width="9" height="4" rx="2" fill="{color}"/>')
        p.append(f'<text x="{lx + 13}" y="12" font-size="9" fill="#334155">{_esc(label)}</text>')
        lx += 130
    p.append("</svg>")
    return "".join(p)


def _bar_table(cnt, label_map, total, color="#0284c7"):
    rows = sorted(cnt.items(), key=lambda x: -x[1])
    if not rows:
        return '<div class="muted">暂无数据</div>'
    out = ['<table class="mini"><thead><tr><th>分类</th><th style="width:60px">数量</th><th>占比</th></tr></thead><tbody>']
    for k, v in rows:
        pct = round(v / total * 100) if total else 0
        label = label_map.get(k, k) if isinstance(label_map, dict) else str(k)
        if isinstance(label_map, dict) and label_map is SOURCE_CN:
            label = SOURCE_CN.get(k, k)
        out.append(
            f'<tr><td>{_esc(label)}</td><td>{v}</td>'
            f'<td><span class="barbg"><i style="width:{pct}%;background:{color}"></i></span> {pct}%</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


def _sanitize_svg(svg):
    svg = str(svg or "")
    if "<svg" not in svg.lower():
        return ""
    svg = re.sub(r"<script.*?</script>", "", svg, flags=re.S | re.I)
    svg = re.sub(r"\son\w+\s*=\s*\"[^\"]*\"", "", svg, flags=re.I)
    svg = re.sub(r"\son\w+\s*=\s*'[^']*'", "", svg, flags=re.I)
    svg = re.sub(r"<svg([^>]*)>", lambda m: "<svg" + re.sub(
        r'\s(?:width|height)="[^"]*"', "", m.group(1)) + ' width="100%">', svg, count=1, flags=re.I)
    return svg


def build_report_html(t, map_svg=""):
    stats = _report_stats(t)
    rows = stats["rows"]
    last = stats["last"]
    policy = t.get("policy") or {}
    diag = diagnose_snapshot(last) if last else {"summary": "暂无数据", "suggestions": []}
    tickets = stats["tickets"]
    alarms = stats["alarms"]

    kpi_cards = [
        ("工单总数", len(tickets), ""),
        ("已完结", len(stats["done"]), ""),
        ("平均到场", f"{stats['avgArrive']}<em>分钟</em>", ""),
        ("按时到场率", f"{stats['ontimeRate']}<em>%</em>", "bad" if stats["ontimeRate"] < 70 else ""),
        ("峰值拥堵道路", stats["peak"]["congested"], "bad"),
        ("峰值警力需求", stats["peak"]["demand"], ""),
        ("超时升级", len(stats["overdue"]), "bad" if stats["overdue"] else ""),
        ("设备异常（累计）", len(alarms), "bad" if alarms else ""),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="k">{_esc(k)}</div>'
        f'<div class="v {cls}">{v}</div></div>' for k, v, cls in kpi_cards)

    sug_html = "".join(
        f"<li><b>{_esc(s.get('title'))}</b>：{_esc(s.get('detail'))}</li>"
        for s in (diag.get("suggestions") or []))

    def ticket_row(x):
        late = (x.get("arrivedTick") is not None
                and x["arrivedTick"] > x["createdTick"] + x["sla"])
        status = STATUS_CN.get(x["status"], x["status"])
        if x.get("escalated"):
            status += f"（升级{x['escalated']}次）"
        return (
            f"<tr><td>{_esc(x['id'])}</td><td>{_esc(x.get('createdClock'))}</td>"
            f"<td>{_esc(SOURCE_CN.get(x['source'], x['source']))}</td>"
            f"<td>{_esc(x.get('type'))}</td>"
            f'<td><span class="pt p{x["priority"]}">P{x["priority"]}</span></td>'
            f"<td>{_esc(x.get('addr'))}</td><td>{_esc(x.get('groupName') or '—')}</td>"
            f"<td>{_esc(status)}</td>"
            f"<td>{_esc(x.get('arrivedClock') or '—')}{' ⚠' if late else ''}</td>"
            f"<td>{_esc(x.get('result') or '—')}</td></tr>")

    ordered_tickets = sorted(tickets, key=lambda y: (y.get("createdTick", 0), y.get("id", "")))
    ticket_html = "".join(ticket_row(x) for x in ordered_tickets) or \
        '<tr><td colspan="10" class="muted">暂无工单</td></tr>'

    # 正文只留"有用"的工单：P1、超时升级、未完结、手动改派；其余放进文末附件
    key_tickets = [x for x in ordered_tickets
                   if x.get("priority") == 1 or x.get("escalated")
                   or x.get("status") in ("pending", "enroute", "onsite")
                   or x.get("source") == "manual"]
    key_tickets = sorted(key_tickets, key=lambda y: (y.get("priority", 3), y.get("createdTick", 0)))[:12]
    key_html = "".join(ticket_row(x) for x in key_tickets) or \
        '<tr><td colspan="10" class="muted">本任务没有 P1、超时升级、未完结或手动改派的工单。</td></tr>'
    key_note = (f"正文只列重点工单 {len(key_tickets)} 张（P1 / 超时升级 / 未完结 / 手动改派）；"
                f"全量 {len(tickets)} 张见文末附件。")

    metric_rows = "".join(
        f"<tr><td>{('第%d天 ' % r['day']) if r['day'] > 1 else ''}{_esc(r['clock'])}</td>"
        f"<td>{r['congested']}</td><td>{r['severe']}</td>"
        f"<td>{r['demand']}</td><td>{r['assigned']}</td><td>{r['idle']}</td>"
        f"<td>{r['pending']}</td><td>{r['avgArrive']}</td><td>{r['faults']}</td>"
        f"<td>{r['tickets']}</td><td>{r['overdue']}</td></tr>" for r in rows)

    alarm_rows = "".join(
        f"<tr><td>{_esc(a.get('sid'))}</td><td>{_esc(a.get('line'))}</td>"
        f"<td>{_esc(a.get('fault'))}</td><td>{a.get('health')}</td></tr>"
        for a in alarms) or '<tr><td colspan="4" class="muted">当前没有设备异常</td></tr>'

    st_cn = {"idle": "待命", "enroute": "前往中", "onsite": "现场处置", "returning": "返回中"}
    group_rows = "".join(
        f"<tr><td>{_esc(g.get('name') or g.get('id'))}</td><td>{_esc(g.get('car') or '—')}</td>"
        f"<td>{_esc('、'.join(g.get('officers') or []) or '—')}</td>"
        f"<td>{'在岗' if g.get('onDuty', True) else _esc(g.get('dutyNote') or '轮休')}</td>"
        f"<td>{'可调度' if g.get('available') else '不可调度'}</td>"
        f"<td>{_esc(IDX2SID.get(g.get('home'), '—'))}</td>"
        f"<td>{_esc(st_cn.get(g.get('status'), g.get('status')))}</td>"
        f"<td>{int(g.get('done', 0))}</td></tr>" for g in stats["groups"])

    map_html = ""
    svg = _sanitize_svg(map_svg)
    if svg:
        map_html = ('<h2>三、路网态势（当前时刻截图）</h2>'
                    f'<div class="mapbox">{svg}</div>'
                    '<div class="cap">说明：线段颜色表示路况等级，圆点为警组位置；'
                    '底图 © 高德地图，道路线形 © OpenStreetMap；'
                    '截图时刻与报告内最后一次快照一致。</div>')

    focus = policy.get("focus") or []
    meta_bits = [
        f"任务编号 {t.get('id', '')}", f"辖区 {' + '.join(t.get('lines') or [])}",
        f"警力 {t.get('groupCount', 0)} 组", f"时段 {stats['range']}",
        f"AI 偏好 {_esc(policy.get('presetLabel') or '自定义')}",
        f"生成时间 {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    ]

    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>{_esc(t.get('name'))} · 警力调度报告</title>
<style>
@page {{ size:A4; margin:13mm 11mm 12mm; }}
* {{ box-sizing:border-box; }}
body {{ font-family:"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
        color:#1e293b; font-size:10px; line-height:1.55; margin:0; }}
.cover {{ background:#0f2a44; color:#fff; padding:18px 20px 16px; border-radius:7px; }}
.cover .tag {{ display:inline-block; font-size:9px; letter-spacing:.12em; color:#7dd3fc;
              border:1px solid #1d5b73; background:#0b2233; padding:2px 8px; border-radius:4px; }}
.cover h1 {{ font-size:21px; margin:9px 0 8px; letter-spacing:.02em; }}
.cover .meta {{ font-size:9.5px; color:#b7cde3; line-height:1.8; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:7px; margin:12px 0 4px; }}
.kpi {{ border:1px solid #dbe3ee; border-radius:6px; padding:8px 10px; background:#f8fafc; }}
.kpi .k {{ font-size:8.5px; color:#64748b; }}
.kpi .v {{ font-size:19px; font-weight:700; color:#0f2a44; margin-top:1px; }}
.kpi .v em {{ font-size:9px; font-style:normal; font-weight:500; color:#64748b; margin-left:2px; }}
.kpi .v.bad {{ color:#dc2626; }}
h2 {{ font-size:12.5px; color:#0f2a44; border-left:3px solid #0284c7; padding-left:7px;
      margin:17px 0 7px; page-break-after:avoid; }}
.summary {{ background:#f1f7ff; border:1px solid #cfe4ff; border-radius:6px;
            padding:9px 11px; font-size:10.5px; color:#1e3a5f; }}
ul.sugs {{ margin:7px 0 0 16px; padding:0; }}
ul.sugs li {{ font-size:9.5px; color:#475569; margin:3px 0; }}
.charts {{ display:grid; grid-template-columns:1fr; gap:8px; }}
.chartbox {{ border:1px solid #e2e8f0; border-radius:6px; padding:6px 8px 2px; }}
.mapbox {{ border:1px solid #dbe3ee; border-radius:6px; background:#0b1526; padding:4px; }}
.mapbox svg {{ display:block; }}
.cap {{ font-size:8.5px; color:#94a3b8; margin-top:4px; }}
table {{ width:100%; border-collapse:collapse; font-size:8.5px; }}
thead {{ display:table-header-group; }}
th {{ background:#eef4fb; color:#334155; font-weight:600; text-align:left;
      padding:4px 5px; border-bottom:1px solid #cbd5e1; white-space:nowrap; }}
td {{ padding:3.5px 5px; border-bottom:1px solid #e8eef5; vertical-align:top; }}
tr:nth-child(even) td {{ background:#fbfdff; }}
.pt {{ display:inline-block; padding:0 4px; border-radius:3px; font-weight:700; font-size:8px; }}
.pt.p1 {{ background:#fee2e2; color:#b91c1c; }}
.pt.p2 {{ background:#ffedd5; color:#c2410c; }}
.pt.p3 {{ background:#e2e8f0; color:#475569; }}
.barbg {{ display:inline-block; width:90px; height:5px; background:#eef2f7; border-radius:3px;
          overflow:hidden; vertical-align:1px; margin-right:4px; }}
.barbg i {{ display:block; height:100%; }}
.two {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
.mini th, .mini td {{ font-size:8.5px; }}
.muted {{ color:#94a3b8; }}
.footer {{ margin-top:16px; padding-top:8px; border-top:1px solid #e2e8f0;
           font-size:8px; color:#94a3b8; line-height:1.7; }}
.pagebreak {{ page-break-before:always; }}
</style></head><body>
<div class="cover">
  <span class="tag">交通警力调度指挥台 · 演示数据</span>
  <h1>{_esc(t.get('name'))}</h1>
  <div class="meta">{' ｜ '.join(meta_bits)}</div>
</div>
<div class="kpis">{kpi_html}</div>

<h2>一、整体结论</h2>
<div class="summary">{_esc(diag.get('summary'))}</div>
{('<ul class="sugs">' + sug_html + '</ul>') if sug_html else ''}

<h2>二、关键指标走势</h2>
<div class="charts">
  <div class="chartbox">{_svg_chart(rows, [("congested", "拥堵道路", "#f97316"), ("severe", "严重拥堵", "#dc2626")])}</div>
  <div class="chartbox">{_svg_chart(rows, [("demand", "警力需求", "#0284c7"), ("assigned", "在岗警组", "#16a34a"), ("idle", "待命警组", "#94a3b8")])}</div>
</div>

{map_html}

<h2>{'四' if map_html else '三'}、工单来源与优先级</h2>
<div class="two">
  <div>{_bar_table(stats['bySource'], SOURCE_CN, len(tickets))}</div>
  <div>{_bar_table({f'P{k}': v for k, v in stats['byPriority'].items()}, {}, len(tickets), '#dc2626')}</div>
</div>

<h2>{'五' if map_html else '四'}、重点工单</h2>
<div class="cap">{_esc(key_note)}</div>
<table><thead><tr><th>工单号</th><th>接警</th><th>来源</th><th>类型</th><th>优先级</th>
<th>地点</th><th>警组</th><th>状态</th><th>到场</th><th>处置结果</th></tr></thead>
<tbody>{key_html}</tbody></table>

<h2>附一、时段指标</h2>
<table><thead><tr><th>时刻</th><th>拥堵</th><th>严重</th><th>需求</th><th>在岗</th>
<th>待命</th><th>待派</th><th>平均到场</th><th>设备异常</th><th>工单</th><th>升级</th></tr></thead>
<tbody>{metric_rows}</tbody></table>

<h2>附二、设备异常</h2>
<table><thead><tr><th>道路</th><th>干线</th><th>异常类型</th><th>健康度</th></tr></thead>
<tbody>{alarm_rows}</tbody></table>

<h2>附三、警力资源</h2>
<table><thead><tr><th>警组</th><th>警车</th><th>警员</th><th>在岗</th>
<th>可调度</th><th>驻地岗哨</th><th>状态</th><th>今日完成</th></tr></thead>
<tbody>{group_rows}</tbody></table>

<div class="pagebreak"></div>
<h2>附件、工单明细（全量 {len(tickets)} 张）</h2>
<div class="cap">附件仅供核对和留底，不参与正文汇报；正文已只保留重点工单。</div>
<table><thead><tr><th>工单号</th><th>接警</th><th>来源</th><th>类型</th><th>优先级</th>
<th>地点</th><th>警组</th><th>状态</th><th>到场</th><th>处置结果</th></tr></thead>
<tbody>{ticket_html}</tbody></table>

<div class="footer">
数据来源：潍坊市交通局《历史交通路况信息》开放数据（2026-08-11 ~ 11-10，85 天），
按道路 × 日期类型 × 天气 × 时段统计后直接查表，不含预测模型，也不使用未来数据；
底图 © 高德地图，道路线形来自 OpenStreetMap 公开数据（按路名匹配，部分小路可能缺失）；
设备故障不注入（数据源无检测器状态）；警力编制、派警规则、工单时效为演示设定，不是真实警力数据。
报告由「潍坊真实路况 · 警力调度指挥台」自动生成，仅用于演示与内部讲解。
</div>
</body></html>"""


def _chrome_pdf(html_text, out_path):
    tmp = BASE / "数据" / f"_report_{uuid.uuid4().hex}.html"
    tmp.write_text(html_text, encoding="utf-8")
    try:
        if not Path(CHROME).exists():
            raise RuntimeError("本机没有找到 Google Chrome，暂时无法生成 PDF（可先导出 Excel）")
        base = [CHROME, "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
                f"--print-to-pdf={out_path}", tmp.resolve().as_uri()]
        last_err = ""
        for mode in ("--headless=new", "--headless"):
            try:
                proc = subprocess.run([base[0], mode] + base[1:],
                                      capture_output=True, timeout=90)
                if proc.returncode == 0 and Path(out_path).exists():
                    return
                last_err = (proc.stderr or b"").decode("utf-8", "ignore")[-300:]
            except subprocess.TimeoutExpired:
                last_err = "Chrome 打印超时"
        raise RuntimeError(f"Chrome 打印失败：{last_err or '未知错误'}")
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def _build_xlsx(t):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.properties import PageSetupProperties

    stats = _report_stats(t)
    rows = stats["rows"]
    tickets = stats["tickets"]
    groups = stats["groups"]
    alarms = stats["alarms"]
    policy = t.get("policy") or {}

    wb = Workbook()
    head_fill = PatternFill("solid", fgColor="0F2A44")
    head_font = Font(color="FFFFFF", bold=True, size=10)
    title_font = Font(bold=True, size=15, color="0F2A44")

    def style_head(ws, ncol, row=1):
        for c in range(1, ncol + 1):
            cell = ws.cell(row=row, column=c)
            cell.fill = head_fill
            cell.font = head_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[row].height = 22

    def widths(ws, vals):
        for i, w in enumerate(vals, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

    def print_setup(ws, ncol, landscape=True, title_row=True):
        """每张表都设好打印参数：A4、横向、压到一页宽、表头每页重复。"""
        ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
        ws.page_setup.orientation = "landscape" if landscape else "portrait"
        ws.page_setup.paperSize = ws.PAPERSIZE_A4
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.print_options.horizontalCentered = True
        ws.page_margins.left = ws.page_margins.right = 0.25
        ws.page_margins.top = ws.page_margins.bottom = 0.4
        if title_row and ws.max_row >= 1:
            ws.print_title_rows = "1:1"
        ws.print_area = f"A1:{get_column_letter(ncol)}{ws.max_row}"

    # 1. 总体概览
    ws = wb.active
    ws.title = "总体概览"
    ws["A1"] = f"{t.get('name')} · 警力调度报告"
    ws["A1"].font = title_font
    ws.merge_cells("A1:B1")
    ws["A2"] = f"任务编号 {t.get('id')} ｜ 辖区 {' + '.join(t.get('lines') or [])} ｜ 生成 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ws["A2"].font = Font(size=9, color="64748B")
    ws.merge_cells("A2:B2")
    overview = [
        ("任务名称", t.get("name")), ("任务编号", t.get("id")),
        ("辖区", " + ".join(t.get("lines") or [])),
        ("警力编制", f"{t.get('groupCount')} 组"),
        ("在岗 / 可调度", f"{stats['onDuty']} / {stats['available']} 组"),
        ("统计时段", stats["range"]),
        ("AI 布警偏好", policy.get("presetLabel") or "自定义"),
        ("工单总数", len(tickets)),
        ("已完结", len(stats["done"])),
        ("超时升级", len(stats["overdue"])),
        ("平均到场（分钟）", stats["avgArrive"]),
        ("按时到场率", f"{stats['ontimeRate']}%"),
        ("峰值拥堵道路", stats["peak"]["congested"]),
        ("峰值严重拥堵道路", stats["peak"]["severe"]),
        ("峰值警力需求（组）", stats["peak"]["demand"]),
        ("设备异常（累计）", len(alarms)),
        ("车辆维修保养", "、".join(g.get("car", "") for g in stats["carRepair"]) or "无"),
    ]
    for i, (k, v) in enumerate(overview, 4):
        ws.cell(row=i, column=1, value=k).font = Font(bold=True, color="334155")
        ws.cell(row=i, column=2, value=v)
    note_row = 4 + len(overview)
    ws.cell(row=note_row, column=1, value="完整明细").font = Font(bold=True, color="334155")
    ws.cell(row=note_row, column=2,
            value=f"工单明细 {len(tickets)} 张，见“工单明细”工作表；逐时段数据见“时段指标”。")
    widths(ws, [22, 64])
    print_setup(ws, 2, landscape=False, title_row=False)

    # 2. 时段指标
    ws = wb.create_sheet("时段指标")
    headers = ["时段", "拥堵道路", "严重拥堵", "警力需求", "在岗警组", "待命警组",
               "待派工单", "平均到场", "设备异常", "工单累计", "超时升级"]
    ws.append(headers)
    style_head(ws, len(headers))
    for r in rows:
        clock_txt = (f"第{r['day']}天 " if r["day"] > 1 else "") + r["clock"]
        ws.append([clock_txt, r["congested"], r["severe"], r["demand"], r["assigned"],
                   r["idle"], r["pending"], r["avgArrive"], r["faults"],
                   r["tickets"], r["overdue"]])
    widths(ws, [10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:K{ws.max_row}"
    print_setup(ws, 11)

    # 3. 工单明细
    ws = wb.create_sheet("工单明细")
    headers = ["工单号", "接警时间", "来源", "类型", "优先级", "时限(分钟)", "地点",
               "承办警组", "状态", "到场时间", "结单时间", "升级次数", "处置结果"]
    ws.append(headers)
    style_head(ws, len(headers))
    for x in sorted(tickets, key=lambda y: (y.get("createdTick", 0), y.get("id", ""))):
        ws.append([
            x.get("id"), x.get("createdClock"), SOURCE_CN.get(x.get("source"), x.get("source")),
            x.get("type"), f"P{x.get('priority')}", int(x.get("sla", 3)) * STEP_MIN,
            x.get("addr"), x.get("groupName") or "—",
            STATUS_CN.get(x.get("status"), x.get("status")),
            x.get("arrivedClock") or "", x.get("closedClock") or "",
            int(x.get("escalated") or 0), x.get("result") or "",
        ])
    widths(ws, [13, 11, 11, 11, 8, 10, 30, 22, 11, 11, 11, 9, 38])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:M{max(2, ws.max_row)}"
    print_setup(ws, 13)

    # 4. 设备异常
    ws = wb.create_sheet("设备异常")
    headers = ["道路", "干线", "方向", "异常类型", "健康度"]
    ws.append(headers)
    style_head(ws, len(headers))
    for a in alarms:
        ws.append([a.get("sid"), a.get("line"), a.get("dir", ""),
                   a.get("fault"), a.get("health")])
    if not alarms:
        ws.append(["无", "", "", "", ""])
    widths(ws, [12, 10, 10, 16, 10])
    print_setup(ws, 5)

    # 5. 警力资源
    ws = wb.create_sheet("警力资源")
    headers = ["警组", "警车", "车辆状态", "警员", "班次", "是否在岗", "可调度",
               "驻地岗哨", "当前状态", "今日完成"]
    ws.append(headers)
    style_head(ws, len(headers))
    st_cn = {"idle": "待命", "enroute": "前往中", "onsite": "现场处置", "returning": "返回中"}
    for g in groups:
        ws.append([
            g.get("name") or g.get("id"), g.get("car") or "—",
            g.get("carStatus") or "正常", "、".join(g.get("officers") or []),
            g.get("shift") or "白班", "是" if g.get("onDuty", True) else "否",
            "是" if g.get("available") else "否",
            IDX2SID.get(g.get("home"), "—"),
            st_cn.get(g.get("status"), g.get("status")), int(g.get("done", 0)),
        ])
    widths(ws, [24, 12, 12, 16, 8, 10, 9, 11, 12, 10])
    ws.freeze_panes = "A2"
    print_setup(ws, 10)

    # 打开文件时默认停在“工单明细”，打印时默认也是这一页；要看汇总再点“总体概览”
    wb.active = wb.sheetnames.index("工单明细")

    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()


@app.post("/api/tasks/<tid>/report.pdf")
def api_report_pdf(tid):
    data = request.get_json(silent=True) or {}
    with LOCK:                       # 先拷一份，打印 PDF 时不再占着锁，避免卡住页面推进
        t = copy.deepcopy(TASKS.get(tid))
    if not t:
        return jsonify({"error": "task not found"}), 404
    html_text = build_report_html(t, data.get("mapSvg") or "")
    out = BASE / "数据" / f"_report_{uuid.uuid4().hex}.pdf"
    try:
        _chrome_pdf(html_text, out)
        blob = out.read_bytes()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        try:
            out.unlink()
        except OSError:
            pass
    return Response(blob, mimetype="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=report_{tid}.pdf"})


@app.get("/api/tasks/<tid>/report.xlsx")
def api_report_xlsx(tid):
    with LOCK:
        t = copy.deepcopy(TASKS.get(tid))
    if not t:
        return jsonify({"error": "task not found"}), 404
    try:
        blob = _build_xlsx(t)
    except Exception as exc:
        return jsonify({"error": f"生成 Excel 失败：{exc}"}), 500
    return send_file(io.BytesIO(blob), as_attachment=True,
                     download_name=f"report_{tid}.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def migrate_state(st, created=""):
    """旧任务没有工单优先级 / 资源台账字段，启动时补齐，保证回看和报表不空。"""
    if not isinstance(st, dict):
        return
    if st.get("startMinutes") is None:
        st["startMinutes"] = 6 * 60        # 老任务都是早上 6 点开局
    if not st.get("startDate"):
        created = str(created or st.get("createdAt") or "")[:10]
        st["startDate"] = created if re.match(r"\d{4}-\d{2}-\d{2}$", created) else date.today().isoformat()
    st["dayType"] = day_type_at(st["startDate"], max(0, int(st.get("day", 1)) - 1))
    for g in st.get("groups") or []:
        tail = g.get("id", "").split("-")[-1]
        n = int(tail) if tail.isdigit() else 1
        g["car"] = g.get("car") or f"警A·{n:03d}"
        g["carStatus"] = g.get("carStatus") or "正常"
        g["officers"] = g.get("officers") or [
            OFFICER_NAMES[(n * 2 - 2) % len(OFFICER_NAMES)],
            OFFICER_NAMES[(n * 2 - 1) % len(OFFICER_NAMES)]]
        if "onDuty" not in g:
            g["onDuty"] = True
        g["dutyNote"] = g.get("dutyNote") or ("在岗" if g["onDuty"] else "轮休")
        g["shift"] = g.get("shift") or "白班"
    for x in st.get("tasks") or []:
        x["source"] = x.get("source") or ("manual" if x.get("manual") else "auto")
        x["type"] = x.get("type") or "拥堵疏导"
        if not x.get("priority"):
            lk = x.get("levelKey")
            x["priority"] = 1 if lk == "bad" else (2 if lk == "warn" else 3)
        x["priority"] = int(x["priority"])
        x["sla"] = int(x.get("sla") or SLA_TICKS[x["priority"]])
        if x.get("createdTick") is None:
            # 老任务里还在跑的工单，从当前时刻重新计时，避免一启动就集体超时
            x["createdTick"] = int(st.get("tick", 0)) if x.get("status") in (
                "pending", "enroute", "onsite") else 0
        x["dueTick"] = x.get("dueTick") or (x["createdTick"] + x["sla"])
        x["escalated"] = int(x.get("escalated") or 0)
        x["createdClock"] = x.get("createdClock") or clock_at(x.get("created") or 0)
        x["arrivedClock"] = x.get("arrivedClock") or (
            clock_at(x["arrived"]) if x.get("arrived") is not None else "")
        x["closedClock"] = x.get("closedClock") or (
            clock_at(x["closed"]) if x.get("closed") is not None else "")
        x["addr"] = x.get("addr") or f"{x.get('line', '')}{x.get('sid', '')} 附近"
        x["caller"] = x.get("caller") or ("手动改派" if x.get("manual") else "系统自动派警")
        if not x.get("groupName"):
            x["groupName"] = "待派" if not x.get("group") else str(x.get("group"))
        if not x.get("result"):
            if x.get("status") == "cancel":
                x["result"] = "路况缓解，自动撤单"
            elif x.get("status") == "done":
                x["result"] = "处置完毕"


def boot():
    load_ai()                        # 先读 AI 偏好，旧任务没存策略时用它补
    load_notify()                    # 通知渠道（飞书 / 企业微信）
    existed = RECORD_FILE.exists()
    load_records()
    for t in TASKS.values():
        if not t.get("policy"):
            t["policy"] = policy_of(AI, t.get("groupCount") or GROUP_COUNT)
        if isinstance(t.get("state"), dict) and not t["state"].get("policy"):
            t["state"]["policy"] = t["policy"]
        migrate_state(t.get("state"), t.get("createdAt"))
    if not TASKS and not existed:      # 第一次启动给一个现成样例，演示可以直接点进去
        create_task("典型样例 · 全线 20 组", ["城区道路", "高速外围"], GROUP_COUNT,
                    start_minutes=6 * 60)
    atexit.register(save_records)


threading.Thread(target=live_weather_loop, daemon=True).start()


if __name__ == "__main__":
    boot()
    # threaded=True：底图瓦片是并发请求，串行会把首屏拖慢
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "8766")),
            debug=False, threaded=True)
