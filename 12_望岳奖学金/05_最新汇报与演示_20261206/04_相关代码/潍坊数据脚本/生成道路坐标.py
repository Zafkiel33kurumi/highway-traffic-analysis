# 把 OpenStreetMap 道路线形整理成指挥平台用的坐标文件。
# 数据来自 Overpass（/tmp/osm_all.json，按路名精确匹配；/tmp/osm_missing.json 补别名和编号）。
# 同名异地道路用"最大连续簇"筛掉，避免把不同乡镇的路硬连成一条长线。
import json
import math
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
PLATFORM = BASE / "09_警力调度演示" / "数据"
RAW_DIR = BASE / "12_潍坊路况" / "01_原始数据"
OSM_ALL = RAW_DIR / "OSM道路线形.json"
OSM_MISS = RAW_DIR / "OSM缺失道路补充.json"
PHOTON = Path("/tmp/photon_roads.json")
OUT = PLATFORM / "潍坊道路坐标.json"

# 潍坊主城区及周边外包框
LON0, LON1 = 118.85, 119.55
LAT0, LAT1 = 36.40, 37.00

ALLOWED = {"motorway", "trunk", "primary", "secondary", "tertiary",
           "unclassified", "residential", "living_street", "road",
           "motorway_link", "trunk_link", "primary_link",
           "secondary_link", "tertiary_link"}

HIGHWAY_NAMES = {"G1815潍日高速", "G20青银高速", "S16荣潍高速", "S6济潍高速",
                 "223省道", "309国道"}

# 路名在 OSM 里换了写法时手工指定
ALIAS = {
    "宝通街高架路辅路": ["宝通街高架路"],
    "潍州南路": ["潍州路"],
    "东外环": ["东外环路"],
    "G1815潍日高速": ["潍日高速", "G1815"],
}


def variants(name):
    out = list(ALIAS.get(name, [])) + [name]
    m = re.match(r"^([GS])(\d+)(.+)$", name)
    if m:
        out += [m.group(1) + m.group(2), m.group(3)]
    if name.endswith("省道"):
        out.append("S" + name[:-2])
    if name.endswith("国道"):
        out.append("G" + name[:-2])
    if name.endswith("县道"):
        out.append("X" + name[:-2])
    seen = []
    for v in out:
        if v and v not in seen:
            seen.append(v)
    return seen


def way_points(el):
    return [(g["lon"], g["lat"]) for g in el.get("geometry") or []
            if "lon" in g and "lat" in g]


def way_len(pts):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def centroid(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def thin(points, step=0.000045):
    if len(points) <= 2:
        return points
    out = [points[0]]
    for p in points[1:-1]:
        if abs(p[0] - out[-1][0]) + abs(p[1] - out[-1][1]) >= step:
            out.append(p)
    out.append(points[-1])
    return out


def clip(points):
    inside = [p for p in points if LON0 <= p[0] <= LON1 and LAT0 <= p[1] <= LAT1]
    if len(inside) < 2:
        return []
    segs, cur = [], [inside[0]]
    for prev, p in zip(inside, inside[1:]):
        if abs(p[0] - prev[0]) + abs(p[1] - prev[1]) > 0.02:
            if len(cur) >= 2:
                segs.append(cur)
            cur = [p]
        else:
            cur.append(p)
    if len(cur) >= 2:
        segs.append(cur)
    return segs


def longest_mid(segs):
    best, bl = None, -1
    for seg in segs:
        length = way_len(seg)
        if length > bl:
            bl, best = length, seg
    return best[len(best) // 2] if best else None


def largest_cluster(ways):
    """把 way 按质心距离聚类，取总长度最大的一簇（通常就是主城区那一段）。"""
    n = len(ways)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    for i in range(n):
        ci = ways[i]["c"]
        for j in range(i + 1, n):
            cj = ways[j]["c"]
            if abs(ci[0] - cj[0]) + abs(ci[1] - cj[1]) < 0.04:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(ways[i])
    return max(groups.values(), key=lambda g: sum(w["len"] for w in g))


def from_photon(pts):
    pts = [tuple(p) for p in pts if LON0 <= p[0] <= LON1 and LAT0 <= p[1] <= LAT1]
    if not pts:
        return []
    best, bestn = None, -1
    for a in pts:
        n = sum(1 for b in pts if abs(a[0] - b[0]) + abs(a[1] - b[1]) < 0.09)
        if n > bestn:
            bestn, best = n, a
    pts = [p for p in pts if abs(best[0] - p[0]) + abs(best[1] - p[1]) < 0.09]
    pts = list(dict.fromkeys(pts))
    if len(pts) < 2:
        return [[list(pts[0])]] if pts else []
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    ux, uy = math.cos(theta), math.sin(theta)
    pts.sort(key=lambda p: (p[0] - mx) * ux + (p[1] - my) * uy)
    return [pts]


def main():
    roads = json.loads((PLATFORM / "潍坊道路.json").read_text(encoding="utf-8"))
    data = json.loads(OSM_ALL.read_text(encoding="utf-8")) if OSM_ALL.exists() else {"elements": []}
    miss = json.loads(OSM_MISS.read_text(encoding="utf-8")) if OSM_MISS.exists() else {"elements": []}
    photon = json.loads(PHOTON.read_text(encoding="utf-8")) if PHOTON.exists() else {}

    by_name = {}
    for el in data.get("elements", []) + miss.get("elements", []):
        n = (el.get("tags") or {}).get("name") or ""
        if n:
            by_name.setdefault(n, []).append(el)

    out = {"meta": {"source": "OpenStreetMap", "basemap": "高德地图",
                    "bbox": [LON0, LAT0, LON1, LAT1]}, "roads": {}}
    missing, fallback = [], []
    for r in roads:
        name = r["name"]
        els = []
        for v in variants(name):
            els += by_name.get(v, [])
        if name == "223省道":       # OSM 里这段叫“大九路”，带 S223 编号
            els += [e for e in miss.get("elements", [])
                    if (e.get("tags") or {}).get("ref") == "S223"
                    and (e.get("tags") or {}).get("name") == "大九路"]
        if name == "309国道":       # 东段 OSM 叫“潍胶路 / 九龙大道”
            els += [e for e in miss.get("elements", [])
                    if (e.get("tags") or {}).get("ref") == "G309"
                    and (e.get("tags") or {}).get("name") in ("潍胶路", "九龙大道")]

        ways, seen = [], set()
        for el in els:
            tags = el.get("tags") or {}
            if tags.get("highway") not in ALLOWED or el.get("id") in seen:
                continue
            seen.add(el.get("id"))
            pts = way_points(el)
            if len(pts) < 2:
                continue
            if name == "潍州南路":   # 只取潍州路南段，避免整条重复
                pts = [p for p in pts if p[1] < 36.72]
                if len(pts) < 2:
                    continue
            ways.append({"pts": pts, "c": centroid(pts), "len": way_len(pts)})
        if not ways:
            segs = from_photon(photon.get(name, []))
            if segs:
                fallback.append(name)
        else:
            inside = [w for w in ways
                      if any(LON0 <= p[0] <= LON1 and LAT0 <= p[1] <= LAT1 for p in w["pts"])]
            if inside:
                ways = inside
            if name not in HIGHWAY_NAMES and len(ways) > 1:
                ways = largest_cluster(ways)
            segs = []
            for w in ways:
                segs += clip(thin(w["pts"]))
        if not segs:
            missing.append(name)
            continue
        center = longest_mid(segs)
        out["roads"][str(r["idx"])] = {
            "name": name, "line": r["line"],
            "paths": [[[round(x, 6), round(y, 6)] for x, y in seg] for seg in segs],
            "center": [round(center[0], 6), round(center[1], 6)],
            "source": "OSM" if name not in fallback else "Photon",
        }

    out["meta"]["roads"] = len(out["roads"])
    out["meta"]["missing"] = missing
    out["meta"]["fallback"] = fallback
    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("道路", len(out["roads"]), "/", len(roads),
          "缺失", len(missing), "Photon 兜底", len(fallback))
    if missing:
        print("缺失：", "、".join(missing))
    print("输出", OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
