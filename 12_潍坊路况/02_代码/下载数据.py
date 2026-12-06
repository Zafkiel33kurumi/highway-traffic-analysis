# ===================== 下载潍坊「历史交通路况信息」 =====================
# 数据来源：山东公共数据开放网 · 潍坊市交通局
#   https://data.sd.gov.cn/portal/catalog/1019d73a27254a04933223e0f9039d9c
# 开放属性：无条件开放（注册后可下载，本接口无需登录即可取文件）
#
# 用法：python3 12_潍坊路况/02_代码/下载数据.py

from pathlib import Path
import hashlib
import json
import time

import requests

BASE = "https://data.sd.gov.cn/portal"
CATA_ID = "1019d73a27254a04933223e0f9039d9c"
CATA_NAME = "历史交通路况信息"
OUT = Path(__file__).resolve().parents[1] / "01_原始数据"
META = OUT / "文件清单.json"

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
    "Referer": f"{BASE}/catalog/{CATA_ID}",
})


def list_files():
    r = SESSION.get(f"{BASE}/catalog/getResourceWithFormat",
                    params={"cataId": CATA_ID, "pageNum": 1, "pageSize": 100,
                            "fileFormat": ""},
                    timeout=30)
    r.raise_for_status()
    payload = r.json()
    if payload.get("code") != 0:
        raise SystemExit(f"文件列表接口异常：{payload}")
    return payload["object"]["records"]


def download(rec):
    name = f'{rec["fileName"]}.{rec["fileFormat"]}'
    target = OUT / name
    if target.exists() and target.stat().st_size == rec["fileSize"]:
        print(f"已存在，跳过 {name}")
        return target
    r = SESSION.get(f"{BASE}/catalog/download",
                    params={"cataId": CATA_ID, "cataName": CATA_NAME,
                            "fileName": name, "idInRc": rec["idInRc"]},
                    timeout=180)
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    if "html" in ctype.lower():
        raise SystemExit(f"{name} 返回了网页而不是文件，可能需要登录：{ctype}")
    target.write_bytes(r.content)
    digest = hashlib.sha256(r.content).hexdigest()[:16]
    print(f"已下载 {name}（{len(r.content)/1048576:.2f} MB，sha256:{digest}）")
    return target


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = list_files()
    csvs = [x for x in records if x["fileFormat"] == "csv"]
    print(f"目录共 {len(records)} 个文件，其中 CSV {len(csvs)} 个")

    manifest = []
    for rec in csvs:
        target = download(rec)
        manifest.append({
            "fileName": target.name,
            "rows": rec["dataCount"],
            "bytes": rec["fileSize"],
            "isApply": rec["isApply"],
            "snapshot": time.strftime("%Y-%m-%d %H:%M:%S",
                                      time.localtime(rec["updateTime"] / 1000)),
            "idInRc": rec["idInRc"],
        })
    META.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单已写入 {META}")


if __name__ == "__main__":
    main()
