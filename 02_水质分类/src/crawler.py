# -*- coding: utf-8 -*-
"""
国家水质自动综合监管平台 数据采集（加分项）

站点：https://szzdjc.cnemc.cn:8070/GJZ/Business/Publish/RealDatas.html
接口：POST /GJZ/Ajax/Publish.ashx   action=getRealDatas

实现要点
1. 接口匿名可访问，实测无需登录 Cookie；脚本仍保留 --cookie 参数，若平台后续
   收紧权限，把浏览器里复制的 Cookie 头传入即可（形如 "ASP.NET_SessionId=..."）。
2. 单元格返回的是 HTML（<span title="原始值：7.09">7.1</span>），页面显示值经过
   四舍五入，因此优先从 title 里取原始精度值，取不到再回退到可见文本。
3. 分页抓取（PageIndex 递增）并带 3 次指数退避重试，避免偶发超时中断。
4. 每次运行落一份带时间戳的快照，用 --merge 追加进 data/water_all.csv 并去重，
   形成可持续累积的数据集——这正是课堂要求「爬虫抓取数据构建数据集」的落点。

用法
    python src/crawler.py                # 抓一份全国快照
    python src/crawler.py --merge        # 抓取并合并进总表
    python src/crawler.py --cookie "..."  # 需要登录态时传入
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import time
from pathlib import Path

import pandas as pd
import requests
import urllib3

urllib3.disable_warnings()

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ALL_CSV = ROOT / "data" / "water_all.csv"

BASE = "https://szzdjc.cnemc.cn:8070"
API = BASE + "/GJZ/Ajax/Publish.ashx"
REFERER = BASE + "/GJZ/Business/Publish/RealDatas.html"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

TAG = re.compile(r"<[^>]+>")
RAWVAL = re.compile(r"原始值[:：]\s*([\-0-9.]+)")


def cell_value(html: str) -> str:
    """从带 <span title='原始值：x'> 的单元格里取原始精度数值"""
    if html is None:
        return ""
    m = RAWVAL.search(html)
    if m:
        return m.group(1)
    txt = TAG.sub("", html).replace("&nbsp;", " ").strip()
    return txt


def make_session(cookie: str | None) -> requests.Session:
    s = requests.Session()
    s.verify = False
    s.headers.update({"User-Agent": UA, "Referer": REFERER,
                      "X-Requested-With": "XMLHttpRequest",
                      "Accept": "application/json, text/javascript, */*; q=0.01"})
    if cookie:
        s.headers["Cookie"] = cookie
    return s


def fetch_page(s: requests.Session, page: int, size: int, retries: int = 3) -> dict:
    payload = {"action": "getRealDatas", "AreaID": "", "RiverID": "",
               "MNName": "", "PageIndex": page, "PageSize": size}
    for k in range(retries):
        try:
            r = s.post(API, data=payload, timeout=30)
            r.raise_for_status()
            data = r.json()
            if data.get("result") != 1:
                raise ValueError(f"接口返回 result={data.get('result')}")
            return data
        except Exception as exc:
            if k == retries - 1:
                raise
            wait = 2 ** k * 2
            print(f"  第 {page} 页失败（{type(exc).__name__}: {exc}），{wait}s 后重试")
            time.sleep(wait)


def crawl(cookie: str | None = None, size: int = 200, max_pages: int = 200) -> pd.DataFrame:
    s = make_session(cookie)
    first = fetch_page(s, 1, size)
    thead = [TAG.sub("", h).replace("\n", "").replace("(℃)", "(℃)") for h in first["thead"]]
    thead = [re.sub(r"\(.*?\)", lambda m: m.group(0), h) for h in thead]
    total_rows = first["records"]
    pages = min(max_pages, -(-total_rows // size))
    now = dt.datetime.now()
    print(f"共 {total_rows} 条记录 / {pages} 页，开始抓取……")

    rows = []
    for p in range(1, pages + 1):
        data = first if p == 1 else fetch_page(s, p, size)
        for row in data["tbody"]:
            vals = [cell_value(c) for c in row]
            if len(vals) > len(thead):          # 个别行多出操作列，截断
                vals = vals[:len(thead)]
            rows.append(vals + [now.strftime("%Y/%m/%d %H:%M:%S")])
        print(f"  第 {p}/{pages} 页，累计 {len(rows)} 条")
        time.sleep(0.6)                          # 温和限速，避免给对方造成压力

    cols = thead + ["爬取时间"]
    df = pd.DataFrame(rows, columns=cols)
    # 监测时间只有 "12-11 10:00"，补全年份为 YYYY/M/D H:MM
    def norm_time(x):
        m = re.match(r"^(\d{1,2})-(\d{1,2})\s+(\d{1,2}):(\d{2})$", str(x).strip())
        if m:
            return f"{now.year}/{int(m.group(1))}/{int(m.group(2))} {int(m.group(3))}:{m.group(4)}"
        return str(x).strip()

    df["监测时间"] = df["监测时间"].map(norm_time)
    # 未监测类（-1）与全空列不进入数据集
    df = df[df["水质类别"].astype(str).str.strip() != "-1"]
    df = df.loc[:, [c for c in df.columns if not df[c].astype(str).eq("--").all()]]
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true", help="合并进 data/water_all.csv")
    ap.add_argument("--cookie", default=None, help="需要登录态时传入 Cookie 头")
    ap.add_argument("--size", type=int, default=200)
    args = ap.parse_args()

    df = crawl(args.cookie, args.size)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    snap = RAW_DIR / f"water_{stamp}.csv"
    df.to_csv(snap, index=False, encoding="utf-8-sig")
    print(f"快照已保存：{snap}（{len(df)} 行 × {df.shape[1]} 列）")

    if args.merge:
        if ALL_CSV.exists():
            old = pd.read_csv(ALL_CSV, encoding="utf-8-sig")
            new = pd.concat([old, df], ignore_index=True, sort=False)
        else:
            new = df
        key = ["省份", "断面名称", "监测时间"]
        before = len(new)
        new = new.drop_duplicates(subset=key, keep="last")
        new.to_csv(ALL_CSV, index=False, encoding="utf-8-sig")
        print(f"合并完成：{before} -> {len(new)} 行，写入 {ALL_CSV}")


if __name__ == "__main__":
    main()
