import csv
import json
import math
import os
import re
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    import akshare as ak
    HAS_AKSHARE = True
except ImportError:
    HAS_AKSHARE = False

# ==============================================================================
# 1. 量化紀律與四階段判定參數設定
# ==============================================================================
DISCIPLINE_CONFIG = {
    "sma200_slope_min": -1.0,    # 200D斜率最低容忍值 (%)，低於此值視為年線仍向下
    "bias50_gold_min": 2.0,      # 50D乖離黃金起漲下限 (%)
    "bias50_gold_max": 8.0,      # 50D乖離黃金起漲上限 (%)
    "bias50_ban_max": 12.0,      # 50D乖離嚴禁追高紅線 (%)
    "vol_weak_max": 1.2,         # 無量虛破上限 (倍)
    "vol_ideal_min": 1.5,        # 健康放量下限 (倍)
    "vol_ideal_max": 3.5,        # 健康放量上限 (倍)
    "vol_blowoff_min": 5.0,      # 天量派發警戒線 (倍)
}

LOCAL_UNIVERSE_FILE = "hk_connect_universe.json"

# 當本地名單與外部名單源皆不可用時的港股通核心備援池
FALLBACK_GGT_STOCKS = [
    ("0020.HK", "SENSE TIME-W (商湯-W)"),
    ("0175.HK", "GEELY AUTO (吉利汽車)"),
    ("0241.HK", "ALI HEALTH (阿里健康)"),
    ("0268.HK", "KINGDEE INT'L (金蝶國際)"),
    ("0285.HK", "BYD ELECTRONIC (比亞迪電子)"),
    ("0291.HK", "CHINA RES BEER (華潤啤酒)"),
    ("0388.HK", "HKEX (香港交易所)"),
    ("0522.HK", "ASMPT"),
    ("0669.HK", "TECHTRONIC IND (創科實業)"),
    ("0697.HK", "SHOUCHENG (首程控股)"),
    ("0700.HK", "TENCENT (騰訊控股)"),
    ("0762.HK", "CHINA UNICOM (中國聯通)"),
    ("0857.HK", "PETROCHINA (中國石油股份)"),
    ("0883.HK", "CNOOC (中國海洋石油)"),
    ("0939.HK", "CCB (建設銀行)"),
    ("0941.HK", "CHINA MOBILE (中國移動)"),
    ("0981.HK", "SMIC (中芯國際)"),
    ("0992.HK", "LENOVO GROUP (聯想集團)"),
    ("1024.HK", "KUAISHOU-W (快手-W)"),
    ("1065.HK", "TIANJIN CAPITAL ENVIRONMENTAL PROTECTION GROUP COMPANY LIMITED"),
    ("1088.HK", "CHINA SHENHUA (中國神華)"),
    ("1093.HK", "CSPC PHARMA (石藥集團)"),
    ("1109.HK", "CHINA RES LAND (華潤置地)"),
    ("1177.HK", "SINO BIOPHARM (中國生物製藥)"),
    ("1211.HK", "BYD COMPANY (比亞迪股份)"),
    ("1299.HK", "AIA (友邦保險)"),
    ("1347.HK", "HUA HONG SEMI (華虹半導體)"),
    ("1398.HK", "ICBC (工商銀行)"),
    ("1686.HK", "SUNEVISION (新意網集團)"),
    ("1772.HK", "GANFENGLITHIUM (贛鋒鋰業)"),
    ("1810.HK", "XIAOMI-W (小米集團-W)"),
    ("1816.HK", "CGN POWER (中廣核電力)"),
    ("1928.HK", "SANDS CHINA LTD (金沙中國有限公司)"),
    ("1997.HK", "WHARF REAL ESTATE INVESTMENT COMPANY LIMITED"),
    ("2015.HK", "LI AUTO-W (理想汽車-W)"),
    ("2020.HK", "ANTA SPORTS PRODUCTS LIMITED -HKD TRADED SHARES"),
    ("2269.HK", "WUXI BIO (藥明生物)"),
    ("2276.HK", "CONANT OPTICAL (康耐特光學)"),
    ("2318.HK", "PING AN (中國平安)"),
    ("2319.HK", "MENGNIU DAIRY (蒙牛乳業)"),
    ("2331.HK", "LI NING (李寧)"),
    ("2359.HK", "WUXI APPTEC (藥明康德)"),
    ("2382.HK", "SUNNY OPTICAL (舜宇光學科技)"),
    ("2588.HK", "BOC AVIATION LIMITED"),
    ("2628.HK", "CHINA LIFE (中國人壽)"),
    ("2880.HK", "LIAONING PORT CO., LTD."),
    ("2899.HK", "ZIJIN MINING (紫金礦業)"),
    ("3690.HK", "MEITUAN-W (美團-W)"),
    ("3888.HK", "KINGSOFT (金山軟件)"),
    ("3968.HK", "CM BANK (招商銀行)"),
    ("3988.HK", "BANK OF CHINA (中國銀行)"),
    ("6060.HK", "ZHONGAN ONLINE (眾安在線)"),
    ("6160.HK", "BEIGENE (百濟神州)"),
    ("6166.HK", "CIG (劍橋科技)"),
    ("6618.HK", "JD HEALTH (京東健康)"),
    ("6690.HK", "HAIER SMARTHOME (海爾智家)"),
    ("6862.HK", "HAIDILAO (海底撈)"),
    ("9618.HK", "JD-SW (京東集團-SW)"),
    ("9626.HK", "BILIBILI-W (嗶哩嗶哩-W)"),
    ("9660.HK", "HORIZONROBOT-W (地平線機器人-W)"),
    ("9866.HK", "NIO-SW (蔚來-SW)"),
    ("9868.HK", "XPENG-W (小鵬汽車-W)"),
    ("9880.HK", "UBTECH ROBOTICS (優必選)"),
    ("9888.HK", "BIDU-SW (百度集團-SW)"),
    ("9926.HK", "AKESO (康方生物)"),
    ("9961.HK", "TRIP.COM-S (攜程集團-S)"),
    ("9981.HK", "WOER HEAT-SHRINKABLE (沃爾核材)"),
    ("9988.HK", "BABA-W (阿里巴巴-W)"),
    ("9992.HK", "POP MART (泡泡瑪特)"),
    ("9999.HK", "NTES-S (網易-S)"),
]


def _safe_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def normalize_hk_ticker(raw_code: str) -> str:
    """將 5 位或 4 位港股代碼統一轉為 yfinance 格式 (如 01997 -> 1997.HK, 00700 -> 0700.HK)"""
    digits = "".join(ch for ch in str(raw_code) if ch.isdigit())
    if not digits:
        return ""
    num = int(digits)
    if num <= 0 or num >= 10000:
        return ""
    return f"{num:04d}.HK"


# ==============================================================================
# 2. 獲取港股通成分股名單與北水（南向資金）淨買賣數據
# ==============================================================================
def _load_local_ggt_csv(filepath: str = LOCAL_UNIVERSE_FILE) -> List[Tuple[str, str]]:
    """讀取倉庫內的靜態港股通名單檔（自動支援 JSON 與 TXT/CSV 格式）"""
    if not os.path.exists(filepath):
        return []

    items: List[Tuple[str, str]] = []
    seen = set()
    try:
        if filepath.lower().endswith(".json"):
            with open(filepath, "r", encoding="utf-8-sig") as f:
                data = json.load(f)

            # 自動相容多種常見 JSON 結構
            records = data
            if isinstance(data, dict):
                for key in ("stocks", "tickers", "universe", "data", "items", "list"):
                    if key in data and isinstance(data[key], (list, dict)):
                        records = data[key]
                        break

            if isinstance(records, dict):
                for k, v in records.items():
                    tk = normalize_hk_ticker(k)
                    nm = str(v.get("name") or v.get("title") or tk) if isinstance(v, dict) else str(v or tk)
                    if tk and tk not in seen:
                        seen.add(tk)
                        items.append((tk, nm.strip()))
            elif isinstance(records, list):
                for entry in records:
                    if isinstance(entry, str):
                        tk = normalize_hk_ticker(entry)
                        nm = tk
                    elif isinstance(entry, dict):
                        raw_tk = str(
                            entry.get("ticker")
                            or entry.get("code")
                            or entry.get("symbol")
                            or entry.get("stock_code")
                            or ""
                        )
                        tk = normalize_hk_ticker(raw_tk)
                        nm = str(
                            entry.get("name")
                            or entry.get("title")
                            or entry.get("stock_name")
                            or tk
                        ).strip()
                    elif isinstance(entry, (list, tuple)) and len(entry) >= 1:
                        tk = normalize_hk_ticker(str(entry[0]))
                        nm = str(entry[1]).strip() if len(entry) >= 2 and entry[1] else tk
                    else:
                        continue

                    if tk and tk not in seen:
                        seen.add(tk)
                        items.append((tk, nm))
        else:
            with open(filepath, "r", encoding="utf-8-sig") as f:
                for line in f:
                    raw_line = line.strip()
                    if not raw_line or raw_line.startswith("#"):
                        continue
                    parts = re.split(r'[,\t]+|\s{2,}|\s+', raw_line, maxsplit=1)
                    raw_tk = parts[0].strip().strip('"')
                    if not raw_tk or raw_tk.lower() in ("code", "ticker", "代號", "代碼"):
                        continue
                    tk = normalize_hk_ticker(raw_tk)
                    nm = parts[1].strip().strip('"') if len(parts) >= 2 and parts[1].strip() else tk
                    if tk and tk not in seen:
                        seen.add(tk)
                        items.append((tk, nm))
    except Exception as e:
        print(f"[WARN] 讀取本地名單檔 {filepath} 失敗: {e}")

    return items




def _fetch_hkex_official_ggt() -> List[Tuple[str, str]]:
    """從港交所官網 (HKEX) 嘗試獲取最新港股通合資格證券名單"""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }
    urls = [
        "https://www.hkex.com.hk/eng/csm/ws/StockList.asmx/GetStockList?market=HK&type=2",
        "https://www.hkex.com.hk/-/media/HKEX-Market/Mutual-Market/Stock-Connect/Eligible-Stocks/View-All-Eligible-Securities_xls/SSE_Securities_on_the_List_of_Eligible_Securities.csv",
    ]
    try:
        page_url = "https://www.hkex.com.hk/Mutual-Market/Stock-Connect/Eligible-Stocks/View-All-Eligible-Securities?sc_lang=zh-HK"
        resp = requests.get(page_url, headers=headers, timeout=15)
        if resp.status_code == 200:
            csv_links = re.findall(r'href=["\']([^"\']+Eligible[^"\']+\.csv)["\']', resp.text, re.IGNORECASE)
            for link in csv_links:
                full_url = link if link.startswith("http") else f"https://www.hkex.com.hk{link}"
                if full_url not in urls:
                    urls.insert(0, full_url)
    except Exception:
        pass

    items: List[Tuple[str, str]] = []
    seen = set()

    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=20)
            if r.status_code != 200 or not r.content:
                continue

            if url.endswith(".csv"):
                text = r.content.decode("utf-8-sig", errors="ignore")
                lines = [ln for ln in text.splitlines() if ln.strip()]
                for ln in lines:
                    parts = [p.strip().strip('"') for p in ln.split(",")]
                    if len(parts) >= 2:
                        tk = normalize_hk_ticker(parts[0])
                        nm = parts[1].strip()
                        raw_digits = "".join(ch for ch in parts[0] if ch.isdigit())
                        if raw_digits.startswith("8") and len(raw_digits) == 5:
                            continue
                        if tk and nm and not nm.isdigit() and tk not in seen:
                            seen.add(tk)
                            items.append((tk, nm))
            else:
                data = r.json()
                rows = data if isinstance(data, list) else data.get("data", [])
                for row in rows:
                    code = str(row.get("code") or row.get("StockCode") or "")
                    name = str(row.get("name") or row.get("StockName") or "").strip()
                    tk = normalize_hk_ticker(code)
                    if tk and name and tk not in seen:
                        seen.add(tk)
                        items.append((tk, name))

            if len(items) >= 200:
                print(f"[INFO] 成功從港交所官網獲取 {len(items)} 隻港股通標的")
                return items
        except Exception:
            continue

    return items


def fetch_ggt_universe() -> List[Tuple[str, str]]:
    """
    獲取港股通名單優先順序：
    1. 本地靜態名單檔 ggt_list.csv（最穩定，完全不受雲端 IP 封鎖影響）
    2. 港交所官網動態名單
    3. akshare 東方財富介面（帶重試）
    4. 內置 70 隻核心名單
    """
    local_items = _load_local_ggt_csv(LOCAL_UNIVERSE_FILE)
    if len(local_items) >= 50:
        print(f"[INFO] 成功讀取本地名單檔 {LOCAL_UNIVERSE_FILE}（共 {len(local_items)} 隻港股通標的）")
        return local_items

    hkex_items = _fetch_hkex_official_ggt()
    if len(hkex_items) >= 200:
        return hkex_items

    if HAS_AKSHARE:
        for attempt in range(1, 3):
            try:
                df = ak.stock_hk_ggt_components_em()
                if df is not None and not df.empty:
                    code_col = next((c for c in df.columns if "代碼" in c or "代码" in c), None)
                    name_col = next((c for c in df.columns if "名稱" in c or "名称" in c), None)
                    if code_col and name_col:
                        items = []
                        seen = set()
                        for _, r in df.iterrows():
                            tk = normalize_hk_ticker(r[code_col])
                            nm = str(r[name_col]).strip()
                            if tk and tk not in seen:
                                seen.add(tk)
                                items.append((tk, nm))
                        if len(items) >= 50:
                            print(f"[INFO] 成功從 akshare 獲取 {len(items)} 隻港股通標的")
                            return items
            except Exception as e:
                print(f"[WARN] akshare 港股通名單第 {attempt} 次嘗試受限 ({e})")
                time.sleep(2 * attempt)

    print(f"[INFO] 使用內置港股通核心名單（共 {len(FALLBACK_GGT_STOCKS)} 隻）")
    return FALLBACK_GGT_STOCKS


def fetch_southbound_net_flows() -> Dict[str, float]:
    """
    嘗試獲取港股通（南向資金）個股淨買賣額（單位：百萬港元）。
    若外部介面超時或無數據，回傳空字典而不中斷。
    """
    flows: Dict[str, float] = {}
    if not HAS_AKSHARE:
        return flows

    for attempt in range(1, 3):
        try:
            df = ak.stock_hsgt_stock_statistics_em(symbol="南向")
            if df is not None and not df.empty:
                code_col = next((c for c in df.columns if "代碼" in c or "代码" in c), None)
                net_col = next((c for c in df.columns if "淨買" in c or "净买" in c), None)
                if code_col and net_col:
                    for _, r in df.iterrows():
                        tk = normalize_hk_ticker(r[code_col])
                        val = _safe_float(r[net_col], None)
                        if tk and val is not None:
                            flows[tk] = round(val / 1e6 if abs(val) > 10000 else val, 1)
                    if flows:
                        print(f"[INFO] 成功獲取 {len(flows)} 隻標的之北水淨買賣數據")
                        return flows
        except Exception as e:
            print(f"[WARN] 北水個股資金流第 {attempt} 次獲取受限 ({e})")
            time.sleep(2)

    return flows


# ==============================================================================
# 3. 技術指標、缺口與新版四階段量化風控核心邏輯
# ==============================================================================
def detect_unfilled_gap(df: pd.DataFrame, lookback: int = 10) -> str:
    """檢測近期是否存在尚未回補的向上跳空缺口"""
    if len(df) < lookback + 2:
        return "無"
    sub = df.tail(lookback + 1)
    highs = sub["High"].values
    lows = sub["Low"].values

    for i in range(len(sub) - 1, 0, -1):
        prev_high = highs[i - 1]
        curr_low = lows[i]
        if prev_high > 0 and curr_low > prev_high * 1.005:
            min_after = np.min(lows[i:])
            if min_after > prev_high:
                gap_pct = (curr_low - prev_high) / prev_high * 100
                return f"{prev_high:.2f}-{curr_low:.2f} (+{gap_pct:.1f}%)"
    return "無"


def classify_stage_and_advice(
    is_breakout_trigger: bool,
    is_uptrend_hold: bool,
    bias_50: float,
    bias_200: float,
    slope_200: float,
    vol_ratio: float,
    net_northbound: Optional[float] = None,
    rs_status: str = "",
    cfg: Dict[str, float] = DISCIPLINE_CONFIG,
) -> Tuple[str, str]:
    """
    核心判定邏輯：
    1. 強制要求站穩 200D 線上方 (bias_200 > 0) 且 200D 斜率 >= -1.0%，才可列為 Stage 2A 突破。
    2. 逐項拆解 50D乖離、20D量比、200D斜率 與 北水動向，生成精準歸因風控建議。
    """
    b50 = _safe_float(bias_50, 0.0)
    b200 = _safe_float(bias_200, 0.0)
    s200 = _safe_float(slope_200, 0.0)
    vr = _safe_float(vol_ratio, 0.0)
    nb = _safe_float(net_northbound, None)

    # --- A. 四階段判定 ---
    if is_breakout_trigger:
        if b200 <= 0 or s200 < cfg["sma200_slope_min"]:
            stage = "Stage 1B 築底試探"
        elif s200 < 0:
            stage = "Stage 2A 突破(年線走平)"
        else:
            stage = "Stage 2A 突破"
    elif is_uptrend_hold and b200 > 0 and s200 >= 0:
        stage = "Stage 2B 趨勢延續"
    elif b200 > 0 and b50 < 0:
        stage = "Stage 3 頂部震盪"
    else:
        stage = "Stage 4 弱勢整理"

    # --- B. 量化紀律逐項拆解 ---
    positives: List[str] = []
    warnings: List[str] = []

    if b200 <= 0:
        warnings.append(f"現價仍低於200D線({b200:+.2f}%)")
    elif s200 < 0:
        warnings.append(f"200D斜率待轉正({s200:+.1f}%)")

    if b50 > cfg["bias50_ban_max"]:
        warnings.append(f"50D乖離超禁追紅線(+{b50:.2f}%>+{cfg['bias50_ban_max']:.0f}%)")
    elif b50 > cfg["bias50_gold_max"]:
        warnings.append(f"50D乖離偏高(+{b50:.2f}%>+{cfg['bias50_gold_max']:.0f}%)")
    elif b50 < cfg["bias50_gold_min"]:
        warnings.append(f"50D乖離動能不足({b50:+.2f}%<+{cfg['bias50_gold_min']:.0f}%)")
    else:
        positives.append(f"50D乖離(+{b50:.2f}%)處黃金區")

    if vr >= cfg["vol_blowoff_min"]:
        warnings.append(f"天量脈衝({vr:.2f}x≥{cfg['vol_blowoff_min']:.1f}x)慎防派發")
    elif vr > cfg["vol_ideal_max"]:
        warnings.append(f"量比偏亢奮({vr:.2f}x>{cfg['vol_ideal_max']:.1f}x)")
    elif vr < cfg["vol_weak_max"]:
        warnings.append(f"量能不足({vr:.2f}x<{cfg['vol_weak_max']:.1f}x)")
    elif vr < cfg["vol_ideal_min"]:
        warnings.append(f"量比略低({vr:.2f}x，未達{cfg['vol_ideal_min']:.1f}x)")
    else:
        positives.append(f"量比健康({vr:.2f}x)")

    if nb is not None:
        if nb > 0:
            positives.append(f"北水淨買(+{nb:.1f}M)")
        elif nb < 0:
            warnings.append(f"北水淨賣({nb:.1f}M)")

    # --- C. 組合精準買賣條件與風控建議 ---
    if stage == "Stage 1B 築底試探":
        tag = "【未站穩年線／觀察】"
        action = "屬低位反彈非標準Stage 2A，須待放量站穩200D線再考慮。"
    elif stage in ("Stage 3 頂部震盪", "Stage 4 弱勢整理"):
        tag = "【非多頭結構／觀望】"
        action = "均線未呈多頭排列，按兄先弟後原則暫不開倉。"
    elif not warnings:
        tag = "【符合紀律／可試倉】"
        rs_note = f"且{rs_status}" if "領先" in rs_status else ""
        action = f"{'、'.join(positives)}{rs_note}，各項指標吻合，可按紀律分注切入。"
    elif vr >= cfg["vol_blowoff_min"] or b50 > cfg["bias50_ban_max"]:
        tag = "【高危派發／禁高追】"
        action = f"{'、'.join(warnings)}，嚴禁高追，防衝高回落。"
    elif vr < cfg["vol_weak_max"]:
        tag = "【謹慎防虛突破】"
        pos_str = f"雖{'、'.join(positives)}，惟" if positives else ""
        action = f"{pos_str}{'、'.join(warnings)}，須待盤中補量至{cfg['vol_ideal_min']:.1f}x以上再作確認。"
    else:
        tag = "【趨勢達標／等回踩】"
        pos_str = f"{'、'.join(positives)}，惟" if positives else ""
        action = f"{pos_str}{'、'.join(warnings)}，建議等縮量回踩令乖離收斂至+{cfg['bias50_gold_max']:.0f}%內。"

    return stage, f"{tag}{action}"


# ==============================================================================
# 4. 批量下載行情並計算全市場指標
# ==============================================================================
def run_market_scan() -> List[Dict[str, Any]]:
    universe = fetch_ggt_universe()
    nb_flows = fetch_southbound_net_flows()

    # 下載恆生指數作為 RS 基準（帶重試）
    print("[INFO] 正在下載恆生指數 (^HSI) 基準數據...")
    hsi_df = pd.DataFrame()
    for attempt in range(1, 4):
        try:
            hsi_df = yf.download("^HSI", period="1y", interval="1d", progress=False, auto_adjust=True)
            if hsi_df is not None and not hsi_df.empty:
                break
        except Exception:
            time.sleep(2)

    if isinstance(hsi_df.columns, pd.MultiIndex):
        hsi_df.columns = hsi_df.columns.get_level_values(0)
    hsi_close = hsi_df["Close"].dropna() if not hsi_df.empty else pd.Series(dtype=float)

    results: List[Dict[str, Any]] = []
    batch_size = 50
    total = len(universe)

    for start_idx in range(0, total, batch_size):
        batch = universe[start_idx: start_idx + batch_size]
        tickers = [t[0] for t in batch]
        name_map = dict(batch)
        print(f"[INFO] 掃描進度: {start_idx + 1} - {min(start_idx + batch_size, total)} / {total}")

        raw = None
        for attempt in range(1, 3):
            try:
                raw = yf.download(
                    tickers=tickers,
                    period="1y",
                    interval="1d",
                    group_by="ticker",
                    threads=True,
                    progress=False,
                    auto_adjust=True,
                )
                if raw is not None and not raw.empty:
                    break
            except Exception as e:
                print(f"[WARN] 批次下載第 {attempt} 次異常: {e}")
                time.sleep(2)

        if raw is None or raw.empty:
            continue

        for tk in tickers:
            try:
                if len(tickers) == 1:
                    df = raw.copy()
                else:
                    if tk not in raw.columns.get_level_values(0):
                        continue
                    df = raw[tk].copy()

                df = df.dropna(subset=["Close", "Volume"])
                if len(df) < 210:
                    continue

                close = df["Close"]
                vol = df["Volume"]

                curr_close = float(close.iloc[-1])
                prev_close = float(close.iloc[-2])
                if curr_close <= 0 or prev_close <= 0:
                    continue

                pct_chg = (curr_close - prev_close) / prev_close * 100.0

                sma50_series = close.rolling(50).mean()
                sma150_series = close.rolling(150).mean()
                sma200_series = close.rolling(200).mean()

                sma50 = float(sma50_series.iloc[-1])
                prev_sma50 = float(sma50_series.iloc[-2])
                sma150 = float(sma150_series.iloc[-1])
                sma200 = float(sma200_series.iloc[-1])
                sma200_20d_ago = float(sma200_series.iloc[-21])

                if any(math.isnan(x) or x <= 0 for x in [sma50, sma150, sma200, sma200_20d_ago]):
                    continue

                bias_50 = (curr_close - sma50) / sma50 * 100.0
                bias_200 = (curr_close - sma200) / sma200 * 100.0
                slope_200 = (sma200 - sma200_20d_ago) / sma200_20d_ago * 100.0

                avg_vol_20 = float(vol.iloc[-21:-1].mean())
                curr_vol = float(vol.iloc[-1])
                vol_ratio = (curr_vol / avg_vol_20) if avg_vol_20 > 0 else 0.0

                # RS 相對強度計算 (對比恆生指數)
                rs_status = "RS同步"
                if not hsi_close.empty:
                    aligned = pd.concat([close, hsi_close], axis=1, join="inner").dropna()
                    if len(aligned) >= 60:
                        rs_ratio = aligned.iloc[:, 0] / aligned.iloc[:, 1]
                        curr_rs = float(rs_ratio.iloc[-1])
                        max_rs_60 = float(rs_ratio.iloc[-60:].max())
                        ma_rs_20 = float(rs_ratio.iloc[-20:].mean())
                        if curr_rs >= max_rs_60 * 0.998:
                            rs_status = "RS領先創高"
                        elif curr_rs > ma_rs_20:
                            rs_status = "RS強勢領先"
                        else:
                            rs_status = "RS走弱"

                # 觸發突破條件：當日收盤站上 50 日線且當日上升（剛上穿 50D 或創 20 日收盤新高）
                high_20_prev = float(close.iloc[-21:-1].max())
                crossed_50 = (prev_close <= prev_sma50) and (curr_close > sma50)
                breakout_20d = (curr_close > sma50) and (curr_close >= high_20_prev) and (pct_chg > 0)
                is_breakout_trigger = crossed_50 or breakout_20d
                is_uptrend_hold = (curr_close > sma50) and (sma50 > sma150)

                nb_val = nb_flows.get(tk, None)
                stage, advice = classify_stage_and_advice(
                    is_breakout_trigger=is_breakout_trigger,
                    is_uptrend_hold=is_uptrend_hold,
                    bias_50=bias_50,
                    bias_200=bias_200,
                    slope_200=slope_200,
                    vol_ratio=vol_ratio,
                    net_northbound=nb_val,
                    rs_status=rs_status,
                )

                # 量比標籤
                if vol_ratio >= DISCIPLINE_CONFIG["vol_blowoff_min"]:
                    vol_tag = "天量脈衝"
                elif DISCIPLINE_CONFIG["vol_ideal_min"] <= vol_ratio <= DISCIPLINE_CONFIG["vol_ideal_max"]:
                    vol_tag = "健康放量"
                elif vol_ratio < DISCIPLINE_CONFIG["vol_weak_max"]:
                    vol_tag = "量能偏弱"
                else:
                    vol_tag = "放量活躍"

                # 動能標籤
                if nb_val is not None and nb_val > 0 and "領先" in rs_status:
                    momentum_tag = "資金共振"
                elif slope_200 < 0 and curr_close > sma50:
                    momentum_tag = "早期反轉"
                elif bias_200 <= 0:
                    momentum_tag = "平穩築底"
                else:
                    momentum_tag = "趨勢跟進"

                gap_str = detect_unfilled_gap(df, lookback=10)

                results.append({
                    "ticker": tk,
                    "name": name_map.get(tk, tk),
                    "nb_val": nb_val,
                    "close": round(curr_close, 2),
                    "pct_chg": round(pct_chg, 2),
                    "stage": stage,
                    "momentum_tag": momentum_tag,
                    "slope_200": round(slope_200, 1),
                    "rs_status": rs_status,
                    "bias_50": round(bias_50, 2),
                    "bias_200": round(bias_200, 2),
                    "vol_ratio": round(vol_ratio, 2),
                    "vol_tag": vol_tag,
                    "gap": gap_str,
                    "advice": advice,
                })
            except Exception:
                continue

        time.sleep(1.0)

    stage_priority = {
        "Stage 2A 突破": 1,
        "Stage 2A 突破(年線走平)": 2,
        "Stage 1B 築底試探": 3,
        "Stage 2B 趨勢延續": 4,
        "Stage 3 頂部震盪": 5,
        "Stage 4 弱勢整理": 6,
    }
    results.sort(key=lambda x: (stage_priority.get(x["stage"], 9), -x["vol_ratio"]))
    print(f"[INFO] 掃描完成，有效標的共 {len(results)} 隻")
    return results


# ==============================================================================
# 5. 生成靜態互動儀表板 HTML (index.html)
# ==============================================================================
def build_html_dashboard(records: List[Dict[str, Any]], output_path: str = "index.html") -> None:
    hkt = timezone(timedelta(hours=8))
    now_str = datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT")
    data_json = json.dumps(records, ensure_ascii=False)

    stage_2a_count = sum(1 for r in records if r["stage"].startswith("Stage 2A"))
    stage_1b_count = sum(1 for r in records if r["stage"].startswith("Stage 1B"))
    stage_2b_count = sum(1 for r in records if r["stage"].startswith("Stage 2B"))

    html_content = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>港股通 Stan Weinstein 四階段量化監察儀表板</title>
  <script src="https://cdn.sheetjs.com/xlsx-0.20.2/package/dist/xlsx.full.min.js"></script>
  <style>
    :root {{
      --bg-main: #0b1120;
      --bg-card: #111827;
      --bg-row-hover: #1e293b;
      --border: #1f2937;
      --text-main: #f1f5f9;
      --text-sub: #94a3b8;
      --up-green: #10b981;
      --down-red: #ef4444;
      --accent-blue: #3b82f6;
      --accent-amber: #f59e0b;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang HK", "Microsoft JhengHei", sans-serif;
      background: var(--bg-main);
      color: var(--text-main);
      padding: 18px;
      line-height: 1.5;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
      padding: 16px 20px;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
    }}
    .title-area h1 {{
      font-size: 1.25rem;
      font-weight: 700;
      color: #f8fafc;
    }}
    .title-area .meta {{
      font-size: 0.82rem;
      color: var(--text-sub);
      margin-top: 4px;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }}
    .search-box {{
      background: #0f172a;
      border: 1px solid #334155;
      color: #f8fafc;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 0.88rem;
      width: 240px;
    }}
    .search-box:focus {{ outline: none; border-color: var(--accent-blue); }}
    .btn {{
      border: none;
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 0.85rem;
      font-weight: 600;
      cursor: pointer;
      color: #fff;
      transition: opacity 0.15s;
    }}
    .btn:hover {{ opacity: 0.88; }}
    .btn-green {{ background: #059669; }}
    .btn-blue {{ background: #2563eb; }}
    .filter-tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }}
    .tab {{
      background: var(--bg-card);
      border: 1px solid #334155;
      color: var(--text-sub);
      padding: 6px 14px;
      border-radius: 20px;
      font-size: 0.84rem;
      cursor: pointer;
    }}
    .tab.active {{
      background: #1d4ed8;
      border-color: #3b82f6;
      color: #fff;
      font-weight: 600;
    }}
    .table-wrap {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow-x: auto;
      margin-bottom: 20px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 1180px;
      font-size: 0.86rem;
    }}
    th {{
      background: #0f172a;
      color: #94a3b8;
      font-weight: 600;
      text-align: left;
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    td {{
      padding: 12px 14px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }}
    tr:hover {{ background: var(--bg-row-hover); }}
    .tk-code {{ font-weight: 700; font-size: 0.95rem; color: #f8fafc; }}
    .tk-name {{ font-size: 0.76rem; color: var(--text-sub); max-width: 210px; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 600;
      white-space: nowrap;
    }}
    .b-ggt {{ background: rgba(59, 130, 246, 0.16); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.35); }}
    .b-nb-in {{ background: rgba(16, 185, 129, 0.18); color: #34d399; margin-top: 4px; }}
    .b-nb-out {{ background: rgba(239, 68, 68, 0.18); color: #f87171; margin-top: 4px; }}
    .b-nb-flat {{ background: rgba(148, 163, 184, 0.15); color: #94a3b8; margin-top: 4px; }}
    .b-stage-2a {{ background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }}
    .b-stage-1b {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }}
    .b-stage-2b {{ background: rgba(59, 130, 246, 0.2); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.4); }}
    .b-stage-other {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; }}
    .b-mom {{ background: rgba(16, 185, 129, 0.16); color: #34d399; margin-bottom: 3px; }}
    .b-vol-ok {{ background: rgba(16, 185, 129, 0.18); color: #34d399; margin-top: 3px; }}
    .b-vol-warn {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; margin-top: 3px; }}
    .b-vol-weak {{ background: rgba(148, 163, 184, 0.18); color: #94a3b8; margin-top: 3px; }}
    .up {{ color: var(--up-green); font-weight: 700; }}
    .down {{ color: var(--down-red); font-weight: 700; }}
    .neutral {{ color: var(--text-sub); }}
    .advice-cell {{ max-width: 310px; font-size: 0.82rem; color: #e2e8f0; line-height: 1.45; }}

    .checklist-panel {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
    }}
    .checklist-title {{
      font-size: 1rem;
      font-weight: 700;
      margin-bottom: 12px;
      color: #f8fafc;
    }}
    .checklist-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 12px;
    }}
    .check-card {{
      background: #0f172a;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 12px 15px;
      font-size: 0.84rem;
      color: #cbd5e1;
    }}
    .check-card strong {{ color: #60a5fa; }}
  </style>
</head>
<body>

  <div class="header">
    <div class="title-area">
      <h1>📊 港股通四階段量化監察儀表板（Weinstein 現代版）</h1>
      <div class="meta">最後更新：{now_str} ｜ 有效掃描：{len(records)} 隻 ｜ Stage 2A 突破：{stage_2a_count} 隻 ｜ Stage 1B 試探：{stage_1b_count} 隻 ｜ 綠升紅跌</div>
    </div>
    <div class="controls">
      <input type="text" id="searchInput" class="search-box" placeholder="搜尋代號 (如 9660、1816) 或名稱..." oninput="renderTable()" />
      <button class="btn btn-green" onclick="exportExcel(true)">📥 匯出篩選 Excel</button>
      <button class="btn btn-blue" onclick="exportExcel(false)">📦 匯出全部 Excel</button>
    </div>
  </div>

  <div class="filter-tabs" id="filterTabs">
    <button class="tab active" data-filter="ALL" onclick="setFilter('ALL', this)">全部 ({len(records)})</button>
    <button class="tab" data-filter="Stage 2A" onclick="setFilter('Stage 2A', this)">🚀 Stage 2A 突破 ({stage_2a_count})</button>
    <button class="tab" data-filter="Stage 1B" onclick="setFilter('Stage 1B', this)">🔍 Stage 1B 築底試探 ({stage_1b_count})</button>
    <button class="tab" data-filter="Stage 2B" onclick="setFilter('Stage 2B', this)">📈 Stage 2B 趨勢延續 ({stage_2b_count})</button>
  </div>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>代號 / 名稱</th>
          <th>資格與北水動向</th>
          <th>收盤價 (HK$)</th>
          <th>四階段判定</th>
          <th>200D斜率 &amp; RS 強度</th>
          <th>50日線乖離</th>
          <th>200日線乖離</th>
          <th>量比 (20D)</th>
          <th>未補缺口</th>
          <th>買賣條件與風控建議</th>
        </tr>
      </thead>
      <tbody id="tableBody"></tbody>
    </table>
  </div>

  <div class="checklist-panel">
    <div class="checklist-title">📋 港股通盤前與持倉紀律清單（量化核對）</div>
    <div class="checklist-grid">
      <div class="check-card">
        <strong>1. 兄先弟後：</strong>必須站穩 200 日線上方（200D乖離 &gt; 0%）且年線斜率 ≥ -1.0% 才列為 Stage 2A；未過 200D 線一律歸入 Stage 1B 觀察，不作主升突破追買。
      </div>
      <div class="check-card">
        <strong>2. 追漲及格比：</strong>新開倉 Stage 2A 標的之 50 日線乖離率須介乎 <strong>+2% 至 +8%</strong> 黃金起漲區，嚴禁追買乖離率逾 <strong>+12%</strong> 之標的。
      </div>
      <div class="check-card">
        <strong>3. 量能真偽驗證：</strong>突破日成交量須達 20 日均量 <strong>1.5x 至 3.5x</strong> 健康放量，排除低於 <strong>1.2x</strong> 無量虛破與高於 <strong>5.0x</strong> 衝高派發。
      </div>
    </div>
  </div>

  <script>
    const RAW_DATA = {data_json};
    let currentFilter = 'Stage 2A';

    if (RAW_DATA.filter(r => r.stage.startsWith('Stage 2A')).length === 0) {{
      currentFilter = 'ALL';
    }}

    function syncActiveTab() {{
      document.querySelectorAll('.tab').forEach(btn => {{
        btn.classList.toggle('active', btn.dataset.filter === currentFilter);
      }});
    }}

    function setFilter(filterVal, btn) {{
      currentFilter = filterVal;
      syncActiveTab();
      renderTable();
    }}

    function getFilteredData() {{
      const kw = document.getElementById('searchInput').value.trim().toLowerCase();
      return RAW_DATA.filter(row => {{
        const matchStage = currentFilter === 'ALL' || row.stage.startsWith(currentFilter);
        const matchKw = !kw || row.ticker.toLowerCase().includes(kw) || row.name.toLowerCase().includes(kw);
        return matchStage && matchKw;
      }});
    }}

    function formatPct(val) {{
      if (val > 0) return `<span class="up">+${{val.toFixed(2)}}%</span>`;
      if (val < 0) return `<span class="down">${{val.toFixed(2)}}%</span>`;
      return `<span class="neutral">0.00%</span>`;
    }}

    function renderTable() {{
      const rows = getFilteredData();
      const tbody = document.getElementById('tableBody');
      if (rows.length === 0) {{
        tbody.innerHTML = `<tr><td colspan="10" style="text-align:center; padding:28px; color:#94a3b8;">目前篩選條件下暫無符合標的</td></tr>`;
        return;
      }}

      tbody.innerHTML = rows.map(r => {{
        let nbHtml = `<span class="badge b-nb-flat">北水持平/待更新</span>`;
        if (r.nb_val !== null && r.nb_val !== undefined) {{
          if (r.nb_val > 0) nbHtml = `<span class="badge b-nb-in">北水淨買 +${{r.nb_val.toFixed(1)}}M</span>`;
          else if (r.nb_val < 0) nbHtml = `<span class="badge b-nb-out">北水淨賣 ${{r.nb_val.toFixed(1)}}M</span>`;
        }}

        let stageBadge = `<span class="badge b-stage-other">${{r.stage}}</span>`;
        if (r.stage.startsWith('Stage 2A')) stageBadge = `<span class="badge b-stage-2a">🚀 ${{r.stage}}</span>`;
        else if (r.stage.startsWith('Stage 1B')) stageBadge = `<span class="badge b-stage-1b">🔍 ${{r.stage}}</span>`;
        else if (r.stage.startsWith('Stage 2B')) stageBadge = `<span class="badge b-stage-2b">📈 ${{r.stage}}</span>`;

        let volBadgeClass = 'b-vol-weak';
        if (r.vol_tag === '健康放量') volBadgeClass = 'b-vol-ok';
        else if (r.vol_tag === '天量脈衝' || r.vol_tag === '放量活躍') volBadgeClass = 'b-vol-warn';

        const chgClass = r.pct_chg > 0 ? 'up' : (r.pct_chg < 0 ? 'down' : 'neutral');
        const chgSign = r.pct_chg > 0 ? '+' : '';
        const slopeSign = r.slope_200 > 0 ? '+' : '';

        return `
          <tr>
            <td>
              <div class="tk-code">${{r.ticker}}</div>
              <div class="tk-name">${{r.name}}</div>
            </td>
            <td>
              <div><span class="badge b-ggt">港股通標的</span></div>
              <div>${{nbHtml}}</div>
            </td>
            <td>
              <div style="font-weight:700; font-size:0.95rem;">${{r.close.toFixed(2)}}</div>
              <div class="${{chgClass}}" style="font-size:0.8rem;">${{chgSign}}${{r.pct_chg.toFixed(2)}}%</div>
            </td>
            <td>${{stageBadge}}</td>
            <td>
              <div><span class="badge b-mom">${{r.momentum_tag}}</span></div>
              <div style="font-size:0.8rem; color:#cbd5e1;">200D(${{slopeSign}}${{r.slope_200.toFixed(1)}}%) · ${{r.rs_status}}</div>
            </td>
            <td>${{formatPct(r.bias_50)}}</td>
            <td>${{formatPct(r.bias_200)}}</td>
            <td>
              <div style="font-weight:700;">${{r.vol_ratio.toFixed(2)}}x</div>
              <div><span class="badge ${{volBadgeClass}}">${{r.vol_tag}}</span></div>
            </td>
            <td style="color:#94a3b8; font-size:0.82rem;">${{r.gap}}</td>
            <td class="advice-cell">${{r.advice}}</td>
          </tr>
        `;
      }}).join('');
    }}

    function exportExcel(filteredOnly) {{
      const target = filteredOnly ? getFilteredData() : RAW_DATA;
      const formatted = target.map(r => ({{
        "代號": r.ticker,
        "名稱": r.name,
        "北水淨買賣(M)": r.nb_val !== null ? r.nb_val : "持平",
        "收盤價(HK$)": r.close,
        "漲跌幅(%)": r.pct_chg,
        "四階段判定": r.stage,
        "200D斜率(%)": r.slope_200,
        "RS強度": r.rs_status,
        "50日線乖離(%)": r.bias_50,
        "200日線乖離(%)": r.bias_200,
        "量比(20D)": r.vol_ratio,
        "量能狀態": r.vol_tag,
        "未補缺口": r.gap,
        "買賣條件與風控建議": r.advice
      }}));

      if (typeof XLSX !== 'undefined') {{
        const ws = XLSX.utils.json_to_sheet(formatted);
        const wb = XLSX.utils.book_new();
        XLSX.utils.book_append_sheet(wb, ws, "港股通四階段掃描");
        const suffix = filteredOnly ? "篩選" : "全部";
        XLSX.writeFile(wb, `港股通四階段監察_${{suffix}}_${{new Date().toISOString().slice(0, 10)}}.xlsx`);
      }} else {{
        alert("Excel 匯出元件載入中，請稍後再試。");
      }}
    }}

    syncActiveTab();
    renderTable();
  </script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[INFO] 儀表板已成功輸出至 {output_path}")


if __name__ == "__main__":
    scan_records = run_market_scan()
    build_html_dashboard(scan_records, output_path="index.html")
