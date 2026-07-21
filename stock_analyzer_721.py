#!/usr/bin/env python3
"""
股票超买/超卖评估脚本(百分制)

基于 7 个技术维度加权综合研判:
  RSI(25%) / KDJ(15%) / 布林带(15%) / Williams %R(10%)
  / MACD 背离(15%) / 成交量(10%) / 乖离率 BIAS(10%)

每个维度输出 0-100 的"超买倾向分"(0=极度超卖, 50=中性, 100=极度超买),
按权重加权汇总为最终总分。

用法:
    python stock_analyzer.py AAPL
    python stock_analyzer.py 600519.SS --period 1y --interval 1d

依赖:
    pip install yfinance pandas numpy

免责声明:本分析仅供技术研究参考,不构成投资建议。
"""

import argparse
import sys
from typing import List

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# 维度权重(总和 = 1.0)
# --------------------------------------------------------------------------- #
WEIGHTS = {
    "RSI": 0.25,
    "KDJ": 0.15,
    "BOLL": 0.15,
    "WR": 0.10,
    "MACD": 0.15,
    "VOLUME": 0.10,
    "BIAS": 0.10,
}


class DimResult:
    """单个维度的评估结果。"""

    def __init__(self, name, raw, score, note):
        self.name = name      # 维度名
        self.raw = raw        # 原始指标值(展示用)
        self.score = score    # 0-100 超买倾向分
        self.note = note      # 判断说明


# --------------------------------------------------------------------------- #
# 指标计算
# --------------------------------------------------------------------------- #
def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder 平滑
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100 - (100 / (1 + rs))
    # 只有在"数据充足但 avg_loss=0"(满仓上涨)时才视为极度强势填 100;
    # 平滑期不足导致的 NaN(avg_gain 也为 NaN)保持 NaN,避免污染早期样本。
    saturated = out.isna() & avg_gain.notna()
    out = out.where(~saturated, 100.0)
    return out


def kdj(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 9):
    low_n = low.rolling(n).min()
    high_n = high.rolling(n).max()
    rsv = (close - low_n) / (high_n - low_n).replace(0.0, np.nan) * 100
    rsv = rsv.fillna(50.0)
    k = rsv.ewm(com=2, adjust=False).mean()      # 平滑因子 1/3
    d = k.ewm(com=2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def bollinger(close: pd.Series, period: int = 20, num_std: float = 2.0):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    pct_b = (close - lower) / (upper - lower).replace(0.0, np.nan)
    return upper, mid, lower, pct_b


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14):
    high_n = high.rolling(period).max()
    low_n = low.rolling(period).min()
    wr = (high_n - close) / (high_n - low_n).replace(0.0, np.nan) * -100
    return wr


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow          # 快线
    dea = dif.ewm(span=signal, adjust=False).mean()  # 慢线/信号线
    hist = (dif - dea) * 2             # 柱状体(MACD 柱)
    return dif, dea, hist


def bias(close: pd.Series, period: int = 20) -> pd.Series:
    ma = close.rolling(period).mean()
    return (close - ma) / ma * 100


# --------------------------------------------------------------------------- #
# 各维度 0-100 打分(50 = 中性, 越高越超买)
# --------------------------------------------------------------------------- #
def _lin(value: float, lo: float, hi: float) -> float:
    """把 value 从 [lo, hi] 线性映射到 [0, 100],并裁剪到边界。"""
    if hi == lo:
        return 50.0
    pct = (value - lo) / (hi - lo) * 100
    return float(max(0.0, min(100.0, pct)))


def _find_local_extrema(series: pd.Series, mode: str):
    """返回 series 中的局部极值点索引列表(简单三点比较法)。

    mode="max" 找波峰, mode="min" 找波谷。端点不计。
    """
    idxs = []
    vals = series.values
    for i in range(1, len(vals) - 1):
        if mode == "max" and vals[i] >= vals[i - 1] and vals[i] > vals[i + 1]:
            idxs.append(i)
        elif mode == "min" and vals[i] <= vals[i - 1] and vals[i] < vals[i + 1]:
            idxs.append(i)
    return idxs


def score_rsi(v: float) -> DimResult:
    # RSI 本身就是 0-100,直接作为超买倾向分
    s = float(max(0.0, min(100.0, v)))
    if v >= 80:
        note = "极度超买"
    elif v >= 70:
        note = "超买"
    elif v <= 20:
        note = "极度超卖"
    elif v <= 30:
        note = "超卖"
    else:
        note = "中性"
    return DimResult("RSI(14)", f"{v:.1f}", s, note)


def score_kdj(k: float, d: float, j: float) -> DimResult:
    # 用 K、D 均值映射;>80 超买, <20 超卖
    kd = (k + d) / 2
    s = _lin(kd, 20, 80)
    if kd > 80:
        note = "K/D 超买区"
    elif kd < 20:
        note = "K/D 超卖区"
    else:
        note = "中性"
    return DimResult("KDJ(9)", f"K={k:.1f} D={d:.1f} J={j:.1f}", s, note)


def score_boll(pct_b: float) -> DimResult:
    # %B: 0=下轨, 0.5=中轨, 1=上轨。映射到 0-100
    s = float(max(0.0, min(100.0, pct_b * 100)))
    if pct_b >= 1.0:
        note = "突破上轨,超买倾向"
    elif pct_b <= 0.0:
        note = "跌破下轨,超卖倾向"
    elif pct_b >= 0.8:
        note = "接近上轨"
    elif pct_b <= 0.2:
        note = "接近下轨"
    else:
        note = "带内中性"
    return DimResult("布林带 %B", f"{pct_b:.2f}", s, note)


def score_wr(v: float) -> DimResult:
    # Williams %R 范围 [-100, 0]。-20以上超买, -80以下超卖
    # -100(超卖)->0分, 0(超买)->100分
    s = _lin(v, -100, 0)
    if v >= -20:
        note = "超买区"
    elif v <= -80:
        note = "超卖区"
    else:
        note = "中性"
    return DimResult("Williams %R(14)", f"{v:.1f}", s, note)


def score_macd(dif: pd.Series, dea: pd.Series, hist: pd.Series,
               close: pd.Series) -> DimResult:
    """基于柱状体动能 + 背离检测。"""
    h_now = hist.iloc[-1]
    # 用近 60 日柱状体绝对值做归一化尺度
    scale = hist.iloc[-60:].abs().max()
    scale = scale if scale and not np.isnan(scale) else abs(h_now) or 1.0
    momentum = h_now / scale  # 大致 [-1, 1]
    s = _lin(momentum, -1, 1)

    # 背离检测:比较最近两个"独立波峰/波谷",而非"最后一点 vs 其余最大值"。
    note_extra = ""
    window = close.iloc[-30:]
    dif_w = dif.iloc[-30:]
    if len(window) >= 10:
        # 顶背离:最近波峰价格高于前一波峰,但对应 DIF 反而走低
        peaks = _find_local_extrema(window, "max")
        if len(peaks) >= 2:
            last_p, prev_p = peaks[-1], peaks[-2]
            price_higher = window.iloc[last_p] > window.iloc[prev_p]
            dif_lower = dif_w.iloc[last_p] < dif_w.iloc[prev_p]
            if price_higher and dif_lower:
                note_extra = " | 顶背离警告"
                s = min(100.0, s + 15)

        # 底背离:最近波谷价格低于前一波谷,但对应 DIF 反而走高
        troughs = _find_local_extrema(window, "min")
        if not note_extra and len(troughs) >= 2:
            last_t, prev_t = troughs[-1], troughs[-2]
            price_lower = window.iloc[last_t] < window.iloc[prev_t]
            dif_higher = dif_w.iloc[last_t] > dif_w.iloc[prev_t]
            if price_lower and dif_higher:
                note_extra = " | 底背离机会"
                s = max(0.0, s - 15)

    trend = "多头" if dif.iloc[-1] > dea.iloc[-1] else "空头"
    note = f"{trend}, 柱能{'放大' if momentum > 0 else '收缩'}{note_extra}"
    return DimResult("MACD", f"DIF={dif.iloc[-1]:.3f} DEA={dea.iloc[-1]:.3f} HIST={h_now:.3f}",
                     s, note)


def score_volume(volume: pd.Series, close: pd.Series) -> DimResult:
    """量价关系:放量上涨助推超买,放量下跌助推超卖。"""
    vol_ma = volume.rolling(20).mean().iloc[-1]
    vol_now = volume.iloc[-1]
    vol_ratio = vol_now / vol_ma if vol_ma else 1.0
    ret = (close.iloc[-1] / close.iloc[-2] - 1) if len(close) >= 2 else 0.0

    # 中性 50,再按量能 * 价格方向偏移。
    # 只有"放量"(vol_ratio>1)才推动偏移;缩量不产生反向偏移,
    # 故 offset 同时截上下界到 [0, 30]。
    offset = min(30.0, max(0.0, (vol_ratio - 1) * 30))
    s = 50 + offset * np.sign(ret)
    s = float(max(0.0, min(100.0, s)))

    direction = "涨" if ret > 0 else "跌" if ret < 0 else "平"
    note = f"量比{vol_ratio:.2f}, 当日{direction}"
    return DimResult("成交量", f"量比 {vol_ratio:.2f}", s, note)


def score_bias(v: float) -> DimResult:
    # 乖离率:±8% 视为较极端(不同标的可调)
    s = _lin(v, -8, 8)
    if v >= 8:
        note = "正乖离过大,超买"
    elif v <= -8:
        note = "负乖离过大,超卖"
    else:
        note = "偏离温和"
    return DimResult("BIAS(20)", f"{v:.2f}%", s, note)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def analyze(symbol: str, period: str, interval: str) -> None:
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("缺少依赖,请先运行: pip install yfinance")
    df = yf.download(symbol, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        sys.exit(f"未能获取 {symbol} 的行情数据,请检查代码或网络。")

    # 处理 yfinance 可能返回的多层列索引
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if len(df) < 30:
        print(f"警告:仅获取到 {len(df)} 条数据,少于 30 条,结论置信度低。\n")

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    # 计算指标
    rsi_s = rsi(close)
    k, d, j = kdj(high, low, close)
    _, _, _, pct_b = bollinger(close)
    wr = williams_r(high, low, close)
    dif, dea, hist = macd(close)
    bias_s = bias(close)

    # 各维度打分
    results: List[DimResult] = [
        score_rsi(float(rsi_s.iloc[-1])),
        score_kdj(float(k.iloc[-1]), float(d.iloc[-1]), float(j.iloc[-1])),
        score_boll(float(pct_b.iloc[-1])),
        score_wr(float(wr.iloc[-1])),
        score_macd(dif, dea, hist, close),
        score_volume(volume, close),
        score_bias(float(bias_s.iloc[-1])),
    ]

    keys = ["RSI", "KDJ", "BOLL", "WR", "MACD", "VOLUME", "BIAS"]
    total = sum(r.score * WEIGHTS[k_] for r, k_ in zip(results, keys))

    _report(symbol, close, df, results, keys, total)


def _status(score: float) -> str:
    if score >= 80:
        return "严重超买(回调风险高)"
    if score >= 65:
        return "超买"
    if score >= 55:
        return "偏强(中性偏买)"
    if score >= 45:
        return "中性"
    if score >= 36:
        return "偏弱(中性偏卖)"
    if score >= 21:
        return "超卖"
    return "严重超卖(反弹机会大)"


def _confidence(results: List[DimResult], keys: List[str], n_rows: int) -> str:
    # 用"加权标准差"衡量信号分歧:高权重维度的偏离比低权重维度更重要,
    # 避免 10% 权重维度的极端值把整体判成"低置信度"。
    scores = np.array([r.score for r in results], dtype=float)
    weights = np.array([WEIGHTS[k_] for k_ in keys], dtype=float)
    w_mean = np.average(scores, weights=weights)
    w_std = float(np.sqrt(np.average((scores - w_mean) ** 2, weights=weights)))
    if n_rows < 30:
        return "低(数据不足)"
    if w_std <= 12:
        return "高(各指标一致)"
    if w_std <= 22:
        return "中(部分指标分歧)"
    return "低(指标严重分歧)"


def _report(symbol, close, df, results, keys, total) -> None:
    price = float(close.iloc[-1])
    date = df.index[-1].strftime("%Y-%m-%d")

    print("=" * 60)
    print(f"  股票超买/超卖评估报告 —— {symbol}")
    print("=" * 60)
    print(f"  数据截止: {date}   最新收盘: {price:.2f}   样本: {len(df)} 条\n")

    print(f"{'维度':<16}{'指标值':<26}{'得分':>6}   说明")
    print("-" * 60)
    for r, k_ in zip(results, keys):
        print(f"{r.name:<16}{r.raw:<26}{r.score:>6.1f}   {r.note}"
              f"  (权重{int(WEIGHTS[k_]*100)}%)")
    print("-" * 60)

    print(f"\n  >>> 综合得分: {total:.1f} / 100")
    print(f"  >>> 状态判定: {_status(total)}")
    print(f"  >>> 置信度  : {_confidence(results, keys, len(df))}")

    # 关键信号提取
    signals = [r.note for r in results if ("背离" in r.note or "突破" in r.note
                                           or "极度" in r.note or "跌破" in r.note)]
    if signals:
        print("\n  ⚠ 关键信号:")
        for s in signals:
            print(f"     - {s}")

    # 操作倾向
    if total >= 65:
        tip = "警惕回调,谨慎追高"
    elif total <= 35:
        tip = "关注反弹机会,可留意企稳信号"
    else:
        tip = "多空均衡,观望为主"
    print(f"\n  操作倾向: {tip}")
    print("\n  免责声明:本分析仅供技术研究参考,不构成投资建议。")
    print("=" * 60)


def main() -> None:
    p = argparse.ArgumentParser(description="股票超买/超卖百分制评估")
    p.add_argument("symbol", help="股票代码,如 AAPL / 600519.SS / 0700.HK")
    p.add_argument("--period", default="6mo",
                   help="数据周期: 1mo/3mo/6mo/1y/2y(默认 6mo)")
    p.add_argument("--interval", default="1d",
                   help="K线周期: 1d/1wk(默认 1d)")
    args = p.parse_args()
    analyze(args.symbol.strip(), args.period, args.interval)


if __name__ == "__main__":
    main()