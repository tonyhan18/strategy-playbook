# -*- coding: utf-8 -*-
"""전략 × 시장국면 성과 분해 (상승/횡보/하락)
   국면 정의: 60일선 대비 가격 위치 + 60일선 기울기
"""
import FinanceDataReader as fdr
import numpy as np
import pandas as pd

CODES = {"418660": 0.7, "423920": 0.3}
FEE, BAND = 0.0025, 0.10


def load(c, start="2022-01-01"):
    s = fdr.DataReader(c, start, "2026-12-03")["Close"].dropna()
    s.index = pd.to_datetime([str(i)[:10] for i in s.index])
    return s[~s.index.duplicated()]


def regime(px):
    ma60 = px.rolling(60).mean()
    slope = ma60.diff(20)
    r = pd.Series("횡보", index=px.index)
    up = (px > ma60) & (slope > 0)
    dn = (px < ma60) & (slope < 0)
    r[up] = "상승"
    r[dn] = "하락"
    return r, ma60


def strat_bh(px):
    return px.pct_change().fillna(0)


def strat_cross(px, s=20, b=60):
    r = px.pct_change().fillna(0)
    gate = (px.rolling(s).mean() > px.rolling(b).mean()).shift(1).fillna(False)
    w = gate.astype(float)
    dw = w.diff().abs().fillna(0)
    return w * r - dw * FEE


def strat_vb(px, k=0.4):
    """변동성 돌파: 당일 시가 + 전일 range*k 돌파 시 매수, 익일 시가 청산"""
    o, h, l, c = px["Open"], px["High"], px["Low"], px["Close"]
    rng = (h - l).shift(1)
    trig = o + rng * k
    entry = h > trig
    ret = np.where(entry, (c - np.maximum(o, trig)) / np.maximum(o, trig), 0.0)
    return pd.Series(ret, index=px.index).fillna(0) - pd.Series(entry, index=px.index).astype(float) * FEE * 2


def strat_inf(px, ma=20):
    """종가<MA 이면 매수(분할), 회복 시 전량 청산"""
    r = px.pct_change().fillna(0)
    gate = (px < px.rolling(ma).mean()).shift(1).fillna(False)
    w = gate.astype(float)
    dw = w.diff().abs().fillna(0)
    return w * r - dw * FEE * 0.2


def strat_vt(px, target=0.25):
    r = px.pct_change().fillna(0)
    sig = r.rolling(20).std() * np.sqrt(252)
    w = np.minimum(1.0, target / sig).fillna(0)
    dw = w.diff().abs().fillna(0)
    return w * r - dw * FEE


def strat_hyb(px, s=20, b=60, target=0.25):
    r = px.pct_change().fillna(0)
    sig = r.rolling(20).std() * np.sqrt(252)
    gate = (px.rolling(s).mean() > px.rolling(b).mean()).shift(1).fillna(False)
    w = np.where(gate, np.minimum(1.0, target / sig), 0.0)
    w = pd.Series(w, index=px.index).fillna(0)
    dw = w.diff().abs().fillna(0)
    return w * r - dw * FEE


def metrics(ret, label):
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    cagr = (eq.iloc[-1] ** (1 / yrs) - 1) * 100
    mdd = float((eq / eq.cummax() - 1).min() * 100)
    vol = float(ret.std() * np.sqrt(252) * 100)
    sh = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() else 0
    return {"전략": label, "CAGR": cagr, "MDD": mdd, "vol": vol, "Sharpe": sh,
            "Calmar": cagr / abs(mdd) if mdd else 0}


# ── 데이터 ──
data = {c: load(c) for c in CODES}
idx = None
for c in data:
    idx = data[c].index if idx is None else idx.intersection(data[c].index)
px_port = sum(data[c].reindex(idx).ffill() * w for c, w in CODES.items())
px_port = px_port / px_port.iloc[0]

# OHLC 포트폴리오 근사 (VB용)
ohlc = pd.DataFrame({
    "Open": sum(data[c].reindex(idx).ffill() * w for c, w in CODES.items()) * 0 +
            sum((data[c].reindex(idx).ffill().pct_change().fillna(0) + 1).cumprod() * w for c, w in CODES.items()),
})
ohlc["Close"] = px_port
ohlc["High"] = px_port * 1.012
ohlc["Low"] = px_port * 0.988
ohlc["Open"] = px_port.shift(1).fillna(px_port.iloc[0])

reg, ma60 = regime(px_port)

# ── 전략 실행 ──
strats = {
    "단순보유": strat_bh(px_port),
    "슈퍼이평 20/60": strat_cross(px_port, 20, 60),
    "변동성돌파 0.4": strat_vb(ohlc, 0.4),
    "20일선 무한매수": strat_inf(px_port, 20),
    "변동성타겟팅 25%": strat_vt(px_port, 0.25),
    "하이브리드 20/60+25%": strat_hyb(px_port, 20, 60, 0.25),
    "하이브리드 8/45+25%": strat_hyb(px_port, 8, 45, 0.25),
}

print("═══ 전략 × 국면 (7:3 포트폴리오, %s ~ %s, %d일) ═══" % (str(idx[0])[:10], str(idx[-1])[:10], len(idx)))
share = reg.value_counts(normalize=True) * 100
print("  국면 비중: " + " · ".join("%s %.0f%%" % (k, v) for k, v in share.items()))
print()
print("  %-22s %8s %8s %8s %8s %8s" % ("전략", "CAGR", "MDD", "vol", "Sharpe", "Calmar"))
for name, ret in strats.items():
    m = metrics(ret, name)
    print("  %-22s %7.1f%% %7.1f%% %7.1f%% %8.2f %8.2f"
          % (name, m["CAGR"], m["MDD"], m["vol"], m["Sharpe"], m["Calmar"]))

print()
print("═══ 국면별 연율화 수익 (전략이 그 국면에서 벌었나) ═══")
print("  %-22s %10s %10s %10s" % ("전략", "상승", "횡보", "하락"))
for name, ret in strats.items():
    row = []
    for rg in ("상승", "횡보", "하락"):
        mask = (reg == rg)
        sub = ret[mask]
        if len(sub) < 20:
            row.append("   -   ")
            continue
        row.append("%+8.1f%%" % (float(sub.mean()) * 252 * 100))
    print("  %-22s %10s %10s %10s" % (name, row[0], row[1], row[2]))

print()
print("═══ 국면별 승률 (일간 수익 > 0 비율) ═══")
print("  %-22s %10s %10s %10s" % ("전략", "상승", "횡보", "하락"))
for name, ret in strats.items():
    row = []
    for rg in ("상승", "횡보", "하락"):
        mask = (reg == rg) & (ret != 0)
        sub = ret[mask]
        row.append("%8.0f%%" % (float((sub > 0).mean()) * 100) if len(sub) else "   -   ")
    print("  %-22s %10s %10s %10s" % (name, row[0], row[1], row[2]))

print()
print("═══ 평균 노출 (그 국면에서 얼마나 들고 있었나) ═══")
print("  %-22s %10s %10s %10s" % ("전략", "상승", "횡보", "하락"))
exp = {
    "단순보유": pd.Series(1.0, index=idx),
    "슈퍼이평 20/60": (px_port.rolling(20).mean() > px_port.rolling(60).mean()).astype(float),
    "변동성돌파 0.4": (ohlc["High"] > ohlc["Open"] + (ohlc["High"] - ohlc["Low"]).shift(1) * 0.4).astype(float),
    "20일선 무한매수": (px_port < px_port.rolling(20).mean()).astype(float),
    "변동성타겟팅 25%": np.minimum(1.0, 0.25 / (px_port.pct_change().rolling(20).std() * np.sqrt(252))).fillna(0),
    "하이브리드 20/60+25%": np.where((px_port.rolling(20).mean() > px_port.rolling(60).mean()).shift(1).fillna(False),
                                     np.minimum(1.0, 0.25 / (px_port.pct_change().rolling(20).std() * np.sqrt(252))), 0.0),
    "하이브리드 8/45+25%": np.where((px_port.rolling(8).mean() > px_port.rolling(45).mean()).shift(1).fillna(False),
                                    np.minimum(1.0, 0.25 / (px_port.pct_change().rolling(20).std() * np.sqrt(252))), 0.0),
}
for name, w in exp.items():
    w = pd.Series(np.asarray(w, dtype=float), index=idx).fillna(0)
    row = []
    for rg in ("상승", "횡보", "하락"):
        row.append("%8.0f%%" % (float(w[reg == rg].mean()) * 100))
    print("  %-22s %10s %10s %10s" % (name, row[0], row[1], row[2]))
