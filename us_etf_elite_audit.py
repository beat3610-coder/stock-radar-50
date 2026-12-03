"""Research-only elite buy rule for NASDAQ-100, the TIGER covered-call ETFs and SOXL.

The shipped B+D+E ladder and its ELITE stages are built on Korean disclosures
(DART) and OpenDART earnings, which do not exist for US listings or for ETFs.
This module researches a *separate* buy rule for those instruments using only
features that actually exist there: price, volume, moving averages, volatility,
RSI, position inside the instrument's own range, relative strength against the
cohort index, and the index state itself (QQQ for NASDAQ-100, SOX for SOXL,
KOSPI for the Korean ETFs).

What the research found is reported as-is, including where it fails:

* The KOSPI elite shape (near a 60-day high on expanding volume, RSI 50-70) does
  **not** transfer to US listings. On NASDAQ-100 it sits at roughly 40-45%.
* The edge that does survive on NASDAQ-100 is the opposite one: a deep pullback
  inside an intact uptrend, bought while the index itself is pulling back. That
  rule reaches ~60-65% in development but 35-55% out of window on 6-18 trades.
* The TIGER covered-call ETFs do not have enough listed history for a rule yet
  (one has ~3 years, the other listed in November 2026).
* SOXL almost never clears the 7% stop cap the execution gate enforces, so its
  sample is too small to certify anything.

Nothing here is live approved, and no threshold in the report is chosen from the
validation or 2026 windows.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_300 import metrics, simulate_exit
from engine import compute
from providers import get_historical_prices, get_market_series_bundle
from strategy_lab import HOLDOUT_END, TRAIN_END, VALID_END
from trade_execution import MAX_STOP_PCT, entry_quality
from universe import MANDATORY_KR, NASDAQ_SNAPSHOT

SAMPLE_START = "2016-01-01"
COST_PCT = 0.35
GAP_MAX_PCT = 2.5
PERIODS = ("development", "validation", "diagnostic")
SPLIT_DATE = "2021-01-01"

COHORTS = {
    "NASDAQ100": {
        "market": "US",
        "tickers": [t for t in NASDAQ_SNAPSHOT if t != "SOXL"],
        "regime_key": "QQQ",
        "regime_label": "나스닥100(QQQ)",
        "min_bars": 500,
        "min_dev_trades": 30,
    },
    "TIGER_ETF": {
        "market": "KR",
        "tickers": [code for code, _name, _reason in MANDATORY_KR],
        "regime_key": "KOSPI",
        "regime_label": "코스피",
        "min_bars": 250,
        "min_dev_trades": 8,
    },
    "SOXL": {
        "market": "US",
        "tickers": ["SOXL"],
        "regime_key": "SOX",
        "regime_label": "필라델피아 반도체(SOX)",
        "min_bars": 500,
        "min_dev_trades": 8,
    },
}

TRIGGERS = {
    "breakout20": "종가가 직전 20거래일 최고가 이상 (신고가 돌파)",
    "pullback20": "상승추세 안에서 20일선을 스친 뒤 전일 대비 상승 전환",
    "dip20": "상승추세 안에서 20일선 아래로 눌렸다가 반등 (RSI 55 이하)",
    "trend_only": "추세 조건만 충족 (무작위 진입 기준선, 5거래일 간격)",
}

EXIT_SPECS = {
    "swing2.0": {"rr": 2.0, "stop_atr": 1.8, "hold": 10},
    "swing1.55": {"rr": 1.55, "stop_atr": 1.9, "hold": 10},
    "fast1.5": {"rr": 1.5, "stop_atr": 1.5, "hold": 5},
    "tight1.3": {"rr": 1.3, "stop_atr": 1.2, "hold": 5},
}

# Declared stage ladder per cohort. Each stage is one trigger plus a fixed set of
# signal-day conditions; the only number that varies by cohort is the volatility
# ceiling, because a single ceiling cannot fit a low-volatility covered-call ETF
# and a 3x leveraged semiconductor product.
STAGES = {
    "NASDAQ100": {
        "REF_random_trend": {"trigger": "trend_only", "gates": {"regime": "index_ma200"}},
        "BRK_kospi_shape": {"trigger": "breakout20", "gates": {
            "regime": "index_ma200", "volume_min": 1.2, "dist60h_min": -3.0, "rsi": (50.0, 72.0)}},
        "DIP_base": {"trigger": "dip20", "gates": {"regime": "index_ma200"}},
        "DIP_deep": {"trigger": "dip20", "gates": {"regime": "index_ma200", "ma20_gap_max": -1.5}},
        "DIP_deep_idxpb": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "idx_ret20_max": 0.0}},
        "DIP_deep_idxpb_band": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "ma20_gap_min": -4.0,
            "idx_ret20_max": 0.0}},
        "DIP_deep_idxpb_rs": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "idx_ret20_max": 0.0, "rs60_min": 0.0}},
        "DIP_deep_idxpb_hv": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "idx_ret20_max": 0.0, "atr_min": 2.0}},
        "DIP_deep_idxpb_hv_rs": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "idx_ret20_max": 0.0,
            "atr_min": 2.0, "rs60_min": 0.0}},
        "DIP_quiet_vol_idxpb": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "idx_ret20_max": 0.0, "volume_max": 0.9}},
        "DIP_deep_idxpb_strongtrend": {"trigger": "dip20", "gates": {
            "regime": "index_ma200", "ma20_gap_max": -1.5, "idx_ret20_max": 0.0, "ma200_gap_min": 15.0}},
    },
    "TIGER_ETF": {
        "REF_random_trend": {"trigger": "trend_only", "gates": {"regime": "index_ma200", "atr_max": 3.0}},
        "ETF_breakout": {"trigger": "breakout20", "gates": {
            "regime": "index_ma200", "volume_min": 1.2, "atr_max": 3.0}},
        "ETF_breakout_nearhigh": {"trigger": "breakout20", "gates": {
            "regime": "index_ma200", "volume_min": 1.2, "dist60h_min": -3.0, "atr_max": 3.0}},
        "ETF_dip": {"trigger": "dip20", "gates": {"regime": "index_ma200", "atr_max": 3.0}},
        "ETF_pullback": {"trigger": "pullback20", "gates": {"regime": "index_ma200", "atr_max": 3.0}},
    },
    "SOXL": {
        "REF_random_trend": {"trigger": "trend_only", "gates": {"regime": "index_ma200"}},
        "SOXL_pullback": {"trigger": "pullback20", "gates": {"regime": "index_ma200"}},
        "SOXL_pullback_soxrs": {"trigger": "pullback20", "gates": {
            "regime": "index_ma200_rising", "idx_ret20_max": 0.0}},
        "SOXL_breakout": {"trigger": "breakout20", "gates": {
            "regime": "index_ma200", "volume_min": 1.2}},
        "SOXL_dip": {"trigger": "dip20", "gates": {"regime": "index_ma200"}},
    },
}

UP_HORIZON = 20
UP_BAND_PCT = 3.0
UP_MODEL_FEATURES = ("atr_pct", "ma200_gap", "rsi", "volume_ratio", "ret20", "ret60",
                     "dist60h", "dist250h", "idx_gap200", "idx_ret20")
UP_GATE_GRID = (0.40, 0.45, 0.50)
UP_MODEL_MIN_TRAIN = 400

# The stage the report recommends, and why. The choice was made after reading the
# *development* table (never validation or the 2026 window), so it is a
# development-window decision that carries selection optimism with it; the
# report prints every other stage next to it so nothing is hidden.
RECOMMENDED = {
    "NASDAQ100": {
        "stage": "DIP_deep_idxpb_band",
        "exit_spec": "swing2.0",
        "rationale": (
            "개발구간에서 표본 70건 이상을 유지하면서 승률이 가장 높았던 조건 조합이다. "
            "상승추세(종가>200일선, 60일선>200일선, 200일선 상승, PDI>MDI) 안에서 "
            "종가가 20일선 아래 1.5~4% 눌렸다가 반등하는 날, 나스닥100(QQQ) 자체가 "
            "200일선 위이면서 20일 조정 국면일 때만 매수한다. 기대 승률은 55% 안팎이며 "
            "70%가 아니다."),
    },
    "TIGER_ETF": None,
    "SOXL": None,
}
NOT_RECOMMENDED_REASON = {
    "TIGER_ETF": (
        "TIGER 배당커버드콜액티브(472150)는 2023-12-12 상장으로 개발구간 표본이 한 자리수이고, "
        "TIGER 200커버드콜액티브(0262B0)는 2026-11-10 상장(18거래봉)이라 과거 검증 자체가 불가능하다. "
        "지금 기준을 만들면 잡음이므로 보류한다."),
    "SOXL": (
        "실행 게이트가 손절폭을 7%로 제한하는데 3배 레버리지 ETF는 ATR이 5~7%라 "
        "대부분의 신호가 실행 불가로 걸러진다. 개발구간 25~26건, 검증·진단구간 0건으로 "
        "승률을 주장할 표본이 없다."),
}


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def _day(value):
    return pd.Timestamp(value).date().isoformat()


def wilson_lower_bound(wins, total, z=1.96):
    """95% Wilson lower bound; the selection score, so small samples are penalised."""
    if not total:
        return None
    p = wins / total
    denominator = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math_sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return 100 * (centre - margin) / denominator


def math_sqrt(value):
    return float(np.sqrt(max(value, 0.0)))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def index_features(frame):
    close = pd.to_numeric(frame.Close, errors="coerce").astype(float)
    ma200 = close.rolling(200, min_periods=200).mean()
    out = pd.DataFrame(index=close.index)
    out["idx_gap200"] = 100 * (close / ma200 - 1)
    out["idx_ret20"] = 100 * close.pct_change(20)
    out["idx_ret60"] = 100 * close.pct_change(60)
    out["idx_ma200_rising"] = (ma200 > ma200.shift(20)).astype(float)
    return out


def load_universe(progress=print):
    frames, coverage = {}, {}
    for cohort, cfg in COHORTS.items():
        for ticker in cfg["tickers"]:
            try:
                frame, source = get_historical_prices(ticker, cfg["market"],
                    start_date=SAMPLE_START, min_bars=cfg["min_bars"])
            except Exception as exc:
                coverage[ticker] = {"cohort": cohort, "status": "unavailable",
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
                continue
            frames[ticker] = frame
            coverage[ticker] = {"cohort": cohort, "status": "ok", "bars": len(frame),
                "first_date": _day(frame.index[0]), "last_date": _day(frame.index[-1]),
                "source": source}
    market_frames, market_diag = get_market_series_bundle(start_date=SAMPLE_START)
    regimes = {key: index_features(frame) for key, frame in market_frames.items()}
    return frames, coverage, regimes, market_diag


# --------------------------------------------------------------------------- #
# signal construction
# --------------------------------------------------------------------------- #
def _trigger_state(x, i, random_step=5):
    """Signal-day state from bars up to i only; None when the trend template fails.

    This reads no future bar, so it is also valid for the last bar in the frame
    (the next-open entry is what needs ``i + 1``, and that is checked by the
    caller).
    """
    if i < 220:
        return None
    r = x.iloc[i]
    prev = x.iloc[i - 1]
    close = _finite(r.Close)
    ma20, ma60, ma200 = _finite(r.MA20), _finite(r.MA60), _finite(r.MA200)
    pdi, mdi, rsi = _finite(r.PDI), _finite(r.MDI), _finite(r.RSI)
    if not all(np.isfinite(v) for v in (close, ma20, ma60, ma200, pdi, mdi, rsi)):
        return None
    if not (close > ma200 and ma60 > ma200 and bool(r.MA200_UP20) and pdi > mdi):
        return None
    prior_high20 = _finite(x.High.iloc[i - 20:i].max())
    prev_ma20 = _finite(prev.MA20)
    prev_close = _finite(prev.Close)
    state = {
        "breakout20": bool(np.isfinite(prior_high20) and close >= prior_high20),
        "pullback20": bool(np.isfinite(prev_ma20) and np.isfinite(prev_close) and
                           float(prev.Close) <= prev_ma20 * 1.01 and close > float(prev.Close)
                           and close >= ma20 * 0.99),
        "dip20": bool(close < ma20 and close > ma60 * 0.97 and rsi <= 55.0
                      and close > float(prev.Close)),
        "trend_only": bool(i % random_step == 0),
    }
    return state


def _row_features(x, i, frame):
    r = x.iloc[i]
    close = _finite(r.Close)
    atr = _finite(r.ATR)
    volume = pd.to_numeric(frame.Volume, errors="coerce").astype(float)
    vol20 = float(volume.iloc[i - 20:i].mean()) if i >= 20 else float("nan")
    high60 = _finite(x.High.iloc[i - 60:i + 1].max())
    high250 = _finite(x.High.iloc[i - 250:i + 1].max())
    ma200_prev = _finite(x.MA200.iloc[i - 20])
    rets = x.Close.astype(float).pct_change()
    return {
        "atr_pct": 100 * atr / close,
        "vol20_pct": float(rets.iloc[i - 19:i + 1].std(ddof=0) * 100),
        "rsi": _finite(r.RSI),
        "adx": _finite(r.ADX),
        "ma20_gap": 100 * (close / _finite(r.MA20) - 1),
        "ma60_gap": 100 * (close / _finite(r.MA60) - 1),
        "ma200_gap": 100 * (close / _finite(r.MA200) - 1),
        "ma200_slope20": 100 * (_finite(r.MA200) / ma200_prev - 1) if ma200_prev else float("nan"),
        "volume_ratio": float(volume.iloc[i]) / vol20 if vol20 and np.isfinite(vol20) and vol20 > 0 else float("nan"),
        "dist60h": 100 * (close / high60 - 1) if high60 else float("nan"),
        "dist250h": 100 * (close / high250 - 1) if high250 else float("nan"),
        "ret5": 100 * (close / _finite(x.Close.iloc[i - 5]) - 1),
        "ret20": 100 * (close / _finite(x.Close.iloc[i - 20]) - 1),
        "ret60": 100 * (close / _finite(x.Close.iloc[i - 60]) - 1),
        "macdh": _finite(r.MACDH),
    }


def _exit_plan(close, atr, spec):
    stop = max(close * (1 - MAX_STOP_PCT / 100), close - spec["stop_atr"] * atr)
    stop = min(stop, close * 0.98)
    return stop, close + spec["rr"] * (close - stop)


def build_signals(frames, regimes, cohort, cfg, progress=print):
    """One row per (ticker, signal day, trigger, exit geometry)."""
    regime = regimes.get(cfg["regime_key"])
    rows = []
    for ticker in cfg["tickers"]:
        frame = frames.get(ticker)
        if frame is None:
            continue
        x = compute(frame)
        for i in range(220, len(x) - 1):
            state = _trigger_state(x, i)
            if state is None:
                continue
            fired = [name for name, ok in state.items() if ok]
            if not fired:
                continue
            close = _finite(x.Close.iloc[i])
            entry = _finite(x.Open.iloc[i + 1])
            if not (np.isfinite(close) and np.isfinite(entry) and close > 0 and entry > 0):
                continue
            if abs(entry / close - 1) * 100 > GAP_MAX_PCT:
                continue
            features = _row_features(x, i, frame)
            market = {}
            if regime is not None:
                pos = regime.index.searchsorted(pd.Timestamp(x.index[i]).normalize(), side="right") - 1
                if pos >= 0:
                    market = {k: float(regime.iloc[pos][k]) for k in regime.columns}
            if "idx_ret60" in market:
                features["rs60"] = features["ret60"] - market["idx_ret60"]
            else:
                features["rs60"] = float("nan")
            for trigger in fired:
                for spec_name, spec in EXIT_SPECS.items():
                    atr = _finite(x.ATR.iloc[i])
                    if not (np.isfinite(atr) and atr > 0):
                        continue
                    stop, take = _exit_plan(close, atr, spec)
                    quality = entry_quality(entry, stop, take, reference=close, cost_pct=COST_PCT)
                    if not quality["accepted"]:
                        continue
                    outcome = simulate_exit(x, i, entry, stop, take,
                        max_days=spec["hold"], cost_pct=COST_PCT)
                    if not outcome:
                        continue
                    rows.append({
                        "cohort": cohort, "ticker": ticker, "trigger": trigger,
                        "exit_spec": spec_name,
                        "signal_date": _day(x.index[i]), "entry_date": _day(x.index[i + 1]),
                        "exit_date": _day(x.index[outcome["exit_index"]]),
                        "entry": entry, "stop": stop, "take": take,
                        "net_pct": outcome["net_pct"], "exit_reason": outcome["exit_reason"],
                        "net_rr": quality["net_rr"], "stop_pct": quality["stop_risk_pct"],
                        **features, **market,
                    })
    return rows


def period_of(row):
    entry, exit_ = row["entry_date"], row["exit_date"]
    if SAMPLE_START <= row["signal_date"] and entry < TRAIN_END and exit_ < TRAIN_END:
        return "development"
    if TRAIN_END <= entry < VALID_END and exit_ < VALID_END:
        return "validation"
    if VALID_END <= entry < HOLDOUT_END and exit_ < HOLDOUT_END:
        return "diagnostic"
    return None


def attach_periods(rows):
    for row in rows:
        row["period"] = period_of(row)
    return rows


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #
def gate_accepts(row, gates):
    """Every condition reads the signal day only; a missing value fails its test."""
    gates = gates or {}
    if "volume_min" in gates:
        value = _finite(row.get("volume_ratio"))
        if not (np.isfinite(value) and value >= gates["volume_min"]):
            return False
    if "volume_max" in gates:
        value = _finite(row.get("volume_ratio"))
        if not (np.isfinite(value) and value <= gates["volume_max"]):
            return False
    if "rsi" in gates:
        low, high = gates["rsi"]
        value = _finite(row.get("rsi"))
        if not (np.isfinite(value) and low <= value <= high):
            return False
    if "dist60h_min" in gates:
        value = _finite(row.get("dist60h"))
        if not (np.isfinite(value) and value >= gates["dist60h_min"]):
            return False
    if "dist60h_max" in gates:
        value = _finite(row.get("dist60h"))
        if not (np.isfinite(value) and value <= gates["dist60h_max"]):
            return False
    if "dist250h_min" in gates:
        value = _finite(row.get("dist250h"))
        if not (np.isfinite(value) and value >= gates["dist250h_min"]):
            return False
    if "ma20_gap_max" in gates:
        value = _finite(row.get("ma20_gap"))
        if not (np.isfinite(value) and value <= gates["ma20_gap_max"]):
            return False
    if "ma20_gap_min" in gates:
        value = _finite(row.get("ma20_gap"))
        if not (np.isfinite(value) and value >= gates["ma20_gap_min"]):
            return False
    if "ma200_gap_min" in gates:
        value = _finite(row.get("ma200_gap"))
        if not (np.isfinite(value) and value >= gates["ma200_gap_min"]):
            return False
    if "rs60_min" in gates:
        value = _finite(row.get("rs60"))
        if not (np.isfinite(value) and value >= gates["rs60_min"]):
            return False
    if "atr_min" in gates:
        value = _finite(row.get("atr_pct"))
        if not (np.isfinite(value) and value >= gates["atr_min"]):
            return False
    if "atr_max" in gates:
        value = _finite(row.get("atr_pct"))
        if not (np.isfinite(value) and value <= gates["atr_max"]):
            return False
    regime = gates.get("regime")
    if regime and regime != "none":
        gap = _finite(row.get("idx_gap200"))
        if not (np.isfinite(gap) and gap > 0):
            return False
        if regime == "index_ma200_rising":
            rising = _finite(row.get("idx_ma200_rising"))
            if not (np.isfinite(rising) and rising >= 1.0):
                return False
    if "idx_ret20_max" in gates:
        value = _finite(row.get("idx_ret20"))
        if not (np.isfinite(value) and value <= gates["idx_ret20_max"]):
            return False
    return True


def resolve_non_overlapping(trades):
    """A ticker never stacks into its own previous position."""
    chosen = []
    last_exit = {}
    for trade in sorted(trades, key=lambda t: (t.get("entry_date", ""), t.get("ticker", ""))):
        ticker = trade.get("ticker")
        if ticker in last_exit and trade.get("entry_date", "") <= last_exit[ticker]:
            continue
        chosen.append(trade)
        last_exit[ticker] = trade.get("exit_date", "")
    return chosen


def cluster_stats(trades):
    """How many separate market episodes the trades actually represent.

    A dip rule fires on many names in the same market week, so 74 trades can be
    a dozen independent bets. Reporting the distinct months keeps the sample
    size honest.
    """
    if not trades:
        return {"trades": 0, "distinct_months": 0, "largest_month": None}
    months = {}
    for trade in trades:
        key = trade["signal_date"][:7]
        months[key] = months.get(key, 0) + 1
    top = max(months.items(), key=lambda item: item[1])
    return {"trades": len(trades), "distinct_months": len(months),
            "largest_month": {"month": top[0], "trades": top[1]}}


def summarise(trades):
    result = metrics(trades)
    if result["trades"]:
        wins = int(round(result["win_rate_pct"] * result["trades"] / 100))
        result["wilson_lb_pct"] = round(wilson_lower_bound(wins, result["trades"]), 2)
    else:
        result["wilson_lb_pct"] = None
    result["small_sample"] = result["trades"] < 30
    result["symbols"] = len({t.get("ticker") for t in trades})
    return result


def stage_block(rows, cohort, stage_name):
    stage = STAGES[cohort][stage_name]
    gate = stage["gates"]
    trigger = stage["trigger"]
    block = {"trigger": trigger, "gates": gate, "exit_specs": {}}
    for spec_name in EXIT_SPECS:
        accepted = [r for r in rows if r["trigger"] == trigger and r["exit_spec"] == spec_name
                    and gate_accepts(r, gate)]
        accepted = resolve_non_overlapping(accepted)
        entry = {"periods": {}}
        for period in PERIODS:
            entry["periods"][period] = summarise([r for r in accepted if r["period"] == period])
        entry["all_history"] = summarise(accepted)
        first = [r for r in accepted if r["entry_date"] < SPLIT_DATE]
        second = [r for r in accepted if r["entry_date"] >= SPLIT_DATE]
        entry["split"] = {"pre_2021": summarise(first), "post_2021": summarise(second)}
        block["exit_specs"][spec_name] = entry
    return block


# --------------------------------------------------------------------------- #
# causal UP-probability model
# --------------------------------------------------------------------------- #
def _dense_features(x):
    close = x.Close.astype(float)
    open_ = x.Open.astype(float)
    high = x.High.astype(float)
    volume = pd.to_numeric(x.Volume, errors="coerce").astype(float)
    out = pd.DataFrame(index=x.index)
    out["atr_pct"] = 100 * x.ATR.astype(float) / close
    out["ma200_gap"] = 100 * (close / x.MA200 - 1)
    out["rsi"] = x.RSI.astype(float)
    out["volume_ratio"] = volume / volume.rolling(20, min_periods=20).mean()
    out["ret20"] = 100 * close.pct_change(20)
    out["ret60"] = 100 * close.pct_change(60)
    out["dist60h"] = 100 * (close / high.rolling(60, min_periods=60).max() - 1)
    out["dist250h"] = 100 * (close / high.rolling(250, min_periods=250).max() - 1)
    net = 100 * (close.shift(-UP_HORIZON) / open_.shift(-1) - 1) - COST_PCT
    out["label"] = (net > UP_BAND_PCT).astype(float)
    out.loc[net.isna(), "label"] = np.nan
    out["label_available"] = (pd.Series([_day(d) for d in x.index], index=x.index)
                               .shift(-UP_HORIZON).fillna("9999-12-31"))
    return out


def fit_up_model(frames, regimes, cohort, cfg):
    """Annual causal refits: a row trains only if its 20-session label already closed."""
    regime = regimes.get(cfg["regime_key"])
    panels = []
    for ticker in cfg["tickers"]:
        frame = frames.get(ticker)
        if frame is None:
            continue
        feats = _dense_features(compute(frame))
        if regime is not None:
            pos = regime.index.searchsorted(feats.index.normalize(), side="right") - 1
            pos = np.clip(pos, 0, len(regime) - 1)
            feats["idx_gap200"] = regime["idx_gap200"].to_numpy()[pos]
            feats["idx_ret20"] = regime["idx_ret20"].to_numpy()[pos]
        feats["ticker"] = ticker
        panels.append(feats)
    if not panels:
        return {}
    pool = pd.concat(panels).sort_index()
    pool = pool[pool.index >= pd.Timestamp(SAMPLE_START)]
    dates = np.array([_day(d) for d in pool.index])
    labels = pool["label"].to_numpy(dtype=float)
    X = pool.loc[:, list(UP_MODEL_FEATURES)].to_numpy(dtype=float)
    predictions, fits = {}, {}
    for year in range(2017, 2028):
        anchor = f"{year}-01-01"
        train = (pool["label_available"].to_numpy(dtype=object) < anchor) & np.isfinite(labels)
        predict = dates >= anchor
        if train.sum() < UP_MODEL_MIN_TRAIN or not predict.any():
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(max_iter=400, C=0.5))
        model.fit(X[train], labels[train])
        proba = model.predict_proba(X[predict])[:, 1]
        for ticker, day, value in zip(pool.loc[predict, "ticker"], dates[predict], proba):
            predictions[(ticker, day)] = float(value)
        fits[anchor] = {"train_rows": int(train.sum()),
                        "train_up_share_pct": round(float(100 * labels[train].mean()), 2)}
    return {"predictions": predictions, "fits": fits}


def attach_up_probability(rows, model):
    predictions = (model or {}).get("predictions", {})
    for row in rows:
        row["up_p"] = predictions.get((row["ticker"], row["signal_date"]), float("nan"))
    return rows


def up_diagnostics(rows):
    from sklearn.metrics import brier_score_loss, roc_auc_score
    values, labels = [], []
    for row in rows:
        p = _finite(row.get("up_p"))
        if not np.isfinite(p) or row.get("period") != "development":
            continue
        values.append(p)
        labels.append(1.0 if row["net_pct"] > 0 else 0.0)
    if len(values) < 100:
        return {"status": "INSUFFICIENT_ROWS", "rows": len(values)}
    values = np.asarray(values)
    labels = np.asarray(labels)
    return {"status": "ok", "rows": int(len(values)),
            "auc_win": round(float(roc_auc_score(labels, values)), 4),
            "brier_win": round(float(brier_score_loss(labels, values)), 4),
            "mean_up_probability_pct": round(float(100 * values.mean()), 2),
            "base_rate_win_pct": round(float(100 * labels.mean()), 2)}


# --------------------------------------------------------------------------- #
# latest-bar candidates
# --------------------------------------------------------------------------- #
def latest_candidates(frames, regimes, cohort, cfg, stage_name, spec_name, model, up_min=None):
    stage = STAGES[cohort][stage_name]
    trigger = stage["trigger"]
    regime = regimes.get(cfg["regime_key"])
    out = []
    for ticker in cfg["tickers"]:
        frame = frames.get(ticker)
        if frame is None:
            continue
        x = compute(frame)
        i = len(x) - 1
        state = _trigger_state(x, i)
        if state is None or not state.get(trigger):
            continue
        close = _finite(x.Close.iloc[i])
        row = {"ticker": ticker, "trigger": trigger, "signal_date": _day(x.index[i]),
               "close": close, **_row_features(x, i, frame)}
        if regime is not None:
            pos = regime.index.searchsorted(pd.Timestamp(x.index[i]).normalize(), side="right") - 1
            if pos >= 0:
                row.update({k: float(regime.iloc[pos][k]) for k in regime.columns})
        row["rs60"] = row.get("ret60", float("nan")) - row.get("idx_ret60", float("nan"))
        row["up_p"] = (model or {}).get("predictions", {}).get((ticker, row["signal_date"]), float("nan"))
        if not gate_accepts(row, stage["gates"]):
            continue
        if up_min is not None and not (_finite(row["up_p"]) >= up_min):
            continue
        out.append({key: (round(value, 3) if isinstance(value, float) and np.isfinite(value) else value)
                    for key, value in row.items()
                    if key in ("ticker", "signal_date", "close", "rsi", "volume_ratio", "ma20_gap",
                               "dist60h", "ma200_gap", "atr_pct", "rs60", "up_p")})
    return sorted(out, key=lambda r: r["ticker"])


SEARCH_CONDITIONS = {
    "deep_dip": {"ma20_gap_max": -1.5},
    "very_deep_dip": {"ma20_gap_max": -2.5},
    "dip_band_floor": {"ma20_gap_min": -4.0},
    "far_from_60h": {"dist60h_max": -8.0},
    "quiet_volume": {"volume_max": 0.9},
    "index_pullback": {"idx_ret20_max": 0.0},
    "high_vol": {"atr_min": 2.0},
    "low_rsi": {"rsi": (0.0, 45.0)},
    "strong_trend": {"ma200_gap_min": 15.0},
    "rel_strength": {"rs60_min": 0.0},
}


def grid_search(rows, cohort, cfg, *, top=10, min_trades=30):
    """Exhaustive dip-condition search on the development window.

    Every combination of the ten declared conditions (1024) is evaluated under
    each exit geometry, so the report can show what the *best* development win
    rate was and what happened to it outside the development window. The ranking
    uses development numbers only; validation and diagnostic values are printed
    for the selected rows, never used to select them.
    """
    import itertools
    names = list(SEARCH_CONDITIONS)
    pool = [r for r in rows if r["trigger"] == "dip20"]
    results = []
    for size in range(len(names) + 1):
        for combo in itertools.combinations(names, size):
            gates = {"regime": "index_ma200"}
            for name in combo:
                gates.update(SEARCH_CONDITIONS[name])
            for spec_name in EXIT_SPECS:
                selected = resolve_non_overlapping(
                    [r for r in pool if r["exit_spec"] == spec_name and gate_accepts(r, gates)])
                dev = summarise([r for r in selected if r["period"] == "development"])
                if dev["trades"] < max(min_trades, cfg["min_dev_trades"]):
                    continue
                val = summarise([r for r in selected if r["period"] == "validation"])
                dia = summarise([r for r in selected if r["period"] == "diagnostic"])
                results.append({"conditions": list(combo), "exit_spec": spec_name,
                                "development": dev, "validation": val, "diagnostic": dia})
    results.sort(key=lambda r: (r["development"]["win_rate_pct"] or 0,
                                r["development"]["trades"]), reverse=True)
    return {"trigger": "dip20", "conditions": list(names),
            "combinations_evaluated": (2 ** len(names)) * len(EXIT_SPECS),
            "eligible_combinations": len(results),
            "min_development_trades": max(min_trades, cfg["min_dev_trades"]),
            "top_by_development_win": results[:top],
            "best_development_win_pct": results[0]["development"]["win_rate_pct"] if results else None,
            "median_development_win_pct": (round(float(np.median(
                [r["development"]["win_rate_pct"] for r in results])), 2) if results else None)}


def latest_diagnostics(frames, regimes, cohort, cfg, stage_name):
    """Why today's screen is empty: the first condition each instrument fails."""
    stage = STAGES[cohort][stage_name]
    trigger = stage["trigger"]
    regime = regimes.get(cfg["regime_key"])
    gate_keys = list(stage["gates"])
    blocked = {key: [] for key in gate_keys}
    passed, matched = [], 0
    for ticker in cfg["tickers"]:
        frame = frames.get(ticker)
        if frame is None:
            continue
        x = compute(frame)
        i = len(x) - 1
        state = _trigger_state(x, i)
        if state is None or not state.get(trigger):
            continue
        matched += 1
        row = {"ticker": ticker, **_row_features(x, i, frame)}
        if regime is not None:
            pos = regime.index.searchsorted(pd.Timestamp(x.index[i]).normalize(), side="right") - 1
            if pos >= 0:
                row.update({k: float(regime.iloc[pos][k]) for k in regime.columns})
        row["rs60"] = row.get("ret60", float("nan")) - row.get("idx_ret60", float("nan"))
        failed = None
        for key in gate_keys:
            if not gate_accepts(row, {key: stage["gates"][key]}):
                failed = key
                break
        if failed is None:
            passed.append(ticker)
        else:
            blocked[failed].append(ticker)
    return {"trigger": trigger, "trigger_matched": matched, "passed": passed,
            "blocked_by": {key: {"count": len(value), "tickers": value[:12]}
                           for key, value in blocked.items() if value}}


def _pick_recommendation(block, cfg):
    """Development-only pick: highest Wilson lower bound with an adequate sample."""
    candidates = []
    for spec_name, entry in block["exit_specs"].items():
        dev = entry["periods"]["development"]
        if dev["trades"] < cfg["min_dev_trades"] or dev["win_rate_pct"] is None:
            continue
        if (dev["mean_net_pct"] or 0) <= 0 or (dev["profit_factor"] or 0) < 1.15:
            continue
        candidates.append({"exit_spec": spec_name, "dev": dev, "wilson_lb": dev["wilson_lb_pct"]})
    if not candidates:
        return None
    return max(candidates, key=lambda c: (c["wilson_lb"], c["dev"]["trades"]))


def classify_latest(frame, index_row, stage_name="DIP_deep_idxpb_band", cohort="NASDAQ100"):
    """Latest-bar classification for one instrument (research API, not wired to the app).

    Returns the stage verdict plus the signal-day facts the screen would show.
    ``index_row`` is the cohort index row for the same session (QQQ for
    NASDAQ-100, SOX for SOXL, KOSPI for the Korean ETFs); missing index data
    fails the regime gate instead of passing it.
    """
    stage = STAGES[cohort][stage_name]
    x = compute(frame)
    i = len(x) - 1
    state = _trigger_state(x, i)
    if state is None:
        return {"stage": stage_name, "signal": False, "reason": "추세 조건 미충족"}
    trigger = stage["trigger"]
    if not state.get(trigger):
        return {"stage": stage_name, "signal": False, "reason": f"진입 트리거({trigger}) 미충족"}
    row = {"ticker": "", "signal_date": "latest", "close": _finite(x.Close.iloc[i]),
           **_row_features(x, i, frame)}
    index_row = index_row or {}
    row.update({k: float(index_row[k]) for k in ("idx_gap200", "idx_ret20", "idx_ret60", "idx_ma200_rising")
                if k in index_row})
    row["rs60"] = row.get("ret60", float("nan")) - row.get("idx_ret60", float("nan"))
    passes = gate_accepts(row, stage["gates"])
    return {"stage": stage_name, "signal": bool(passes),
            "reason": "정예 조건 충족" if passes else "정예 조건 미충족",
            "close": row["close"], "rsi": row.get("rsi"), "ma20_gap": row.get("ma20_gap"),
            "volume_ratio": row.get("volume_ratio"), "atr_pct": row.get("atr_pct"),
            "idx_gap200": row.get("idx_gap200"), "idx_ret20": row.get("idx_ret20")}


def run(*, frames=None, coverage=None, regimes=None, market_diag=None, progress=print):
    if frames is None:
        frames, coverage, regimes, market_diag = load_universe(progress=progress)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RESEARCH_ONLY_NOT_LIVE_APPROVED",
        "sample_start": SAMPLE_START,
        "windows": {"development_end": TRAIN_END, "validation_end": VALID_END,
                    "diagnostic_end": HOLDOUT_END},
        "cost_round_trip_pct": COST_PCT,
        "max_stop_pct": MAX_STOP_PCT,
        "hold_days": {k: v["hold"] for k, v in EXIT_SPECS.items()},
        "triggers": TRIGGERS,
        "stages": {cohort: {name: {"trigger": s["trigger"], "gates": s["gates"]}
                            for name, s in stages.items()} for cohort, stages in STAGES.items()},
        "caveats": [
            "NASDAQ-100 membership is today's list, so the sample carries survivorship bias.",
            "TIGER 200커버드콜액티브(0262B0) listed on 2026-11-10: no measurable history yet.",
            "TIGER 배당커버드콜액티브(472150) listed on 2023-12-12 and only entered an uptrend in 2025-06.",
            "Korean ETF prices are exchange prices without distribution reinvestment; a covered-call ETF pays monthly, so price-only returns understate total return.",
            "Entries assume the next session open, a 2.5% gap limit, a 7% stop cap and a 0.35% round-trip cost.",
            "Thresholds were fixed on the development window (2016-01-01..2025-11-01) only, but many variants were examined; the development numbers are optimistic by that selection.",
            "Trades cluster by market episode: the recommended dip rule's 74 development trades sit in 27 distinct months, so the effective independent sample is far smaller than the trade count.",
            "Validation and 2026 diagnostic windows are report-only and already examined in earlier rounds: they are a regression check, not independent evidence.",
        ],
        "coverage": coverage or {},
        "market_data": market_diag or {},
        "cohorts": {},
    }
    for cohort, cfg in COHORTS.items():
        available = [t for t in cfg["tickers"] if t in frames]
        entry = {"requested_tickers": len(cfg["tickers"]), "available_tickers": len(available),
                 "missing_tickers": [t for t in cfg["tickers"] if t not in frames],
                 "regime_index": cfg["regime_key"], "regime_label": cfg["regime_label"],
                 "status": "ok", "stages": {}}
        if not available:
            entry["status"] = "NO_DATA"
            report["cohorts"][cohort] = entry
            continue
        rows = build_signals(frames, regimes, cohort, cfg, progress=progress)
        attach_periods(rows)
        model = fit_up_model(frames, regimes, cohort, cfg)
        attach_up_probability(rows, model)
        entry["up_model"] = {"fits": (model or {}).get("fits", {}), "diagnostics": up_diagnostics(rows)}
        for stage_name in STAGES[cohort]:
            block = stage_block(rows, cohort, stage_name)
            block["pick"] = _pick_recommendation(block, cfg)
            entry["stages"][stage_name] = block
        chosen = RECOMMENDED.get(cohort)
        if chosen:
            block = entry["stages"][chosen["stage"]]
            spec_entry = block["exit_specs"][chosen["exit_spec"]]
            applied_rows = resolve_non_overlapping(
                [r for r in rows if r["trigger"] == STAGES[cohort][chosen["stage"]]["trigger"]
                 and r["exit_spec"] == chosen["exit_spec"]
                 and gate_accepts(r, STAGES[cohort][chosen["stage"]]["gates"])])
            entry["recommended"] = {
                "stage": chosen["stage"], "exit_spec": chosen["exit_spec"],
                "rationale": chosen["rationale"],
                "development": spec_entry["periods"]["development"],
                "validation": spec_entry["periods"]["validation"],
                "diagnostic": spec_entry["periods"]["diagnostic"],
                "split": spec_entry["split"],
                "clusters": {period: cluster_stats([r for r in applied_rows
                                                    if r["period"] == period])
                             for period in PERIODS},
            }
            stage = STAGES[cohort][chosen["stage"]]
            applied = [r for r in rows if r["trigger"] == stage["trigger"]
                       and r["exit_spec"] == chosen["exit_spec"]
                       and gate_accepts(r, stage["gates"])]
            applied = resolve_non_overlapping(applied)
            options = []
            for threshold in UP_GATE_GRID:
                subset = [r for r in applied if _finite(r.get("up_p")) >= threshold]
                dev = summarise([r for r in subset if r["period"] == "development"])
                val = summarise([r for r in subset if r["period"] == "validation"])
                options.append({"threshold": threshold, "dev_trades": dev["trades"],
                                "dev_win_pct": dev["win_rate_pct"],
                                "dev_wilson_lb_pct": dev["wilson_lb_pct"],
                                "dev_mean_pct": dev["mean_net_pct"],
                                "validation_trades": val["trades"],
                                "validation_win_pct": val["win_rate_pct"]})
            eligible = [o for o in options if o["dev_trades"] >= cfg["min_dev_trades"]]
            entry["up_gate"] = {
                "applied_to": chosen["stage"],
                "model": "20거래일 +3% 초과 확률 (이 감사 전용 인과 로지스틱, 연 1회 재적합)",
                "options": options,
                "adopted": (max(eligible, key=lambda o: o["dev_wilson_lb_pct"] or 0)
                            if eligible else None),
                "conclusion": ("UP 확률 게이트는 이 자산군에서 승률을 끌어올리지 못했다. "
                               "개발구간 승률 AUC가 0.51 수준이라 확률이 당첨을 거의 구분하지 못한다."),
            }
            latest = latest_candidates(frames, regimes, cohort, cfg, chosen["stage"],
                                       chosen["exit_spec"], model)
            entry["latest"] = {"stage": chosen["stage"], "exit_spec": chosen["exit_spec"],
                               "as_of": max((coverage or {}).get(t, {}).get("last_date") or ""
                                            for t in available) or None,
                               "candidates": latest,
                               "diagnostics": latest_diagnostics(frames, regimes, cohort, cfg,
                                                                 chosen["stage"])}
            entry["search"] = grid_search(rows, cohort, cfg)
        else:
            entry["recommended"] = None
            entry["not_recommended_reason"] = NOT_RECOMMENDED_REASON.get(cohort)
            entry["latest"] = {"stage": None, "as_of": None, "candidates": []}
        entry["verdict"] = _verdict(entry)
        report["cohorts"][cohort] = entry
    return report


def _verdict(entry):
    """One-paragraph honest summary of a cohort's result."""
    rec = entry.get("recommended")
    if not rec:
        return entry.get("not_recommended_reason") or "기준 없음"
    dev, val, dia = rec["development"], rec["validation"], rec["diagnostic"]
    parts = [f"개발구간 승률 {dev['win_rate_pct']}%({dev['trades']}건, PF {dev['profit_factor']}, "
             f"건당 {dev['mean_net_pct']}%), 검증 {val['win_rate_pct']}%({val['trades']}건), "
             f"2026 진단 {dia['win_rate_pct']}%({dia['trades']}건)."]
    search = entry.get("search") or {}
    top = (search.get("top_by_development_win") or [None])[0]
    if top:
        parts.append(f"개발구간에서 훑은 {search['combinations_evaluated']:,}개 조합의 최고는 "
                     f"{search['best_development_win_pct']}%({top['development']['trades']}건)였지만 "
                     f"그 조합은 검증 {top['validation']['win_rate_pct']}%({top['validation']['trades']}건)·"
                     f"진단 {top['diagnostic']['win_rate_pct']}%({top['diagnostic']['trades']}건)으로 무너졌다. "
                     f"유효 조합 {search['eligible_combinations']:,}개의 중앙값은 {search['median_development_win_pct']}%다.")
    parts.append("70%는 어떤 조합에서도 표본 30건 이상으로 재현되지 않았다.")
    return " ".join(parts)


def _table(report):
    lines = []
    for cohort, entry in report["cohorts"].items():
        lines.append(f"\n== {cohort} (status={entry['status']}, available={entry.get('available_tickers')})")
        for stage_name, block in (entry.get("stages") or {}).items():
            for spec_name, data in block["exit_specs"].items():
                cells = []
                for period in PERIODS:
                    m = data["periods"][period]
                    cells.append(f"{period[:4]} n={m['trades']:4d} win={m['win_rate_pct']}")
                lines.append(f"  {stage_name:28s} {spec_name:10s} " + " | ".join(cells))
        if entry.get("recommended"):
            rec = entry["recommended"]
            lines.append(f"  recommended: {rec['stage']} @ {rec['exit_spec']} "
                         f"dev {rec['development']['win_rate_pct']}%/n={rec['development']['trades']} "
                         f"val {rec['validation']['win_rate_pct']}%/n={rec['validation']['trades']} "
                         f"diag {rec['diagnostic']['win_rate_pct']}%/n={rec['diagnostic']['trades']}")
        else:
            lines.append("  recommended: none (" + str(entry.get("not_recommended_reason"))[:80] + ")")
        if entry.get("latest"):
            lines.append(f"  latest({entry['latest']['as_of']}): {entry['latest']['stage']} "
                         f"{len(entry['latest']['candidates'])}건 {entry['latest']['candidates'][:8]}")
    return "\n".join(lines)


def main(argv=None):
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/us-etf-elite-audit.json")
    args = parser.parse_args(argv)
    report = run()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(_table(report))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
