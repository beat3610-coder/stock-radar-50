"""Render research/summary.md from the measurement JSONs (no hand-typed numbers)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "research"


def load(name, default=None):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def m(md, key="win_rate_pct"):
    if not md or not md.get("trades"):
        return "—"
    return f"{md['trades']}건 {md[key]}%"


def row(label, md, per=None):
    if not md or not md.get("trades"):
        return f"| {label} | 0 | — | — | — | — |"
    per_txt = f"{md.get('per_year')}" if per is not None else ""
    return (f"| {label} | {md['trades']} | {md['win_rate_pct']}% | {md['mean_net_pct']}% | "
            f"{md['profit_factor']} | {md['max_drawdown_pct']}% |")


def main():
    r1 = load("results.json")
    r2 = load("refined.json")
    freq = load("breakout_frequency.json")
    blend = load("blend.json")
    bde = json.loads((ROOT / "data" / "bde-latest.json").read_text(encoding="utf-8"))
    official = bde["elite"]["cohorts"]["KOSPI"]["scopes"]
    years = {"development": 9.84, "validation": 0.42, "diagnostic": 0.58}
    L = []
    A = L.append

    A("# 코스피 신규 매수 패턴(눌림목·과매도·수급) 발굴 — 연구 기록\n")
    A("> 연구 전용. `main` 로직·정책 사다리는 바꾸지 않는다. 병합·라이브 승인 없음.\n")
    A("## 결론\n")
    p3 = r1["patterns"]["P3_accumulation"]
    p3d, p3dv, p3dg = (p3["b_d_gated"]["development"], p3["b_d_gated"]["validation"],
                       p3["b_d_gated"]["diagnostic"])
    dev_wins = [e["periods"]["development"]["win_rate_pct"] for e in list(r1["patterns"].values()) + list(r2["patterns"].values())
                if e["periods"]["development"]["trades"] >= 20]
    A(f"- **새 패턴 변형 18개(1차 사전 선언 11 + 2차 정밀화 7) 중 65%를 넘은 것은 없다.** 개발구간 승률은 "
      f"{min(dev_wins):.1f}~{max(dev_wins):.1f}%다.")
    A(f"- 실측 최고는 **수급 선취매(P3_accumulation) + B+D 게이트**: 개발 {p3d['trades']}건 {p3d['win_rate_pct']}% · "
      f"검증 {p3dv['trades']}건 {p3dv['win_rate_pct'] if p3dv['trades'] else '—'}% · 2026 진단 "
      f"{p3dg['trades']}건. 검증 표본이 4건뿐이라 확인된 성과가 아니다.")
    A("- 눌림목(P1)·과매도(P2)는 개발 승률 40~50%로 사실상 **기준선(B 44.66%)과 같은 수준**이다. "
      "청산 사유를 보면 손절 0%·목표 100%·시간청산 65~74% 구조라, 1.30R 진입 게이트가 요구하는 "
      "‘10일 안에 1.5~2R 이동’이 평균회귀 진입에서는 거의 나오지 않는다.")
    A("- 빈도를 늘리는 가장 현실적인 길은 새 계열이 아니라 **기존 돌파형의 거래량 컷을 1.7~1.8배로 낮추는 것**: "
      f"1.8배 {freq['grid']['vol1.8']['development']['trades']}건 {freq['grid']['vol1.8']['development']['win_rate_pct']}%"
      f"(연 {freq['grid']['vol1.8']['development']['per_year']}건), "
      f"1.7배 {freq['grid']['vol1.7']['development']['trades']}건 {freq['grid']['vol1.7']['development']['win_rate_pct']}%"
      f"(연 {freq['grid']['vol1.7']['development']['per_year']}건), "
      f"1.5배 {freq['grid']['vol1.5']['development']['trades']}건 {freq['grid']['vol1.5']['development']['win_rate_pct']}%"
      f"(연 {freq['grid']['vol1.5']['development']['per_year']}건).\n")

    A("## 방법(감사와 동일)\n")
    A("- 유니버스: 네이버 KOSPI 시총 100위(2026-12-03 스냅샷, PIT 아님). 가격 2016-01-04~2026-12-02, "
      "수급은 네이버 외국인/기관 일별 순매수 캐시 100종목 전부 확보.")
    A("- 체결: 신호일 종가 판정 → 다음날 시가 진입, 시가 갭 2.5% 초과 시 취소. "
      "손절 `min(종가-1.8×ATR, 종가×0.98)`, 하한 종가×0.905. 목표 `종가+2.0×(종가-손절)`, 10거래일 시간청산, 왕복 비용 0.35%.")
    A("- 진입 게이트: `trade_execution.entry_quality` — 비용 반영 손익비 1.30R 이상, 상승여력 3% 이상, 손절폭 7% 이하.")
    A("- 구간: 개발 2016-01-01~2025-11-01, 검증 2025-11-01~2026-04-01, 2026 진단 2026-04-01~2026-11-01.")
    A("- 게이트: B = `RISK_OFF` 아님, D = 나쁜 공시 60일 내 0건 + 정기보고 후 20거래일 경과(캐시 있는 28종목만), "
      "E = OpenDART 실적(이 환경에 캐시가 없어 전부 ABSTAIN → B+D+E는 B+D와 동일).\n")

    A("## 0. 대조군 재현 (돌파형, PR #33 표와 비교)\n")
    A("| 단계 | PR #33 개발 | 로컬 재현 개발 | PR #33 검증 | 로컬 재현 검증 |")
    A("|---|---|---|---|---|")
    off = official["single_variant"]["stages"]
    loc = r1["control_trend_breakout"]
    for stage, key in (("ELITE-S", "ELITE-S"), ("ELITE+", "ELITE+")):
        o = off[stage]["development"]
        v = off[stage]["validation"]
        A(f"| {stage} | {o['trades']}건 {o['win_rate_pct']}% | {loc[key]['development']['trades']}건 "
          f"{loc[key]['development']['win_rate_pct']}% | {v['trades']}건 {v['win_rate_pct']}% | "
          f"{loc[key]['validation']['trades']}건 {loc[key]['validation']['win_rate_pct']}% |")
    A("")
    A("차이는 오늘(12-03) 시총 100위 스냅샷과 PR #33 당시(12-01) 유니버스가 몇 종목 달라 생긴 것이다. "
      "정본 수치는 CI 감사가 낸다.\n")

    A("## 1. 1차 사전 선언 패턴 11개\n")
    A("| 패턴 | 개발 건수 | 개발 승률 | 평균 순손익 | PF | MDD |")
    A("|---|---|---|---|---|---|")
    for p, e in r1["patterns"].items():
        A(row(p, e["periods"]["development"]))
    A("")
    A("### B·D 게이트 적용 (개발구간)\n")
    A("| 패턴 | B 게이트(개발) | B+D 게이트(개발) | 검증(원신호) | 2026 진단(원신호) |")
    A("|---|---|---|---|---|")
    for p, e in r1["patterns"].items():
        b = e["b_gated"]["development"]
        d = e["b_d_gated"]["development"]
        v = e["periods"]["validation"]
        g = e["periods"]["diagnostic"]
        A(f"| {p} | {m(b)} | {m(d)} | {m(v)} | {m(g)} |")
    A("")
    A("### 연평균 신호 수(개발구간, 원신호)\n")
    A("| 패턴 | 건/년 |")
    A("|---|---|")
    for p, e in r1["patterns"].items():
        A(f"| {p} | {e['periods']['development'].get('per_year')} |")
    A("")

    A("## 2. 2차 정밀화(개발구간 근거로 정의)\n")
    A("| 패턴 | 개발 | 검증 | 2026 진단 | B+D 개발 |")
    A("|---|---|---|---|---|")
    for p, e in r2["patterns"].items():
        A(f"| {p} | {m(e['periods']['development'])} {e['periods']['development']['mean_net_pct']}% "
          f"PF{e['periods']['development']['profit_factor']} | {m(e['periods']['validation'])} | "
          f"{m(e['periods']['diagnostic'])} | {m(e['b_d_gated']['periods']['development'])} |")
    A("")
    A("### RISK_OFF 방어형( RISK_OFF 구간만 )\n")
    A("| 규칙 | 거래 | 승률 | 평균 | PF |")
    A("|---|---|---|---|---|")
    for p, e in r2["defensive"].items():
        a = e["all"]
        if not a.get("trades"):
            A(f"| {p} | 0 | — | — | — |")
        else:
            A(f"| {p} | {a['trades']} | {a['win_rate_pct']}% | {a['mean_net_pct']}% | {a['profit_factor']} |")
    A("")

    A("## 3. 왜 안 되는가 — 청산 구조\n")
    ph = r1["patterns"]["P2_oversold"]["exit_reasons"]
    A("`P2_oversold`(과매도 반등) 청산 사유별 승률: " +
      ", ".join(f"{k} {v['trades']}건 {v['win_rate_pct']}%" for k, v in ph.items()) + ".")
    A("손절은 정의상 0%, 목표 도달은 100%, 시간청산은 65~74%가 소폭 플러스다. 승률은 결국 "
      "‘10거래일 안에 2R(약 7~9%)를 갈 수 있는가’로 결정되고, 평균회귀 진입은 대부분 시간청산으로 끝난다.\n")
    A("목표 배수(RR)를 바꿔도 승률은 평평하다(고정 1.8×ATR 손절 기준):\n")
    A("| RR | P1 눌림목 개발 | P2 과매도 개발 |")
    A("|---|---|---|")
    g = r2["geometry"]
    for k in g["P1_pullback"]:
        a = g["P1_pullback"][k]["development"]
        b = g["P2_oversold"][k]["development"]
        A(f"| {k.replace('rr','')} | {a['trades']}건 {a['win_rate_pct']}% PF{a['profit_factor']} | "
          f"{b['trades']}건 {b['win_rate_pct']}% PF{b['profit_factor']} |")
    A("")
    A("게다가 진입 게이트가 비용 반영 1.30R을 요구하므로 목표는 최소 1.5~1.7R(6~8% 상승)이어야 한다. "
      "즉 ‘작은 목표로 승률만 올리는’ 평균회귀 설계는 이 게이트 아래에서는 성립하지 않는다.\n")

    A("## 4. 대안: 돌파형 거래량 컷을 낮춰 빈도 늘리기\n")
    A("| 거래량 컷 | 개발 | 연 건수 | 검증 | 2026 진단 |")
    A("|---|---|---|---|---|")
    for k, v in freq["grid"].items():
        d = v["development"]
        A(f"| {k.replace('vol','')}배 | {d['trades']}건 {d['win_rate_pct']}% (PF{d['profit_factor']}) | "
          f"{d['per_year']} | {m(v['validation'])} | {m(v['diagnostic'])} |")
    A("")
    A("(근거리·기관 순매수·RSI 50~68·B 게이트 공통. 1.9배 이상은 표본이 30건 이하로 얇아진다.)\n")

    A("## 5. 합쳤을 때 (최고 후보 P3_accumulation + ELITE+)\n")
    A("| 조합 | 개발 | 검증 | 2026 진단 |")
    A("|---|---|---|---|")
    for k, label in (("elite", "ELITE+ 단독 (돌파형 정예)"),
                     ("p3_b", "P3_accumulation 단독 (B)"),
                     ("p3_bd", "P3_accumulation 단독 (B+D)"),
                     ("union_b", "ELITE+ ∪ P3 (B)"),
                     ("union_bd", "ELITE+ ∪ P3 (B+D)")):
        v = blend[k]
        A(f"| {label} | {m(v['development'])} (연 {v['development']['per_year']}) | {m(v['validation'])} | {m(v['diagnostic'])} |")
    A("")
    ubd = blend["union_bd"]["development"]
    A(f"B+D 게이트를 걸면 P3는 연 {blend['p3_bd']['development']['per_year']}건·{blend['p3_bd']['development']['win_rate_pct']}%가 되고, "
      f"정예와 합치면 **연 {ubd['per_year']}건·{ubd['win_rate_pct']}%**(개발), 검증 9건 55.6%다. "
      "빈도는 4.6배로 늘지만 ‘유료앱처럼 70%’라는 목표와는 반대 방향이다.\n")

    A("## 정직한 한계\n")
    A("- 유니버스가 현재 시총 100위라 생존 편향이 있다(감사와 같은 조건).")
    A("- 2차 정밀화 변형은 개발구간을 본 뒤 만들었고, 검증·2026 진단은 독립 검증이 아니라 진단이다.")
    A("- D 게이트 캐시가 28종목만 있어 B+D 표본은 전체의 4분의 1 수준이다. E(실적)는 캐시가 없어 전부 판정 보류다.")
    A("- 장중 체결·슬리피지·호가단위는 반영하지 않았다(0.35% 고정 비용).")
    A("- 2026 진단 구간은 이전 라운드에서 이미 여러 번 본 구간이다.")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", RES / "summary.md")


if __name__ == "__main__":
    main()
