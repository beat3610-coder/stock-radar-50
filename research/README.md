# 신규 매수 패턴 발굴 (연구 전용)

기존 코스피 정예 매수(`ELITE-S+UPC`, 돌파형)는 개발 승률 70%대지만 연 2~3건만 나온다.
이 디렉터리는 **돌파형과 겹치지 않는 다른 진입 계열**(상승추세 눌림목, 과매도 반등,
수급 선취매)이 같은 실행 규칙에서 65~70%를 낼 수 있는지 확인한 기록이다.

## 결과 요약

- 사전 선언 11개 + 정밀화 7개, 총 18개 변형 중 **65%를 넘은 것은 없다** (개발 승률 37~50%).
- 가장 나은 것은 `P3_accumulation` + B+D 게이트: 개발 100건 54.0%, 검증 4건 25.0%, 2026 진단 0건.
- 이유는 청산 구조다. 1.30R 진입 게이트가 목표를 최소 1.5~1.7R로 강제하는데, 평균회귀 진입은
  10거래일 안에 그만큼 가지 못하고 시간청산(승률 65~74%)으로 끝난다. 손절은 0%다.
- 대안: 기존 돌파형의 거래량 컷을 1.7~1.8배로 낮추면 1.8배 30건 73.3%(연 3.05건),
  1.7배 37건 64.9%(연 3.76건)로 빈도를 조금 늘릴 수 있다.

자세한 표는 [summary.md](summary.md).

## 재현

```bash
# 1) 가격·수급·시장지수 패널 (KOSPI 시총 100위)
python research/prep_data.py            # -> research/panel.pkl

# 2) 1차 사전 선언 패턴 11개
python research/kospi_new_patterns.py   # -> research/results.json

# 3) 2차 정밀화 7개 + 방어형 + RR 민감도
python research/refine_patterns.py      # -> research/refined.json

# 4) 돌파형 거래량 컷 빈도 곡선 / 정예와 합쳤을 때
python research/breakout_frequency.py   # -> research/breakout_frequency.json
python research/blend.py                # -> research/blend.json

# 5) 표 생성
python research/build_summary.py        # -> research/summary.md
```

- D(공시) 게이트는 2015년부터 캐시가 있는 종목만 판정한다. 캐시 경로는
  `STOCK_RADAR_DISCLOSURE_CACHE` 환경변수로 지정한다(없으면 D는 전부 거절).
- E(실적)는 OpenDART 캐시가 없으면 전부 `ABSTAIN`이라 B+D+E는 B+D와 같다. 앱 화면의
  `OpenDART 키가 없어 판정 보류`와 같은 상태다.

## 테스트

```bash
python -m pytest tests/test_kospi_new_patterns.py -q
```

패턴 정의(상승추세 조정에서만 신호), 다음날 시가 진입·ATR 손절·2R 목표, 시가 갭 2.5% 거절,
구간 경계, 같은 종목 중복 방지를 검증한다.

## 주의

- 유니버스는 현재 시총 100위 스냅샷이라 생존 편향이 있다(기존 감사와 같은 조건).
- 2차 정밀화 변형은 개발구간을 본 뒤 만들었다. 검증·2026 진단은 독립 검증이 아니라 진단이다.
- `main`의 정책 사다리·라이브 신호는 이 디렉터리에서 바뀌지 않는다. 연구 전용이며 병합 금지다.
