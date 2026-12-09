# 検証データ (Dukascopy) と本番データ (Yahoo) のずれ

作成 2026-12-09 15:11 UTC。重なる期間 2026-09-16 23:00 〜 2026-11-24 23:45 (UTC)

両方にある15分足 4620本 (Dukascopy 4703本・Yahoo 4624本)
- Open: 差 (Yahoo − Dukascopy) 平均 -0.43pips・絶対値の中央 0.50・95% 1.00・最大 6.1pips
- High: 差 (Yahoo − Dukascopy) 平均 +0.15pips・絶対値の中央 0.10・95% 0.50・最大 10.3pips
- Low: 差 (Yahoo − Dukascopy) 平均 -0.64pips・絶対値の中央 0.60・95% 1.30・最大 8.7pips
- Close: 差 (Yahoo − Dukascopy) 平均 -0.34pips・絶対値の中央 0.40・95% 0.90・最大 6.1pips

ATR (15分足) の比 Yahoo/Dukascopy: 中央 1.08・10%点 1.05・90%点 1.17

| 作戦 | 両方に合図 | Dukascopy だけ | Yahoo だけ | 一致率 |
|---|---|---|---|---|
| TL | 55 | 29 | 24 | 51% |
| TLB | 56 | 31 | 30 | 48% |
| MC | 115 | 23 | 31 | 68% |
| MC4 | 64 | 37 | 19 | 53% |
