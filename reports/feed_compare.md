# 検証データ (Dukascopy) と本番データ (Yahoo) のずれ

作成 2026-12-09 17:06 UTC。重なる期間 2026-09-28 23:00 〜 2026-11-24 23:45 (UTC)

両方にある15分足 3868本 (Dukascopy 3935本・Yahoo 3870本)
- Open: 差 (Yahoo − Dukascopy) 平均 -0.42pips・絶対値の中央 0.50・95% 1.00・最大 5.6pips
- High: 差 (Yahoo − Dukascopy) 平均 +0.14pips・絶対値の中央 0.10・95% 0.46・最大 10.3pips
- Low: 差 (Yahoo − Dukascopy) 平均 -0.64pips・絶対値の中央 0.60・95% 1.30・最大 8.7pips
- Close: 差 (Yahoo − Dukascopy) 平均 -0.34pips・絶対値の中央 0.40・95% 0.90・最大 6.1pips

ATR (15分足) の比 Yahoo/Dukascopy: 中央 1.08・10%点 1.05・90%点 1.18

| 作戦 | 両方に合図 | Dukascopy だけ | Yahoo だけ | 一致率 |
|---|---|---|---|---|
| TL | 47 | 23 | 19 | 53% |
| TLB | 48 | 25 | 21 | 51% |
| MC | 99 | 23 | 28 | 66% |
| MC4 | 64 | 18 | 19 | 63% |
