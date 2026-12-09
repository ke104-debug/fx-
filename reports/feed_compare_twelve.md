# 検証データ (Dukascopy) と本番データ (Twelve Data) のずれ

作成 2026-12-09 17:06 UTC。重なる期間 2026-10-30 15:15 〜 2026-11-24 23:45 (UTC)

両方にある15分足 1663本 (Dukascopy 1663本・Yahoo 2435本)
- Open: 差 (Twelve Data − Dukascopy) 平均 +0.54pips・絶対値の中央 1.04・95% 4.00・最大 22.7pips
- High: 差 (Twelve Data − Dukascopy) 平均 +0.49pips・絶対値の中央 0.50・95% 2.51・最大 16.9pips
- Low: 差 (Twelve Data − Dukascopy) 平均 +0.81pips・絶対値の中央 0.85・95% 2.93・最大 34.8pips
- Close: 差 (Twelve Data − Dukascopy) 平均 +0.72pips・絶対値の中央 0.98・95% 3.91・最大 11.2pips

ATR (15分足) の比 Twelve Data/Dukascopy: 中央 0.97・10%点 0.91・90%点 1.05

| 作戦 | 両方に合図 | Dukascopy だけ | Twelve Data だけ | 一致率 |
|---|---|---|---|---|
| TL | 16 | 14 | 17 | 34% |
| TLB | 17 | 16 | 17 | 34% |
| MC | 35 | 18 | 25 | 45% |
| MC4 | 14 | 22 | 24 | 23% |
