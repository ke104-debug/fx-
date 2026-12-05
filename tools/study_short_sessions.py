"""仮説2: 短い足は市場が開く時間に絞る (2026-12-05)。時間帯は事前に決めた現地時刻 (夏時間を考える):
  東京 9:00-11:00 (日本時間) / ロンドン 7:00-10:00 (ロンドン時間) / ニューヨーク 8:00-11:00 (NY時間。8:30 の指標・9:30 の株の始まり)
その時間に確定した 5分足/1分足の転換ラインで入る。損切り・追いかけはその足の ATR、2Rで建値、最長 HOLD 時間。決済は1分足。
比べる: 同じ時間帯・同じ流れ・同じ回数で適当に入る (5回)。
使い方: python tools/study_short_sessions.py <作業フォルダ> <5min|1min> <持つ時間> <手数料 pips 往復>"""
import sys, pickle
import numpy as np, pandas as pd

sys.path.insert(0, "tools")
from study_mtf_state_walk import walk  # noqa: E402

S, TF = sys.argv[1], sys.argv[2]
HOLD_H = float(sys.argv[3]) if len(sys.argv) > 3 else 4
COST = float(sys.argv[4]) / 100 if len(sys.argv) > 4 else 0.004
DELAY = int(sys.argv[5]) if len(sys.argv) > 5 else 0      # 合図から入るまでの遅れ (分)。手動の通知なら数分かかる
res = pickle.load(open(S + "/mtf.pkl", "rb"))
m, d = res["m1"], res[TF]
for _d in (m, d):
    _d.index = _d.index.as_unit("ns")
O, H, L, C = (m[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close"))
TM = m.index.asi8
NS = 60_000_000_000
BAR = int(pd.Timedelta(TF).total_seconds() // 60) * NS
close_t = d.index + pd.Timedelta(TF)        # 足が確定した時刻
atr = d.atr.values; tT = d.index.asi8
sig = d.sig.values; trd = d.trend.values


def local_h(tz):
    x = close_t.tz_convert(tz)
    return (x.hour + x.minute / 60).values


WIN = {"東京 9-11時": ("Asia/Tokyo", 9, 11), "ロンドン 7-10時": ("Europe/London", 7, 10), "NY 8-11時": ("America/New_York", 8, 11)}
wk = close_t.tz_convert("Asia/Tokyo").weekday.values


def sim(idx, sides):
    busy = 0; out = []
    for i, s in zip(idx, sides):
        T = tT[i] + BAR + DELAY * NS
        if T < busy or not atr[i] > 0:
            continue
        i0 = int(np.searchsorted(TM, T, "left"))
        if i0 >= len(O) or TM[i0] - T > 10 * NS:
            continue
        e = O[i0]; r = atr[i]
        k, x = walk(O, H, L, C, TM, i0, int(s), e, r, 4 * r, 2.0, int(HOLD_H * 3600e9))
        busy = TM[k]
        out.append((pd.Timestamp(T, tz="UTC"), s * (x - e) / r - COST / r, r * 100))
    t = pd.DataFrame(out, columns=["time", "R", "risk_pips"])
    t["y"] = t.time.dt.year
    return t


def stat(t):
    y = t.y
    return t.R.mean(), t.R[y <= 2015].mean(), t.R[y >= 2016].mean(), t.R[y >= 2022].mean()


print(f"{TF} 最長{HOLD_H:g}時間・手数料+滑り 往復{COST * 100:.1f}pips・遅れ{DELAY}分")
allwin = np.zeros(len(d), bool); lnwin = np.zeros(len(d), bool)
for name, (tz, a, b) in list(WIN.items()) + [("3つ合わせて", (None, 0, 0)), ("ロンドン+NY", ("LN", 0, 0))]:
    if tz is None:
        act = allwin
    elif tz == "LN":
        act = lnwin
    else:
        h = local_h(tz); act = (h > a) & (h <= b) & (wk < 5)
        allwin |= act
        if not name.startswith("東京"):
            lnwin |= act
    idx = np.where((sig != 0) & act)[0]
    t = sim(idx, sig[idx])
    yrs = t.y.nunique(); days = yrs * 250
    m_, b_, c_, r_ = stat(t)
    yr = t.groupby("y").R.mean()
    rng = np.random.default_rng(3)
    pool = np.where((trd != 0) & act)[0]
    rs = [stat(sim(np.sort(ri), trd[np.sort(ri)])) for ri in (rng.choice(pool, size=len(idx), replace=False) for _ in range(5))]
    rb = np.mean([x[1] for x in rs]); rc = np.mean([x[2] for x in rs]); rm = np.mean([x[0] for x in rs])
    print(f"{name:14s} 1日{len(t) / days:4.1f}回 {m_:+.3f}R 作る {b_:+.3f} 確かめ {c_:+.3f} 2022- {r_:+.3f} プラス年 {(yr > 0).sum()}/{len(yr)} "
          f"損切り {t.risk_pips.median():.1f}pips 1日のR {t.R.sum() / days:+.3f} | 適当に入る(5回平均) {rm:+.3f} 作る {rb:+.3f} 確かめ {rc:+.3f}")
    t.to_pickle(f"{S}/sess_{TF}_{name[:2]}_{HOLD_H:g}_{COST * 100:.1f}.pkl")
