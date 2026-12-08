"""見逃しの反省 (2026-12-03 利用者の指示: 『毎日、なぜ通知を送れなかったか。どの要素でチャンスと出せていたか』)。
夜の復習 (日本時間 2時台) から呼ぶ。AI を使わない (費用なし)・通知の決まりは変えない (記録と朝の報告に載せるだけ)。

1. 前日の取引時間 (10時〜翌1時) の15分足から、後から見て一番大きく取れた上げ・下げを1つずつ探す (3ATR かつ 20pips 以上だけ)
2. その動きについて
   - システムの合図: 送った・見送った (理由)・出なかった
   - 流れ×タイミング (組織A・B) が出なかった理由: 3日の流れが逆 / 半日の流れが逆 / 流れはそろったが転換ラインを抜けなかった / 時間外
   - 要素 (移動平均・MACD・RSI・一目均衡表・ピボット など9つ) のうち、動きの始まりで何個がその向きだったか
   - 候補の入り方 (23年で検証済みのもの) のうち、動きの最初の3分の1までに合図が出たもの と、入っていたら何Rだったか
3. journal/missed.csv に1動き1行。週次で「どの候補が見逃しをよく拾うか」を数え、23年の成績と合わせて改善の材料にする
候補の23年の成績は 2026-12-03 に1分足 2004-2026 で検証 (損切り 1ATR・1R で建値 (組織A・B は 2R)・4ATR で追いかけ・往復0.2pips・10時〜翌1時)。
後から見て大きかった動きだけを見るので、ここで拾えた回数が多くても、それだけで良い作戦とは言えない (23年の平均で判断する)"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOG = os.path.join(ROOT, "journal", "missed.csv")
COLS = ["date", "side", "start_jst", "end_jst", "p0", "p1", "pips", "atr_x", "signals", "tl_reason", "factors", "candidates", "recorded_utc"]

F9 = {"移動平均20本の上/下": "移動平均20", "移動平均50/200本の並び": "移動平均50/200", "4時間足 移動平均20/50": "4時間足の移動平均",
      "日足相当 20日平均の向き": "20日平均の向き", "MACDヒストグラム (1時間)": "MACD", "RSI 勢い (55超/45未満)": "RSI",
      "一目 雲の上/下": "一目 雲", "一目 転換線/基準線": "一目 転換線>基準線", "前日のピボットの上/下": "ピボット"}

# 候補の入り方: 名前 → (足, 23年の平均R, 作る / 確かめ, 今の扱い)
CAND = {
    "流れ×タイミング 組織A": ("15m", 0.184, "+0.153 / +0.218", "通知中"),
    "流れ×タイミング 組織B": ("15m", 0.181, "+0.151 / +0.214", "通知中"),
    "もみ合い放れ 組織D (ADX弱 × 上の足の向き × 放れ)": ("15m", 0.121, "+0.068 / +0.178", "通知中 (12/04〜)"),
    "1時間足 9要素のうち7つ以上がそろった": ("1h", 0.099, "+0.085 / +0.115", "未採用"),
    "1時間足 一目の環境 × 15分足 転換線が基準線を上抜け": ("15m", 0.112, "+0.101 / +0.125", "未採用 (テクニカルの役割分け 2026-12-03)"),
    "15分足 9要素すべてそろった": ("15m", 0.073, "+0.042 / +0.109", "未採用"),
    "15分足 一目 (雲の上+転換線>基準線)・20日の向き": ("15m", 0.065, "+0.041 / +0.093", "未採用"),
    "前日の高値・安値抜け (研究室の作戦・旧組織2)": ("15m", 0.061, "+0.068 / +0.054", "記録だけ"),
    "流れ×タイミング 3日の流れと逆向き": ("15m", 0.016, "-0.010 / +0.048", "否定 (検証済み)"),
}


def _cross(sc: np.ndarray, th: int) -> np.ndarray:
    prev = np.r_[0, sc[:-1]]
    return np.where((sc >= th) & (prev < th), 1, np.where((sc <= -th) & (prev > -th), -1, 0))


def candidate_signals(d15: pd.DataFrame, h1: pd.DataFrame) -> dict:
    """候補ごとの合図の列 (各足の確定時点までのデータだけ)。戻り値: 名前 → (足の表, 合図)"""
    from . import flowtiming as ft, org2plus, ta_study as ta
    out = {}
    for key, big, mid in (("流れ×タイミング 組織A", 3.0, .5), ("流れ×タイミング 組織B", 5.0, 1.0)):
        out[key] = (d15, ft.trendline_signal(d15, big=big, mid=mid))
    i1 = ta.indicators(h1[["Open", "High", "Low", "Close"]])[list(F9)]
    out["1時間足 9要素のうち7つ以上がそろった"] = (h1, _cross(i1.sum(1).values, 7))
    i15 = ta.indicators(d15[["Open", "High", "Low", "Close"]])[list(F9)]
    out["15分足 9要素すべてそろった"] = (d15, _cross(i15.sum(1).values, 9))
    up = (i15["一目 雲の上/下"] == 1) & (i15["一目 転換線/基準線"] == 1)
    dn = (i15["一目 雲の上/下"] == -1) & (i15["一目 転換線/基準線"] == -1)
    big = i15["日足相当 20日平均の向き"].values
    u, w = up.values, dn.values
    out["15分足 一目 (雲の上+転換線>基準線)・20日の向き"] = (d15, np.where(u & ~np.r_[False, u[:-1]] & (big == 1), 1,
                                                       np.where(w & ~np.r_[False, w[:-1]] & (big == -1), -1, 0)))
    out["前日の高値・安値抜け (研究室の作戦・旧組織2)"] = (d15, org2plus._org2(d15))
    try:
        from . import breakout_live
        out["もみ合い放れ 組織D (ADX弱 × 上の足の向き × 放れ)"] = (d15, breakout_live.signals(d15)["D1"])
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("missed:D1", _qe)
    out["1時間足 一目の環境 × 15分足 転換線が基準線を上抜け"] = (d15, ichi_cross(d15, h1))
    s = ft.trendline_signal(d15, big=.5, mid=.5)
    upb, _ = ft.flows(d15, 3.0, .5)
    out["流れ×タイミング 3日の流れと逆向き"] = (d15, np.where((s != 0) & (s != np.where(upb, 1, -1)), s, 0))
    return out, i1


def _ichi(h):
    tk = (h.High.rolling(9).max() + h.Low.rolling(9).min()) / 2
    kj = (h.High.rolling(26).max() + h.Low.rolling(26).min()) / 2
    sa = ((tk + kj) / 2).shift(26)
    sb = ((h.High.rolling(52).max() + h.Low.rolling(52).min()) / 2).shift(26)
    return tk, kj, np.maximum(sa, sb), np.minimum(sa, sb)


def ichi_cross(d15: pd.DataFrame, h1: pd.DataFrame) -> np.ndarray:
    """環境 = 確定した1時間足で 雲の上 かつ 転換線>基準線 (売りは逆)、タイミング = 15分足の転換線が基準線を同じ向きに抜けた足。
    23年 (2004-2026): 4659回 +0.112R (作る +0.101 / 確かめ +0.125・18/23年プラス・同じ環境ででたらめに入るより +0.067R)"""
    tk1, kj1, top1, bot1 = _ichi(h1)
    c1 = h1.Close
    env = pd.Series(np.where((c1 > top1) & (tk1 > kj1), 1, np.where((c1 < bot1) & (tk1 < kj1), -1, 0)), index=h1.index + pd.Timedelta(hours=1))
    ev = env.reindex(d15.index + pd.Timedelta(minutes=15), method="ffill").fillna(0).values
    tk, kj, _, _ = _ichi(d15)
    x = np.sign((tk - kj).values)
    px = np.r_[0, x[:-1]]
    cr = np.where((x == 1) & (px <= 0), 1, np.where((x == -1) & (px >= 0), -1, 0))
    return np.where((cr != 0) & (cr == ev), cr, 0)


def moves(d15: pd.DataFrame, t0, t1) -> list[dict]:
    """後から見て一番大きく取れた上げ・下げ (安値 → その後の高値 / 高値 → その後の安値)"""
    w = d15[(d15.index >= t0) & (d15.index < t1)]
    if len(w) < 8:
        return []
    atr = float(d15.atr[d15.index < t1].tail(96).median())
    H, L, T = w.High.values, w.Low.values, w.index
    res = []
    for s in (1, -1):
        best, bi, bj, ext, ei = 0.0, 0, 0, (L[0] if s == 1 else H[0]), 0
        for j in range(len(w)):
            if (s == 1 and L[j] < ext) or (s == -1 and H[j] > ext):
                ext, ei = (L[j] if s == 1 else H[j]), j
            mv = (H[j] - ext) if s == 1 else (ext - L[j])
            if mv > best:
                best, bi, bj = mv, ei, j
        pips = best * 100
        if pips >= 20 and best >= 3 * atr:
            res.append({"side": s, "i": bi, "j": bj, "t_start": T[bi], "t_end": T[bj], "pips": round(pips, 1), "atr_x": round(best / atr, 1),
                        "p0": float(L[bi] if s == 1 else H[bi]), "p1": float(H[bj] if s == 1 else L[bj])})
    return res


def _tl_reason(d15, s, ts, te) -> str:
    from . import flowtiming as ft
    seg = (d15.index >= ts) & (d15.index <= ts + max((te - ts) / 3, pd.Timedelta(hours=1)))
    jh = (d15.index[seg] + pd.Timedelta(hours=9)).hour
    act = ((jh >= 10) | (jh < 1))
    up, up4 = ft.flows(d15, 3.0, .5)
    big, mid = np.where(up, 1, -1)[seg], np.where(up4, 1, -1)[seg]
    sig = ft.trendline_signal(d15, big=3.0, mid=.5)[seg]
    if (sig == s).any():
        return "合図は出ていた" if act[sig == s].any() else "合図は出たが通知の時間外 (10時〜翌1時の外)"
    if (big != s).all():
        return f"3日の流れが{'下' if s == 1 else '上'}なので{'買い' if s == 1 else '売り'}の合図は出さない作り (23年で逆向きは平均ほぼ0R)"
    if ((big == s) & (mid != s)).all():
        return "3日の流れは同じ向きだが、半日の流れが逆でそろわなかった"
    return "流れはそろったが、押し目 (戻り) の転換ラインを15分足で抜けなかった"


def review(d15: pd.DataFrame, t0, t1, day: str, now=None) -> list[dict]:
    from . import million as mi
    now = now or pd.Timestamp.now(tz="UTC")
    h1 = d15[["Open", "High", "Low", "Close"]].resample("1h", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    from . import explore as ex
    h1 = ex.bars(tf=None, src=h1)
    h1 = h1[h1.atr > 0]
    cands, i1 = candidate_signals(d15, h1)
    try:
        sg = pd.read_csv(os.path.join(ROOT, "journal", "signals.csv"), dtype=str)
        sg["t"] = pd.to_datetime(sg.time_utc, utc=True)
    except Exception:
        sg = pd.DataFrame(columns=["t"])
    rows = []
    for m in moves(d15, t0, t1):
        s, ts, te = m["side"], m["t_start"], m["t_end"]
        early = ts + max((te - ts) / 3, pd.Timedelta(hours=1))
        # システムの合図
        g = sg[(sg.t >= ts - pd.Timedelta(hours=1)) & (sg.t <= te)] if len(sg) else sg
        sigs = [f"{(r.t + pd.Timedelta(hours=9)):%H:%M} {r.key} {'買い' if str(r.side) == '1' else '売り'} "
                f"{'送った' if r.sent == 'True' else str(r.verdict)}" for r in g.itertuples()]
        # 要素 (動きの始まりの直後に確定した1時間足)
        k = i1.index.searchsorted(ts - pd.Timedelta(minutes=30), side="right") - 1   # 動きの始まりの前後30分以内に確定した1時間足
        k = min(max(k, 0), len(i1) - 1)
        row = i1.iloc[k]
        agree = [F9[c] for c in F9 if row[c] == s]
        # 候補
        hit = []
        for name, (dd, sig) in cands.items():
            bar = pd.Series(dd.index[1:] - dd.index[:-1]).mode().iat[0]
            tt = dd.index + bar                                   # 足の確定 = 合図が分かる時刻
            ok = np.where((tt >= ts - pd.Timedelta(hours=1)) & (tt <= early) & (sig == s))[0]
            if not len(ok):
                continue
            i0 = ok[0]
            one = np.zeros(len(dd), int); one[i0] = s
            t = mi.trades(dd, one, "X", sl=1.0, trail=4.0, be=2.0 if name.startswith(("流れ×タイミング 組織", "1時間足 一目の環境")) else 1.0, hold=96 if bar == pd.Timedelta(minutes=15) else 24)
            rv = float(t.R.iat[0]) if len(t) else 0.0
            r = (f"{rv:+.1f}R" if abs(rv) >= 0.05 else "+0.0R (建値で決済)") if len(t) and t.exit_time.iat[0] <= d15.index[-1] + bar else "決済前"
            hit.append(f"{name} ({(tt[i0] + pd.Timedelta(hours=9)):%H:%M}・入っていたら {r}・23年 {CAND[name][3]})")
        rows.append({"date": day, "side": s, "start_jst": f"{(ts + pd.Timedelta(hours=9)):%m/%d %H:%M}",
                     "end_jst": f"{(te + pd.Timedelta(hours=9)):%m/%d %H:%M}", "p0": round(m["p0"], 3), "p1": round(m["p1"], 3), "pips": m["pips"], "atr_x": m["atr_x"],
                     "signals": " / ".join(sigs) or "なし", "tl_reason": _tl_reason(d15, s, ts, te),
                     "factors": f"{len(agree)}/9: " + "・".join(agree), "candidates": " | ".join(hit) or "なし",
                     "recorded_utc": f"{now:%Y-%m-%d %H:%M}"})
    return rows


def lines(rows: list[dict], short=False) -> list[str]:
    L = []
    for r in rows:
        w = "買い" if r["side"] == 1 else "売り"
        try:
            mv = f"{float(r['p0']):.2f}→{float(r['p1']):.2f} "
        except (KeyError, TypeError, ValueError):
            mv = ""
        L.append(f"{'📈' if r['side'] == 1 else '📉'} {w}の場面 {r['start_jst'][-5:]}〜{r['end_jst'][-5:]} {mv}({float(r['pips']):.0f}pips)")
        sg = str(r["signals"])
        if "送った" in sg:
            why = "合図を送った"
        elif r["tl_reason"] == "合図は出ていた" and "見送り(動いた後)" in sg:
            why = "合図は出たが見送り (足の確定から逆向きに0.5ATR以上動いた後。23年の確かめの期間で -0.29R のため止めている)"
        elif r["tl_reason"] == "合図は出ていた" and "関門" in sg:
            why = "合図は出たが関門で止めた"
        else:
            why = r["tl_reason"]
        L.append(f"　合図: {why}")
        fac = str(r["factors"])
        cs = [c for c in str(r["candidates"]).split(" | ") if c and c != "なし"]
        got = " / ".join(c.split(" (")[0] + " " + c.split("入っていたら ")[1].split("・")[0].split(" (")[0] for c in cs) or "なし (検証済みの入り方では取れない動き)"
        if short:
            L.append(f"　要素 {fac.split(':')[0]} が{w}向き・拾えた入り方: {got}")
        else:
            L.append(f"　始まりの時の要素 {fac[:80]}")
            L.append(f"　拾えた入り方: {got}")
            if sg != "なし":
                L.append(f"　記録の合図: {sg[:90]}")
    return L


def run(now=None) -> list[str]:
    from . import explore as ex, live_tl, nightly
    t0, t1, day = nightly.window(now)
    old = pd.read_csv(LOG, dtype=str) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)
    raw = live_tl._bars15()
    if raw is None or len(raw) < 2500:
        return ["見逃しの反省: 15分足を取れず"]
    d15 = ex.bars(tf=None, src=raw.copy())
    d15 = d15[d15.atr > 0]
    rows = review(d15, t0, t1, day, now)
    if not rows:
        return [f"見逃しの反省 ({day}): 3ATR・20pips 以上の動きなし"]
    if day not in set(old.date.astype(str)):
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        pd.concat([old, pd.DataFrame(rows)[COLS]], ignore_index=True).to_csv(LOG, index=False)
    return [f"見逃しの反省 ({day})"] + lines(rows)


def morning(day: str | None = None) -> list[str]:
    """朝の報告用 (前日の分)"""
    if not os.path.exists(LOG):
        return []
    x = pd.read_csv(LOG, dtype=str)
    if day:
        x = x[x.date == day]
    else:
        x = x[x.date == x.date.max()]
    rows = [dict(r, side=int(r["side"]), pips=float(r["pips"])) for r in x.to_dict("records")]
    return lines(rows, short=True)


def weekly(days=28) -> list[str]:
    """週次: 見逃した動きを、どの入り方が何回拾ったか (23年の平均と並べる)"""
    if not os.path.exists(LOG):
        return []
    x = pd.read_csv(LOG, dtype=str)
    x = x[pd.to_datetime(x.date) >= pd.Timestamp.now() - pd.Timedelta(days=days)]
    if not len(x):
        return []
    L = [f"見逃しの反省 (直近{days}日・{len(x)}回の大きな動き)"]
    for name, (_, r23, bc, st) in CAND.items():
        c = x.candidates.fillna("").str.contains(name, regex=False)
        rr = x.candidates[c].str.extract(re_name(name))[0].astype(float)      # 建値の決済 (±0R) は数に入らない
        L.append(f"- {name}: {int(c.sum())}回拾えた" + (f" (入っていたら平均 {rr.mean():+.1f}R)" if len(rr.dropna()) else "")
                 + (f" / 23年 {r23:+.3f}R ({bc})" if r23 is not None else "") + f" / {st}")
    why = x.tl_reason.value_counts().head(4)
    L.append("流れ×タイミングが出なかった理由: " + " / ".join(f"{k[:30]} {v}回" for k, v in why.items()))
    return L


def re_name(name: str) -> str:
    import re
    return re.escape(name) + r" \([^)]*入っていたら ([+-]?\d+\.\d)R"


if __name__ == "__main__":
    for l in run():
        print(l)
