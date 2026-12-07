"""テクニカル分析の使い方の研究 (2026-12-05 利用者『テクニカル分析なども、分析の利用方法を研究させれば精度向上につながるかも』)。
週末の研究所 (weekend_lab.py) から呼ぶ。通知・売買の決まりは変えない (研究と記録だけ)。

やること: 今ある作戦 (組織A・C・E など) の合図が出た瞬間に、テクニカル指標がどの状態だったかで取引を分け、
『その状態の時だけ入る』『その状態の時は入らない』という使い方 (絞り込み) が効くかを 23年で確かめる。
- 指標の値は、合図の足が閉じた時点までの値だけを使う (入るのは次の足の始値)。一目の雲は26本前の値を先に描く決まりどおり
- 向きをそろえる: 買いの RSI 70 と 売りの RSI 30 は同じ『合図の向きに行き過ぎ』として数える
- 効く使い方の目安: 作る期間・確かめる期間・2022年以降のすべてで、その作戦全体より +0.03R 以上良く、取引の15%以上を占める
  → 合図そのものに絞り込みをかけて計算し直す (後から取引を消すだけだと、空いた時間に入る取引が変わるため)
- 避ける場面の目安: 作る・確かめるの両方で全体より -0.05R 以上悪い
数百の分け方を試すので、偶然の当たりも混ざる (試した数を必ず書く)"""
import numpy as np
import pandas as pd

VER = 3


def _rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _adx(d, n=14):
    h, l, c = d.High, d.Low, d.Close
    up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * pd.Series(pdm, index=d.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    mdi = 100 * pd.Series(mdm, index=d.index).ewm(alpha=1 / n, adjust=False).mean() / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def features(d: pd.DataFrame) -> dict:
    """足ごとの指標 (向きをそろえる前の値)。どれもその足が閉じた時点までの値だけ"""
    c, h, l, o = d.Close, d.High, d.Low, d.Open
    pd_ = d.attrs.get("per_day", 96)
    f = {}
    f["rsi"] = _rsi(c).values
    m20, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb"] = ((c - (m20 - 2 * sd)) / (4 * sd)).values                     # 0 = 下の2σ、1 = 上の2σ
    f["adx"] = _adx(d).values
    f["atr_ratio"] = (d.atr / d.atr.rolling(20 * pd_, min_periods=pd_).median()).values
    f["ema200"] = np.sign(c - c.ewm(span=200).mean()).values
    f["ema20_dist"] = ((c - c.ewm(span=20).mean()) / d.atr).values
    f["slope1d"] = np.sign(c.ewm(span=pd_).mean().diff(max(pd_ // 10, 1))).values
    f["up20d"] = np.where(d.up.values, 1, -1)
    tk = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kj = (h.rolling(26).max() + l.rolling(26).min()) / 2
    sa = ((tk + kj) / 2).shift(26)
    sb = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    top, bot = np.maximum(sa, sb), np.minimum(sa, sb)
    f["cloud"] = np.where(c > top, 1, np.where(c < bot, -1, 0)).astype(float)
    f["cloud"][np.isnan(sb.values)] = np.nan
    mh = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    f["macd_h"] = np.sign(mh - mh.ewm(span=9).mean()).values
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    f["stoch"] = (100 * (c - lo14) / (hi14 - lo14).replace(0, np.nan)).values
    f["candle"] = np.sign(c - o).values
    f["c"] = c.values
    jst = d.index + pd.Timedelta(hours=9)
    bar = d.index[1] - d.index[0]
    # 今日 (日本時間7時から) の値幅が、ふだんの1日の値幅のどれくらいか
    day = (jst - pd.Timedelta(hours=7)).normalize()
    rng = (h.groupby(day).cummax() - l.groupby(day).cummin())
    dr = (h.groupby(day).max() - l.groupby(day).min())
    usual = dr.rolling(20).mean().shift(1)
    f["day_used"] = (rng / usual.reindex(day).values).values
    f["jst_h"] = ((d.index + bar) + pd.Timedelta(hours=9)).hour.values
    f["wd"] = jst.weekday.values
    try:
        from .weekend_lab import gotobi_days, month_end_days
        days = pd.DatetimeIndex(jst.normalize().unique()).tz_localize(None)
        gb, me = gotobi_days(days), month_end_days(days)
        jd = jst.normalize().tz_localize(None)
        f["gotobi"] = np.asarray(jd.isin(list(gb)), int)
        f["month_end"] = np.asarray(jd.isin(list(me)), int)
    except Exception:
        pass
    return f


def buckets(f: dict, i: np.ndarray, side: np.ndarray) -> dict:
    """取引ごとに、各指標の状態の名前を返す (向きをそろえる)"""
    s = side.astype(float)
    g = lambda k: f[k][i]
    al = lambda k: g(k) * s                                                # 合図の向きと同じなら +
    rsi = np.where(s > 0, g("rsi"), 100 - g("rsi"))
    bb = np.where(s > 0, g("bb"), 1 - g("bb"))
    st = np.where(s > 0, g("stoch"), 100 - g("stoch"))
    cut = lambda x, edges, names: np.select([x < e for e in edges] + [~np.isnan(x)], names, default="?")
    out = {
        "RSI (合図の向きに)": cut(rsi, [30, 50, 70], ["30未満 (逆に行き過ぎ)", "30-50", "50-70", "70以上 (向きに行き過ぎ)"]),
        "ボリンジャー %b (合図の向きに)": cut(bb, [0, 0.5, 1], ["-2σの外", "-2σ〜中心", "中心〜+2σ", "+2σの外"]),
        "ストキャス (合図の向きに)": cut(st, [20, 50, 80], ["20未満", "20-50", "50-80", "80以上"]),
        "ADX (トレンドの強さ)": cut(g("adx"), [20, 30], ["20未満 (弱い)", "20-30", "30以上 (強い)"]),
        "値動きの大きさ (ATR/20日の中央)": cut(g("atr_ratio"), [0.8, 1.2], ["小さい (0.8未満)", "ふつう", "大きい (1.2以上)"]),
        "200本の平均線": np.where(al("ema200") > 0, "合図の向き", "逆"),
        "1日の平均線の傾き": np.where(al("slope1d") > 0, "合図の向き", "逆"),
        "20日の流れ": np.where(al("up20d") > 0, "合図の向き", "逆"),
        "20本の平均線からの離れ (ATR)": cut(al("ema20_dist"), [0, 1, 2], ["逆側 (押し目・戻り)", "0-1", "1-2", "2以上 (離れすぎ)"]),
        "一目の雲": np.where(np.isnan(g("cloud")), "?", np.where(al("cloud") > 0, "雲の向こう側 (合図の向き)", np.where(al("cloud") < 0, "雲の逆側", "雲の中"))),
        "MACD ヒストグラム": np.where(al("macd_h") > 0, "合図の向き", "逆"),
        "合図の足の色": np.where(al("candle") > 0, "合図の向き", "逆か同じ"),
        "今日の値幅 (ふだんの1日に対して)": cut(g("day_used"), [0.5, 1.0], ["半分未満", "半分〜1日分", "1日分を超えた"]),
        "時間帯 (日本時間)": np.select([(g("jst_h") >= 8) & (g("jst_h") < 15), (g("jst_h") >= 15) & (g("jst_h") < 21), (g("jst_h") >= 21)],
                                    ["8-15時 (東京)", "15-21時 (欧州)", "21-24時 (NY)"], "0-8時 (深夜・早朝)"),
        "曜日": np.array(["月", "火", "水", "木", "金", "土", "日"])[g("wd").astype(int)],
    }
    # 次の大台 (00) まで、合図の向きに何 pips あるか
    c = g("c")
    nxt = np.where(s > 0, np.ceil(c + 1e-9) - c, c - np.floor(c - 1e-9)) * 100
    out["合図の向きの次の大台(00)まで"] = cut(nxt, [10, 25], ["10pips未満", "10-25pips", "25pips以上"])
    if "gotobi" in f:
        out["五十日"] = np.where(g("gotobi") > 0, "五十日", "ちがう")
        out["月末"] = np.where(g("month_end") > 0, "月末", "ちがう")
    return out


def bases(cache: dict) -> dict:
    """調べる作戦 (名前 → (時間足, 合図, 決済))。今ある組織の入り方と同じ形"""
    from . import flowtiming as ft
    from .weekend_lab import _apply
    out = {}
    ex_tl = dict(sl=1.0, trail=4.0, be=2.0)
    if "15min" in cache:
        d, fams = cache["15min"]
        old = ft.PER_DAY; ft.PER_DAY = 96
        try:
            s = ft.trendline_signal(d, big=3.0, mid=0.5)
        finally:
            ft.PER_DAY = old
        out["組織A (15分足の転換ライン・流れ3日+半日)"] = ("15min", np.where(_apply(d, s, "運用時間 (日本時間10時〜翌1時)", "なし") != 0, s, 0), {**ex_tl, "hold": 96})
        out["組織C (15分足の MACD の0越え・流れの向き)"] = ("15min", _apply(d, np.asarray(fams["MACDの0越え"]), "運用時間 (日本時間10時〜翌1時)", "流れ3日+半日"), {**ex_tl, "hold": 96})
    if "5min" in cache:
        d, fams = cache["5min"]
        out["組織E (5分足の転換ライン・ロンドン+NYの始まり)"] = ("5min", _apply(d, np.asarray(fams["転換ライン3日+0.5日"]), "ロンドン+NYの始まり", "なし"), {**ex_tl, "hold": 48})
        if "始まりの30分の勢い" in fams:
            out["始まりの30分の勢い (5分足)"] = ("5min", np.asarray(fams["始まりの30分の勢い"]), dict(sl=1.5, trail=3.0, hold=10 ** 6))
    return out


def _st(r: pd.Series, y: pd.Series) -> tuple:
    return r.mean(), r[y <= 2015].mean(), r[y >= 2016].mean(), r[y >= 2022].mean()


def study(cache: dict, miss=None) -> pd.DataFrame:
    from . import zoo
    rows = []
    for name, (tf, sig, ex) in bases(cache).items():
        d, _ = cache[tf]
        t = zoo.trades(d, sig, ex, stack=False, miss=miss)
        if len(t) < 200:
            continue
        i = d.index.get_indexer(t.entry) - 1                                   # 合図の足 (入るのはその次の足)
        ok = i >= 0
        t, i = t[ok].reset_index(drop=True), i[ok]
        side = np.sign(np.asarray(sig)[i])
        f = features(d)
        bk = buckets(f, i, side)
        y = t.entry.dt.year
        aR, aB, aC, a22 = _st(t.R, y)
        rows.append({"ver": VER, "作戦": name, "指標": "(全体)", "状態": "", "回数": len(t), "割合": 1.0, "勝率": float((t.R > 0.05).mean()), "平均R": aR, "作る": aB, "確かめ": aC, "2022-": a22,
                     "差 作る": 0.0, "差 確かめ": 0.0, "差 2022-": 0.0, "t (確かめの差)": 0.0, "使い方": ""})
        for ind, lab in bk.items():
            for v in pd.unique(lab):
                if v == "?":
                    continue
                m = lab == v
                if m.sum() < 60:
                    continue
                r = t.R[m]; yy = y[m]
                R, B, C, R22 = _st(r, yy)
                cc, oc = t.R[m & (y >= 2016).values], t.R[~m & (y >= 2016).values]
                tt = (cc.mean() - oc.mean()) / np.sqrt(cc.var() / max(len(cc), 1) + oc.var() / max(len(oc), 1)) if len(cc) > 10 and len(oc) > 10 else 0
                use = ""
                if B - aB >= 0.03 and C - aC >= 0.03 and (R22 - a22) > 0 and m.mean() >= 0.15:
                    use = "効く (この時だけ入る)"
                elif B - aB <= -0.05 and C - aC <= -0.05:
                    use = "避ける (この時は入らない)"
                rows.append({"ver": VER, "作戦": name, "指標": ind, "状態": v, "回数": int(m.sum()), "割合": round(m.mean(), 3), "勝率": float((r > 0.05).mean()), "平均R": R, "作る": B, "確かめ": C,
                             "2022-": R22, "差 作る": B - aB, "差 確かめ": C - aC, "差 2022-": R22 - a22, "t (確かめの差)": tt, "使い方": use})
        # 効く・避ける の使い方を、合図そのものに絞り込みをかけて計算し直す (空いた時間に入る取引も変わる)
        fb = buckets(f, np.arange(len(d)), np.sign(np.nan_to_num(np.asarray(sig, float))) + (np.asarray(sig) == 0))
        for r_ in [x for x in rows if x["作戦"] == name and x["使い方"]]:
            lab = fb[r_["指標"]]
            keep = (lab == r_["状態"]) if r_["使い方"].startswith("効く") else (lab != r_["状態"])
            t2 = zoo.trades(d, np.where(keep, sig, 0), ex, stack=False, miss=miss)
            if len(t2) < 60:
                continue
            y2 = t2.entry.dt.year
            R, B, C, R22 = _st(t2.R, y2)
            days = y.nunique() * 250
            r_.update({"絞り込み後 平均R": R, "絞り込み後 作る": B, "絞り込み後 確かめ": C, "絞り込み後 2022-": R22,
                       "1日のR (前→後)": f"{t.R.sum() / days:+.3f}→{t2.R.sum() / days:+.3f}", "絞り込み後 回数": len(t2)})
    out = pd.DataFrame(rows)
    for k in out.columns:
        if out[k].dtype.kind == "f":
            out[k] = out[k].round(4)
    return out


def report_lines(r: pd.DataFrame) -> list[str]:
    if r is None or not len(r):
        return []
    r = r.copy(); r["使い方"] = r["使い方"].fillna("")          # CSV から読むと空が NaN になる
    n_tests = int((r["指標"] != "(全体)").sum())
    L = ["", f"## テクニカル分析の使い方 (今ある作戦の合図を、指標の状態で分けた {n_tests}通り。fxpred/ta_usage.py)", "",
         "効く = 作る・確かめる・2022年以降のすべてで全体より +0.03R 以上 (取引の15%以上)。避ける = 作る・確かめるの両方で -0.05R 以上悪い。"
         "絞り込み後 = 合図そのものに絞り込みをかけて計算し直した結果。1日のR = 1日あたりの合計 (回数が減ると1回の成績が上がっても1日の合計は減ることがある。利用者の目標は1日の合計)。"
         "たくさん分けているので、偶然の当たりも混ざる (t が 3 に届かないものは参考)", ""]
    for name, g in r.groupby("作戦", sort=False):
        a = g[g["指標"] == "(全体)"].iloc[0]
        L += [f"### {name}: 全体 {a['回数']}回 {a['平均R']:+.3f}R (作る {a['作る']:+.3f} / 確かめ {a['確かめ']:+.3f} / 2022- {a['2022-']:+.3f})", ""]
        u = g[g["使い方"] != ""]
        if not len(u):
            L += ["効く・避ける使い方は見つからなかった", ""]
            continue
        L += ["| 指標 | 状態 | 使い方 | 回数 | 平均R | 差 (作る/確かめ/2022-) | t | 絞り込み後 (作る/確かめ/2022-) | 1日のR |", "|---|---|---|---|---|---|---|---|---|"]
        for _, x in u.sort_values("差 確かめ", ascending=False).iterrows():
            aft = (f"{x.get('絞り込み後 平均R', float('nan')):+.3f} ({x.get('絞り込み後 作る', float('nan')):+.3f}/{x.get('絞り込み後 確かめ', float('nan')):+.3f}/"
                   f"{x.get('絞り込み後 2022-', float('nan')):+.3f})") if pd.notna(x.get("絞り込み後 平均R", np.nan)) else ""
            L.append(f"| {x['指標']} | {x['状態']} | {x['使い方']} | {x['回数']} | {x['平均R']:+.3f} | {x['差 作る']:+.3f}/{x['差 確かめ']:+.3f}/{x['差 2022-']:+.3f} | "
                     f"{x['t (確かめの差)']:.1f} | {aft} | {x.get('1日のR (前→後)', '') if isinstance(x.get('1日のR (前→後)'), str) else ''} |")
        L.append("")
    return L


def prompt_text(r: pd.DataFrame, n=30) -> str:
    """AI (まとめ・点検) に渡す要約"""
    if r is None or not len(r):
        return "まだ無い"
    r = r.copy(); r["使い方"] = r["使い方"].fillna("")
    u = r[r["使い方"] != ""].sort_values("差 確かめ", ascending=False)
    lines = []
    for _, x in u.head(n).iterrows():
        lines.append(f"- {x['作戦'][:14]} / {x['指標']} = {x['状態']}: {x['使い方']} 回数{x['回数']} 差 作る {x['差 作る']:+.3f} 確かめ {x['差 確かめ']:+.3f} 2022- {x['差 2022-']:+.3f} 1日のR {x.get('1日のR (前→後)', '') if isinstance(x.get('1日のR (前→後)'), str) else '?'}")
    try:
        import os
        xp = os.path.join(os.path.dirname(__file__), "..", "journal", "ta_exit.csv")
        if os.path.exists(xp):
            x = pd.read_csv(xp)
            for name, g in x.groupby("作戦", sort=False):
                b = g.iloc[0]
                best = g.iloc[1:].sort_values("1日のR", ascending=False).drop_duplicates("決済").head(2)
                lines += [f"- 決済 {name[:14]}: 今 {b['平均R']:+.3f}R (1日 {b['1日のR']:+.3f}) → {r['決済']} {r['平均R']:+.3f}R 作る {r['作る']:+.3f} 確かめ {r['確かめ']:+.3f} (1日 {r['1日のR']:+.3f})"
                          for _, r in best.iterrows()]
    except Exception:
        pass
    return "\n".join(lines) or "効く・避ける使い方は見つからなかった"


# ------------------------------------------------------------------ 決済としての使い方
try:
    from numba import njit  # noqa: E402
except ImportError:   # 夜の復習 (見逃しの反省) など numba の無い所でも動かす (2026-12-07 点検 NG: missed.csv が5日増えていない)
    from .explore import njit  # noqa: E402


@njit(cache=True)
def _gen_exit(O, H, L, C, A, sig, cost, dead, sl, be, trail, xl, xs, min_bars, hold):
    """損切り (sl×ATR)・建値 (be R)・追いかけ (trail×ATR) に加えて、指標の手じまいの合図 (xl = 買いを閉じる / xs = 売りを閉じる) が
    足の終わりに出たら、次の足の始値で手じまう。合図は入ってから min_bars 本たってから見る"""
    n = len(O)
    ent = np.empty(n, np.int64); ext = np.empty(n, np.int64); R = np.empty(n)
    m = 0; busy = -1
    for i in range(n - 2):
        s = sig[i]
        if s == 0 or not (A[i] > 0) or i <= busy:
            continue
        e = O[i + 1]; a = A[i]
        stop = e - s * sl * a
        best = e; j = i + 1; px = np.nan
        while True:
            if (s == 1 and L[j] <= stop) or (s == -1 and H[j] >= stop):
                px = stop
                if (s == 1 and O[j] < stop) or (s == -1 and O[j] > stop):
                    px = O[j]
                break
            if j - i >= hold or j >= dead[i] or j >= n - 2:
                px = C[j]; break
            if j - i >= min_bars and ((s == 1 and xl[j]) or (s == -1 and xs[j])):
                px = O[j + 1]; j = j + 1; break
            if s == 1:
                best = max(best, H[j])
            else:
                best = min(best, L[j])
            if be > 0 and s * (best - e) >= be * a:
                stop = max(stop, e) if s == 1 else min(stop, e)
            if trail > 0:
                ts = best - s * trail * a
                stop = max(stop, ts) if s == 1 else min(stop, ts)
            j += 1
        ent[m] = i + 1; ext[m] = j; R[m] = (s * (px - e) - cost[i]) / (sl * a)
        m += 1; busy = j
    return ent[:m], ext[:m], R[:m]


def exit_flags(d: pd.DataFrame) -> dict:
    """決済の合図 (名前 → (買いを閉じる, 売りを閉じる))。どれも足が閉じた時点の値だけ"""
    c, h, l = d.Close, d.High, d.Low
    pd_ = d.attrs.get("per_day", 96)
    out = {}
    mh = c.ewm(span=12).mean() - c.ewm(span=26).mean(); mh = mh - mh.ewm(span=9).mean()
    out["MACD ヒストグラムが逆を向いたら"] = ((mh < 0).values, (mh > 0).values)
    for n in (20, 50):
        em = c.ewm(span=n).mean()
        out[f"{n}本の平均線を逆に抜けたら"] = ((c < em).values, (c > em).values)
    r = _rsi(c)
    out["RSI が70/30に届いたら (利確)"] = ((r >= 70).values, (r <= 30).values)
    m20, sd = c.rolling(20).mean(), c.rolling(20).std()
    out["ボリンジャー +2σ/-2σ に届いたら (利確)"] = ((c >= m20 + 2 * sd).values, (c <= m20 - 2 * sd).values)
    tk = (h.rolling(9).max() + l.rolling(9).min()) / 2
    out["一目の転換線を逆に抜けたら"] = ((c < tk).values, (c > tk).values)
    try:
        from . import flowtiming as ft
        old = ft.PER_DAY; ft.PER_DAY = pd_
        try:
            fl = np.asarray(ft.trend(d, 3.0, 0.5))
        finally:
            ft.PER_DAY = old
        out["流れ (3日+半日) が逆になったら"] = (fl == -1, fl == 1)
    except Exception:
        pass
    lo, hi = l.rolling(10).min().shift(1), h.rolling(10).max().shift(1)
    out["直近10本の安値/高値を割ったら"] = ((c < lo).values, (c > hi).values)
    jh = ((d.index + (d.index[1] - d.index[0])) + pd.Timedelta(hours=9)).hour.values
    # 夜の手じまい: 早朝の薄い時間の前に手じまう。手動の利用者が寝る前に閉じられる時刻も比べる (2026-12-06)
    for hh in (0, 1, 2, 3, 4):
        eod = (jh == hh)
        out[f"日本時間{hh}時に手じまう" + (" (NY の終わり)" if hh == 4 else "")] = (eod, eod)
    return out


def exit_study(cache: dict, miss=None) -> pd.DataFrame:
    """今の決済 (損1・2Rで建値・4ATR追いかけ) に、指標の手じまいを足したらどうなるか"""
    from . import costs, zoo
    rows = []
    for name, (tf, sig, ex) in bases(cache).items():
        d, _ = cache[tf]
        s = np.sign(np.nan_to_num(np.asarray(sig, float))).astype(np.int64)
        s[np.isin(d.jst_h.values, (5, 6, 7))] = 0
        mult = np.array([costs.DEFAULT.get(h, 1.0) for h in range(24)])
        cost = (0.2 * mult[d.jst_h.values] + 0.1) / 100
        yr = d.index.year.values
        last = np.r_[np.where(np.diff(yr) != 0)[0], len(d) - 1]
        dead = last[np.searchsorted(np.unique(yr), yr)]
        O, H, L, C, A = (d[k].values.astype(np.float64) for k in ("Open", "High", "Low", "Close", "atr"))
        no = np.zeros(len(d), bool)
        hold = int(ex.get("hold", 10 ** 6))
        flags = {"(今の決済のまま)": (no, no), **exit_flags(d)}
        base = None
        for xn, (xl, xs) in flags.items():
            for mb in ((0, 4) if xn != "(今の決済のまま)" else (0,)):
                e, x, R = _gen_exit(O, H, L, C, A, s, cost, dead, ex.get("sl", 1.0), ex.get("be", 0.0), ex.get("trail", 0.0),
                                    np.asarray(xl, bool), np.asarray(xs, bool), mb, hold)
                t = pd.DataFrame({"entry": d.index[e], "R": R})
                if miss is not None and len(miss):
                    xt = d.index[np.minimum(x, len(d) - 1)]
                    k0 = np.searchsorted(miss, t.entry.values.astype("datetime64[ns]")); k1 = np.searchsorted(miss, xt.values.astype("datetime64[ns]"))
                    t = t[k1 == k0]
                y = t.entry.dt.year
                hold_bars = float(np.median(x - e)) if len(e) else 0
                st = {"ver": VER, "作戦": name, "決済": xn, "待つ本数": mb, "回数": len(t), "平均R": t.R.mean(), "作る": t.R[y <= 2015].mean(),
                      "確かめ": t.R[y >= 2016].mean(), "2022-": t.R[y >= 2022].mean(), "1日のR": t.R.sum() / (y.nunique() * 250), "持つ本数 (中央)": hold_bars}
                if base is None:
                    base = st
                st["良い"] = bool(st["作る"] - base["作る"] >= 0.02 and st["確かめ"] - base["確かめ"] >= 0.02 and st["2022-"] - base["2022-"] > 0
                                and st["1日のR"] > base["1日のR"])
                rows.append(st)
        base = None
    out = pd.DataFrame(rows)
    for k in out.columns:
        if out[k].dtype.kind == "f":
            out[k] = out[k].round(4)
    return out


def exit_report_lines(r: pd.DataFrame) -> list[str]:
    if r is None or not len(r):
        return []
    L = ["", "## テクニカル分析を決済に使う (今の決済 = 損切り1ATR・2Rで建値・4ATR追いかけ に、指標の手じまいを足す)", "",
         "良い = 作る・確かめるの両方で今の決済より +0.02R 以上・2022年以降も上・1日のRも上。待つ本数 = 入ってから何本は指標の手じまいを見ないか", ""]
    for name, g in r.groupby("作戦", sort=False):
        L += [f"### {name}", "", "| 決済 | 待つ本数 | 回数 | 平均R | 作る | 確かめ | 2022- | 1日のR | 持つ本数 | 良い |", "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {x['決済']} | {x['待つ本数']} | {x['回数']} | {x['平均R']:+.3f} | {x['作る']:+.3f} | {x['確かめ']:+.3f} | {x['2022-']:+.3f} | {x['1日のR']:+.3f} | {x['持つ本数 (中央)']:.0f} | {'◎' if str(x['良い']) == 'True' else ''} |"
              for _, x in g.iterrows()]
        L.append("")
    return L
