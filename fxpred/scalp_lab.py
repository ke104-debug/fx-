"""週末の研究所のスキャルピング (2026-12-19 利用者『週末研究所にスキャルピングで勝てる方法探させといて』)。
売買の合図・通知の決まりは変えない (研究と記録だけ。候補が出ても、採用は本番の見張りで確かめてから)。

- 足: 1分足・5分足。持つ時間は短い (損切り・利確を ATR の1〜2倍、10〜30本で時間切れの手じまい)
- 通貨ペア: システムが見る3つ (USDJPY・EURUSD・EURJPY。1分足は data-m1 / data-m1-EURUSD / data-m1-EURJPY ブランチ、Dukascopy 23年分)
- 取引のコスト: 2026-12-19 に両社の公式ページで確かめた原則固定スプレッド (下の COSTS) + 滑り 0.1pips。
  SBI証券 (コアタイム 日本時間 9:00〜翌3:00) とサクソバンク証券 (8:00〜翌3:59) は3ペアとも同じ値。取引手数料は SBI は無料、サクソは記載なし。
  両社とも原則固定の時間の外は大きく広がる (SBI: ドル円 最大7.8銭・サクソ: 60銭) ので、入るのは両社が固定の 日本時間 9:00〜翌0:59 だけ
  (最後に入った取引も、ほぼ 3:00 までに手じまう)
- 判定は研究所の他と同じ偶然の見分け (fxpred/weekend_lab.py の _pre_ok・_rand_stats・_rand_ok): 前の決まり → 同じ時間帯・同じ回数で
  適当に入る 200回 → 多重検定 (FDR 10%)。合格線は研究所のこれまでの全部の試行 + スキャルピングの試行で出す (試すほど上がる)。
  判定はコストを引いた成績で行い、コストなし・コスト2倍の成績も並べて書く
- 計算は GitHub Actions (週末の研究所の各回で、まだ試していない組み合わせを時間の許す分だけ。scalp-lab.yml で手動でも)
  → journal/scalp_trials.csv (積み上げ)・reports/scalp_lab.md
使い方: python -m fxpred.scalp_lab [--minutes 60] [--max 400] [--dry]"""
import argparse
import hashlib
import itertools
import os
import time

import numpy as np
import pandas as pd

from . import weekend_lab as wl

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
CSV = J("journal", "scalp_trials.csv")
REPORT = J("reports", "scalp_lab.md")
VER = 1

SLIP = 0.1          # 滑り (pips、研究所の他と同じ)
# 原則固定スプレッド (pips)。出典: SBI証券『FX（外国為替保証金取引）』のサービスページ (2026-11-30 付、100〜200万通貨)、
# サクソバンク証券『スプレッドと手数料』(ドル円は5万通貨以下・ユーロ米ドルとユーロ円は10万通貨以下)。両社同じ値
COSTS = {"USDJPY": 0.2, "EURUSD": 0.4, "EURJPY": 0.5}
PIP = {"USDJPY": 0.01, "EURUSD": 0.0001, "EURJPY": 0.01}
N_FAMS = 13         # families() の入り方の数
CORE = (9, 1)       # 入るのは日本時間 9:00〜翌0:59 (両社の原則固定の時間の中)

TFS = {"1min": 1440, "5min": 288}
WINS = {"固定の時間 (9時〜翌1時)": None, "東京の始まり (9-11時)": "東京の始まり (9-11時)", "ロンドン+NYの始まり": "ロンドン+NYの始まり"}
EXITS = {"損1・利1・10本": dict(sl=1.0, tp=1.0, hold=10), "損1・利1.5・20本": dict(sl=1.0, tp=1.5, hold=20),
         "損1.5・利1・10本": dict(sl=1.5, tp=1.0, hold=10), "損2・利2・30本": dict(sl=2.0, tp=2.0, hold=30),
         "損1・追1・20本": dict(sl=1.0, trail=1.0, hold=20), "損2・5本で手じまい": dict(sl=2.0, hold=5),
         # 2026-12-24 組織4 (fxpred/org/scalper.py) の下調べで、損切りを広く・少し長く持つ形だけがコストに勝った
         "損2・12本で手じまい": dict(sl=2.0, hold=12), "損3・24本で手じまい": dict(sl=3.0, hold=24)}


def _bars(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    d = m1 if tf == "1min" else m1.resample(tf, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    d = d.copy()
    c, hi, lo = d.Close, d.High, d.Low
    tr = pd.concat([hi - lo, (hi - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["jst_h"] = (d.index + pd.Timedelta(hours=9)).hour
    return d[d.atr > 0]


def _rsi(c: pd.Series, n: int) -> np.ndarray:
    dc = c.diff()
    up, dn = dc.clip(lower=0).ewm(alpha=1 / n).mean(), (-dc.clip(upper=0)).ewm(alpha=1 / n).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).values


def families(d: pd.DataFrame) -> dict:
    """スキャルピングでよく使われる入り方。どれも閉じた足までの値だけを使い、入るのは次の足の始値 (zoo.trades)"""
    c, hi, lo, o, a = d.Close, d.High, d.Low, d.Open, d.atr
    out = {}
    for n in (20, 60):
        hh, ll = hi.rolling(n).max().shift(1), lo.rolling(n).min().shift(1)
        brk = np.where(c > hh, 1, np.where(c < ll, -1, 0))
        out[f"{n}本の高値安値を抜ける"] = brk
        out[f"{n}本の高値安値の抜けに逆張り"] = -brk
    r2, r7 = _rsi(c, 2), _rsi(c, 7)
    out["RSI2の行き過ぎに逆張り"] = np.where(r2 < 5, 1, np.where(r2 > 95, -1, 0))
    out["RSI7の行き過ぎに逆張り"] = np.where(r7 < 20, 1, np.where(r7 > 80, -1, 0))
    m, sd = c.rolling(20).mean(), c.rolling(20).std()
    out["ボリンジャー2σの外で逆張り"] = np.where(c < m - 2 * sd, 1, np.where(c > m + 2 * sd, -1, 0))
    f, s = c.ewm(span=5).mean(), c.ewm(span=20).mean()
    x = np.sign((f - s).values); px = np.r_[0, x[:-1]]
    out["速いEMA (5・20) のクロス"] = np.where((x > 0) & (px <= 0), 1, np.where((x < 0) & (px >= 0), -1, 0))
    big = ((hi - lo) > 2.5 * a.shift(1)).values
    body = np.sign((c - o).values)
    out["大きな足に付く"] = np.where(big, body, 0)
    out["大きな足に逆張り"] = np.where(big, -body, 0)
    b1, b2 = np.r_[0, body[:-1]], np.r_[0, 0, body[:-2]]
    three = (body == b1) & (b1 == b2) & (body != 0)
    out["3本続けて同じ向きの後に逆張り"] = np.where(three, -body, 0)
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()                      # 2026-12-24 組織4 の2つの型も仲間に入れる
    g = np.sign((macd - macd.ewm(span=9).mean()).values); pg = np.r_[0, g[:-1]]
    out["MACDの0越え"] = np.where((pg <= 0) & (g > 0), 1, np.where((pg >= 0) & (g < 0), -1, 0))
    from . import flowtiming as ft
    old = ft.PER_DAY
    try:
        ft.PER_DAY = int(round(pd.Timedelta("1D") / pd.Series(d.index[1:] - d.index[:-1]).mode().iat[0]))
        out["転換ライン (流れ3日+半日)"] = ft.trendline_signal(d, big=3.0, mid=0.5)
    finally:
        ft.PER_DAY = old
    return {k: np.nan_to_num(np.asarray(v, float)).astype(int) for k, v in out.items()}


def _core_mask(d: pd.DataFrame) -> np.ndarray:
    jh = d.jst_h.values
    wd = (d.index + pd.Timedelta(hours=9)).weekday
    a, b = CORE
    hrs = (jh >= a) | (jh < b)
    # 月曜の朝 (週末明け) は広がりやすいので 9時より前は入らない (CORE で済んでいる)。土曜の日本時間朝は市場が閉まる前なので入らない
    return np.asarray(hrs & ~((wd == 5) & (jh < 9)))


def _mask(d: pd.DataFrame, w: str) -> np.ndarray:
    m = _core_mask(d)
    if WINS[w] is not None:
        m = m & wl._win_mask(d, WINS[w])
    return m


def _trades(d, s, ex, pair, cost_x, miss):
    from . import zoo
    # zoo.trades の flat_cost は『pips×銭の単位』(/100 で値段にする) なので、ペアの pip に合わせて渡す
    pips = (COSTS[pair] + SLIP) * cost_x
    return zoo.trades(d, s, ex, stack=False, flat_cost=pips * PIP[pair] * 100, miss=miss)


def _rand(d, s, mask, ex, pair, miss, n, seed, periods=False):
    """同じ時間帯の中で、同じ回数・同じ向きの割合で適当に入る n回 (研究所の _random_R と同じ考え方。コストも同じ)"""
    pool = np.where(mask)[0]
    nz = s[s != 0]
    rng = np.random.default_rng(seed)
    rr = []
    for _ in range(n):
        ri = rng.choice(pool, size=min(len(nz), len(pool)), replace=False)
        rs = np.zeros(len(d), int); rs[ri] = rng.permutation(nz)[:len(ri)]
        t = _trades(d, rs, ex, pair, 1.0, miss)
        if len(t):
            y = t.entry.dt.year
            rr.append((float(t.R.mean()), float(t.R[y <= 2015].mean()), float(t.R[y >= 2016].mean())) if periods else float(t.R.mean()))
    return rr


def _key(pair, tf, fam, w, e):
    return f"スキャ:{pair}|{fam}|{tf}|{w}|{e}"


def evaluate(pair, tf, fam, w, e, d, fams, miss, t_cut, seen):
    s = np.where(_mask(d, w), fams[fam], 0)
    ex = EXITS[e]
    sig_id = "s" + hashlib.md5(np.sign(s).astype(np.int8).tobytes() + f"{pair}|{tf}|{e}".encode()).hexdigest()[:11]
    if sig_id in seen:
        return {"note": f"同じ取引 ({seen[sig_id][:60]})", "sig_id": sig_id, "dup": True}
    seen[sig_id] = _key(pair, tf, fam, w, e)
    t = _trades(d, s, ex, pair, 1.0, miss)
    st = wl._stats(t)
    if st is None:
        return {"note": f"回数が少ない ({len(t)}回)", "sig_id": sig_id}
    st["sig_id"] = sig_id
    st["cost_pips"] = round(COSTS[pair] + SLIP, 2)
    # コストなし・2倍 (比べるため。判定には使わない)
    for nm, x in (("nocost", 0.0), ("cost2", 2.0)):
        s2 = wl._stats(_trades(d, s, ex, pair, x, miss)) or {}
        st.update({f"{nm}_R": s2.get("R"), f"{nm}_build": s2.get("build"), f"{nm}_check": s2.get("check"), f"{nm}_t": s2.get("t_check")})
    # 1回あたりのコストが損切り幅の何割か (スキャルピングで一番効くところ)
    a = d.atr.values[np.nonzero(s)[0]]
    st["cost_share"] = round(float(np.median((COSTS[pair] + SLIP) * PIP[pair] / (ex["sl"] * a[a > 0]))), 3) if (a > 0).any() else None
    mask = _mask(d, w)
    rr = _rand(d, s, mask, ex, pair, miss, 10, 11)
    st["random_R"] = round(float(np.mean(rr)), 4) if rr else None
    st.update(wl._judge(st, lambda n: _rand(d, s, mask, ex, pair, miss, n, int(sig_id[1:7], 16), periods=True), t_cut))
    return st


def t_cut_now(scalp: pd.DataFrame) -> float:
    """研究所のこれまでの全部の試行 + スキャルピングの試行で出す多重検定の合格線 (研究所の合格線の記憶は変えない)"""
    lab = pd.read_csv(wl.TRIALS) if os.path.exists(wl.TRIALS) else pd.DataFrame()
    if not len(lab) and not len(scalp):
        return 3.0
    keep = dict(wl._TCUT)
    try:
        return wl.fdr_t_cut(pd.concat([lab, scalp], ignore_index=True))
    finally:
        wl._TCUT.clear(); wl._TCUT.update(keep)


def run(minutes: float = 60, max_n: int = 400, dry=False, pairs=None, out=None) -> pd.DataFrame:
    """まだ試していない組み合わせを、時間の許す分だけ確かめる。ペア → 時間足ごとにまとめて計算する"""
    from . import m1data, zoo
    t0 = time.time()
    old = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame(columns=["key", "sig_id", "ver"])
    old_v = old[old.ver == VER] if "ver" in old and len(old) else old
    done = set(old_v.key)
    seen = {sid: k for sid, k in zip(old_v.get("sig_id", []), old_v.key) if isinstance(sid, str) and sid}
    t_cut = t_cut_now(old_v)
    print(f"(スキャルピング) 合格線 t {t_cut} (研究所 + スキャルピング {len(old_v)}行)・済み {len(done)}個", flush=True)
    miss = zoo.missing_days()
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for pair in pairs or COSTS:
        if sum(k.startswith(f"スキャ:{pair}|") for k in done) >= N_FAMS * len(TFS) * len(WINS) * len(EXITS):
            continue           # このペアは全部試した (1分足を読み込まない)
        m1 = m1data.load(pair=pair)
        if m1.empty:
            print(f"(スキャルピング) {pair} の1分足が無い", flush=True)
            continue
        for tf in TFS:
            d = _bars(m1, tf)
            fams = families(d)
            todo = [(f, w, e) for f in fams for w in WINS for e in EXITS if _key(pair, tf, f, w, e) not in done]
            for f, w, e in todo:
                if len(rows) >= max_n or time.time() - t0 > minutes * 60:
                    break
                t1 = time.time()
                try:
                    st = evaluate(pair, tf, f, w, e, d, fams, miss, t_cut, seen)
                except Exception as ex_:
                    st = {"note": f"エラー {type(ex_).__name__}: {str(ex_)[:80]}"}
                row = {"time_utc": f"{now:%Y-%m-%d %H:%M}", "ver": VER, "key": _key(pair, tf, f, w, e), "pair": pair, "tf": tf, **st}
                rows.append(row)
                print(f"[{len(rows)}] {row['key']}: {row.get('R', row.get('note'))} (なし {row.get('nocost_R')}) "
                      f"{'★' if row.get('candidate') else ''} ({time.time() - t1:.0f}s)", flush=True)
        del m1
    res = pd.DataFrame(rows)
    if dry:
        print(res.head(30).to_string() if len(res) else "なし")
        return res
    if out:          # 手動の並列 (scalp-lab.yml): ペアごとに別のファイルに書き、最後にまとめる
        res.to_csv(out, index=False)
        return res
    if len(res):
        from . import jlog
        jlog.append(CSV, res) if os.path.exists(CSV) else res.to_csv(CSV, index=False)
    write_report()
    return res


def merge(files: list[str]):
    """並列で出した結果をまとめて journal/scalp_trials.csv に足す"""
    parts = [pd.read_csv(f) for f in files if os.path.exists(f) and os.path.getsize(f) > 1]
    parts = [p for p in parts if len(p)]
    if parts:
        res = pd.concat(parts, ignore_index=True)
        from . import jlog
        jlog.append(CSV, res) if os.path.exists(CSV) else res.to_csv(CSV, index=False)
    write_report()


def final_candidates(ok: pd.DataFrame, t_cut: float) -> pd.Series:
    """今の合格線で残る候補 (並列や順番で合格線が違った分を、記録した適当に入る 200回 の数字で判定し直す)"""
    def one(r):
        if pd.isna(r.get("p_rand")) or not wl._pre_ok(r):
            return False
        return not wl._rand_ok(r, r, t_cut)
    return ok.apply(one, axis=1) if len(ok) else pd.Series(dtype=bool)


def write_report():
    a = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame()
    if a.empty:
        return
    a = a[a.ver == VER] if "ver" in a else a
    a = a.drop_duplicates("key", keep="last")
    t_cut = t_cut_now(a)
    total = len(COSTS) * len(TFS) * len(WINS) * len(EXITS) * N_FAMS
    ok = a.dropna(subset=["R"]) if "R" in a else a.iloc[0:0]
    ok = ok[~ok.get("dup", pd.Series(False, index=ok.index)).fillna(False).astype(bool)]
    if "p_rand" not in ok:
        ok = ok.assign(p_rand=np.nan)
    ok = ok.assign(candidate=final_candidates(ok, t_cut).values if len(ok) else [])
    cand = ok[ok.candidate]
    f = lambda x: f"{x:+.3f}" if pd.notna(x) else ""
    L = ["# 週末の研究所: スキャルピング", "", f"更新 {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC。試した {len(a)}個 / 予定 約{total}個 (同じ取引・回数不足を含む)",
         "", "## 取引のコスト", "",
         "原則固定スプレッド (2026-12-19 に公式ページで確認) + 滑り 0.1pips。SBI証券とサクソバンク証券は3ペアとも同じ値。取引手数料は SBI 無料・サクソ 記載なし。",
         "", "| ペア | スプレッド | 計算に使う往復コスト |", "|---|---|---|"]
    L += [f"| {p} | {v} pips | {v + SLIP:.1f} pips |" for p, v in COSTS.items()]
    L += ["", "出典: SBI証券『FX（外国為替保証金取引）』サービスページ (2026-11-30 付、コアタイム 9:00〜翌3:00)、"
          "サクソバンク証券『スプレッドと手数料』(原則固定 8:00〜翌3:59、ドル円5万通貨以下・他10万通貨以下)。固定の時間の外は大きく広がるので、入るのは日本時間 9:00〜翌0:59 だけ。", ""]
    if len(ok):
        L += ["## コストあり・なしの比べ", "",
              f"成績の出た {len(ok)}個 (同じ取引を除く) のうち、平均がプラス: コストなし {int((ok.nocost_R > 0).sum())}個 → コストあり {int((ok.R > 0).sum())}個 → コスト2倍 {int((ok.cost2_R > 0).sum())}個。"
              f"両期間プラス: コストなし {int(((ok.nocost_build > 0) & (ok.nocost_check > 0)).sum())}個 → コストあり {int(((ok.build > 0) & (ok.check > 0)).sum())}個。"
              "コストが損切り幅に占める割合 (中央値): " + "・".join(f"{tf} {ok[ok.tf == tf].cost_share.median():.0%}" for tf in TFS if (ok.tf == tf).any()), "",
              f"偶然の見分けを通った候補 (コストあり・研究所の全部の試行と合わせた合格線 t {t_cut}): {len(cand)}個", ""]
        g = ok.groupby(["pair", "tf"]).agg(n=("R", "size"), nocost=("nocost_R", "mean"), cost=("R", "mean"), best_nc=("nocost_R", "max"), best=("R", "max")).reset_index()
        L += ["| ペア | 足 | 数 | 平均R コストなし → あり | 一番良い コストなし / あり |", "|---|---|---|---|---|"]
        L += [f"| {r.pair} | {r.tf} | {r.n} | {f(r.nocost)} → {f(r.cost)} | {f(r.best_nc)} / {f(r.best)} |" for r in g.itertuples()]
        top = ok.sort_values("R", ascending=False).head(15)
        L += ["", "## コストを引いて良かった順 (上位15)", "", "| 組み合わせ | コストなし | コストあり (作る / 確かめ) | コスト2倍 | t値 | 年の回数 | 適当でも勝つ割合 | 候補 |", "|---|---|---|---|---|---|---|---|"]
        for r in top.itertuples():
            pr = f"{r.p_rand:.1%}" if pd.notna(r.p_rand) else ""
            L.append(f"| {r.key.replace('スキャ:', '').replace('|', ' / ')} | {f(r.nocost_R)} | {f(r.R)} ({f(r.build)} / {f(r.check)}) | {f(r.cost2_R)} | {r.t_check} | {r.n_year:.0f} | {pr} | {'★' if r.candidate else ''} |")
        L += ["", "R は損切り幅を1とした1回あたりの損益。候補が出ても、採用は本番の見張りで確かめてから (通知・売買の決まりは変えない)", ""]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w", encoding="utf-8").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--pair", default=None, help="1つのペアだけ (並列用)")
    ap.add_argument("--out", default=None, help="結果を別のファイルに書く (並列用)")
    ap.add_argument("--merge", nargs="*", default=None, help="並列の結果をまとめる")
    a = ap.parse_args()
    if a.merge is not None:
        merge(a.merge); return
    run(a.minutes, a.max, a.dry, pairs=[a.pair] if a.pair else None, out=a.out)


if __name__ == "__main__":
    main()
