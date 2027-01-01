"""研究の成果の定期報告 (2027-01-01 利用者『aifxの研究成果は定期的にDiscordに送らして』)
火〜土の朝、evolve.yml の最後に動く。日曜・月曜は短い取引の研究所と週末の研究所のまとめが届くので、合わせて毎日届く。
記録を集計して前回の報告からの差を送るだけ。AI は使わない。通知・売買の決まりは変えない"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *a: os.path.join(ROOT, *a)
STATE = J("journal", "research_report.json")
MEMORY = J("journal", "lab_memory.csv")
SCALP = J("journal", "scalp_paper.csv")
ORG2 = J("journal", "org2plus.csv")
SHORT = J("journal", "shortlab_paper.csv")
EUR = J("journal", "eur_paper.csv")
EVO_BARS = J("journal", "evolution_bars.csv")
EVO = J("journal", "evolution_trades.csv")


def _read(p):
    return pd.read_csv(p, on_bad_lines="skip") if os.path.exists(p) and os.path.getsize(p) else pd.DataFrame()


def _sane(x):
    """(まともな行, 除いた件数)。入った値段がその時の15分足から 0.5円より離れた行は、取得元の1分足の異常値なので数えない (記録には触らない)"""
    b = _read(EVO_BARS)
    if not len(x) or not len(b) or "price" not in x:
        return x, 0
    c = pd.Series(b.Close.values, index=pd.to_datetime(b.iloc[:, 0], utc=True)).sort_index()
    t = pd.DatetimeIndex(pd.to_datetime(x.time_utc, utc=True))
    near = c[~c.index.duplicated()].reindex(t, method="nearest", tolerance=pd.Timedelta(hours=1)).values
    bad = abs(pd.to_numeric(x.price, errors="coerce").values - near) > 0.5
    return x[~bad], int(bad.sum())


def _tally(label, v, n0, unit="R"):
    """v: 成績の列 (古い順)。n0: 前回の報告までの件数。平均で出す (体数・部の数が違っても比べられるように)"""
    v = pd.to_numeric(v, errors="coerce").dropna()
    f = lambda x: f"{len(x)}回・平均 {x.mean():+.2f}{unit}・勝率 {(x > 0).mean():.0%}" if len(x) else "なし"
    return f"・{label}: " + (f"前回から {f(v.iloc[n0:])} ／ " if n0 is not None else "") + f"通算 {f(v)}", len(v)


def build(st):
    """(本文の行, 次の状態)"""
    new, seen = {}, st.get("seen", {})
    m = _read(MEMORY)
    n0 = seen.get("memory", max(len(m) - 3, 0))      # 初回は直近の3件だけ
    L = ["**新しくわかったこと**"]
    add = m.iloc[n0:]
    for r in add.tail(8).itertuples():
        v = str(r.verdict); mark = "❌" if v.startswith("不採用") else "✅" if v.startswith("採用") else "⏳"
        L.append(f"{mark} {v}: {str(r.item)[:90]}\n  理由: {str(r.why)[:140]}")
    if len(add) > 8:
        L.append(f"ほか {len(add) - 8}件 (journal/lab_memory.csv)")
    if not len(add):
        L.append("前回の報告から、結論の出た研究はなし")
    new["memory"] = len(m)

    L += ["", "**紙の上の成績** (お金は動いていない)"]
    e = _read(EVO)
    if len(e):
        from . import evolve
        b = e.id.isin(evolve.BENCH)
        for k, lab, x in (("evo", "進化チーム", e[~b]), ("bench", "今のA部・B部 (比べる相手)", e[b])):
            t, new[k] = _tally(lab, x.R, seen.get(k)); L.append(t)
        L.append(f"  進化チームは {e.time_utc.str[:10].nunique()}日分。50体が似た合図で一緒に入るので、回数ほどの証拠にはならない")
    cut = 0
    for k, lab, p, col, unit in (("scalp", "スキャルピング", SCALP, None, "R"), ("short", "短い取引", SHORT, "pips", "pips")):
        x, n = _sane(_read(p)); cut += n
        if len(x):
            t, new[k] = _tally(lab, x[col or "R"], seen.get(k), unit); L.append(t)
    o, n = _sane(_read(ORG2)); cut += n
    from .org2plus import STOPPED
    o = o[~o.org.isin(list(STOPPED))] if len(o) else o      # 止めた組織は載せない
    if len(o):
        for org, g in o.groupby("org"):
            t, new["org_" + org] = _tally("研究室の作戦 (旧組織2)" if org == "組織2" else g.name.iloc[-1], g.R, seen.get("org_" + org)); L.append(t)
    for i, g in (_read(EUR).groupby("id") if len(_read(EUR)) else ()):
        t, new["eur_" + i] = _tally(g.name.iloc[-1], g.R, seen.get("eur_" + i)); L.append(t)
    e_ = _read(EUR)
    if len(e_):
        from . import exposure
        from .eurpaper import PLANS
        c_ = exposure.capped(e_.assign(pair=e_.id.map(lambda i: PLANS[i]["sym"][:6] if i in PLANS else "USDJPY")))
        L.append(f"  上の1時間足・朝の形・組み合わせの作戦を、通貨の向きの重なりを1枠にまとめると 合計 {(c_.R * c_['size']).sum():+.1f}R (別々に数えると {c_.R.sum():+.1f}R)")
    if cut:
        L.append(f"⚠ 値段の記録がおかしい {cut}回は数えていない")
    try:
        from . import evolve
        L += ["", "**作戦の進化**", evolve.table()[0]]
    except Exception as x:
        L += ["", f"⚠ 作戦の進化の記録を読めない ({type(x).__name__})"]
    L += ["", "回数が少ないうちは運の影響が大きいので、30回に届くまで良し悪しは決めない"]
    return L, {"time_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", "seen": {**seen, **new}}


def main(dry=False):
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    L, nx = build(st)
    print("\n".join(L))
    if dry:
        return
    from . import notify
    if not notify.webhook_url():
        raise SystemExit("DISCORD_WEBHOOK_URL が無いので送れない")
    notify.send(f"🔬 研究の成果 {pd.Timestamp.now(tz='Asia/Tokyo'):%-m/%-d}", "\n".join(L), 10181046)
    with open(STATE, "w") as f:      # 送れた時だけ進める (失敗した分は次の回に載る)
        json.dump(nx, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main("--dry" in sys.argv)
