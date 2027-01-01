"""点検部隊の『問題探し』(2026-12-01 利用者の指摘 K011: 点検が決めた項目だけを見るのは論外。点検の目的は問題を探すこと)。
決めた項目の一覧に頼らず、システム全体の『あるべき姿』が崩れていないかを探す。

1. 記録の消え方 (毎時): 行を足すだけの記録が減っていないか。見張りの一覧から、決済の記録なしに取引が消えていないか
   (M023 の『上書きで消えた』型の問題を、どのファイルでも見つける)
2. 突き合わせ (毎時): 送った合図 → 見張り → 決済 が途中で途切れていないか。見張りの取引に出どころ (合図か利用者の登録) があるか
3. 見張りの通し試験 (毎時): 作った試験用の取引を、本物と同じ見張りの関数に通し、損切りの引き上げ・決済の通知・決済の記録が出るか
4. AI の全体の見直し (毎晩): その日の通知・合図・見張り・決済・点検の結果・未解決の問題をまとめて AI (Groq) に渡し、
   『決まった項目ではなく、矛盾・抜け・止まり・おかしな数字』を探させる。根拠が書けない指摘は捨てる。指摘は『要確認』として台帳へ
見つけた問題は点検部隊の結果として記録され、統括AIの台帳で直るまで追いかけられる"""
import csv
import json
import os
import tempfile
import time

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
J = lambda *p: os.path.join(ROOT, *p)
SNAP = os.getenv("FX_HUNT_STATE", "state/hunt.json")
APPEND_ONLY = ["signals.csv", "closed.csv", "news_alerts.csv", "org.csv", "boss.csv", "research.csv", "positions_log.csv",
               "groq_usage.csv", "gemini_usage.csv", "notify_log.csv", "user_views.csv", "diagnoses.csv", "shadow.csv", "rivalry_env.csv", "headline_db.csv", "ai_flow.csv", "ai_lab.csv"]


# 中身をまるごと作り直す記録 (行を足すだけではない) = 行の消え方の点検から外す。理由つき
REWRITTEN = {"inspector.csv": "最新5000行だけ残す", "issues.csv": "台帳の状態を書き換える", "ai_flow.csv": "結果の列を後から埋める",
             "league.csv": "結果の R を後から埋める", "shadow.csv": "決済を後から埋める", "proposals.csv": "状態を書き換える",
             "daily_forecast.csv": "答え合わせを後から埋める", "quick_ai.csv": "答え合わせを後から埋める", "eur_sim.csv": "計算のたびに作り直す",
             "eventsim.csv": "計算のたびに作り直す", "events.csv": "値動きを後から埋める", "aide.csv": "判定を後から埋める",
             "rivalry_env.csv": "環境を後から埋める", "research.csv": "確認の列を後から埋める"}
# 時刻の列が『書いた時刻』ではない記録: 書いた時刻とのずれ (2026-12-02: daily_review.csv の time_utc は前日の予想の時刻で、書くのは翌朝。止まりと誤報した)
TIME_SHIFT = {"daily_review.csv": pd.Timedelta(hours=24)}
PAUSED_BY = {"quick_ai.csv": "5分監視の見立て", "debate.csv": "買い派売り派の議論"}     # 統廃合で休止中の仕事の記録 (休止中は止まっていて正しい)
TIME_COLS = ("time_utc", "time", "slot", "release_utc", "date", "opened")
# 出来事が起きた時だけ増える記録 (決まった時刻に書く仕事が無い)。『いつも◯時台に増える』のくせは偶然なので見ず、間隔の長さだけで止まりを見る
# (2026-12-12: notify_log.csv は点検の督促などがたまたま5日続けて01時台に出ていただけで、送る物が無い日に『止まった』と誤報していた)
EVENT_DRIVEN = {"evolution_bars.csv": "毎朝まとめて書く (行の時刻は足の時刻)", "evolution_trades.csv": "毎朝まとめて書く (行の時刻は取引の時刻)", "headline_db.csv": "AI の枠が空いた時にまとめて書く (行の時刻は記事の時刻)", "selfheal_log.csv": "直した時だけ書く",
                "notify_log.csv": "通知を送った時だけ書く", "ai_why.csv": "利用者に頼まれて手動で動かした時だけ書く"}


def _cron_field(f: str, lo: int, hi: int) -> set:
    out = set()
    for part in f.split(","):
        rng, step = (part.split("/") + ["1"])[:2]
        if rng == "*":
            a, b = lo, hi
        elif "-" in rng:
            a, b = (int(x) for x in rng.split("-"))
        else:
            a = b = int(rng)
        out |= set(range(a, b + 1, int(step)))
    return out


def _cron_gaps(txt: str) -> list:
    """ワークフローの定期実行 (cron) の予定どうしの間隔 (2週間分)。読めない書き方なら空"""
    import re
    lines = re.findall(r'cron:\s*"([^"]+)"', txt)
    try:
        specs = []
        for ln in lines:
            mi, ho, dm, mo, dw = ln.split()
            specs.append((_cron_field(mi, 0, 59), _cron_field(ho, 0, 23), _cron_field(dm, 1, 31), _cron_field(mo, 1, 12),
                          {d % 7 for d in _cron_field(dw, 0, 7)}, dm == "*", dw == "*"))
    except Exception:
        return []
    if not specs:
        return []
    t0 = pd.Timestamp("2026-01-05", tz="UTC")      # 月曜から2週間
    hits = []
    for k in range(14 * 24 * 60):
        t = t0 + pd.Timedelta(minutes=k)
        dw = (t.weekday() + 1) % 7                     # cron は日曜 = 0
        for mi, ho, dm, mo, dws, dm_any, dw_any in specs:
            day_ok = (t.day in dm and dw in dws) if (dm_any or dw_any) else (t.day in dm or dw in dws)
            if t.minute in mi and t.hour in ho and t.month in mo and day_ok:
                hits.append(t)
                break
    return [b - a for a, b in zip(hits, hits[1:])]


def _journal_csvs():
    import glob
    return sorted(glob.glob(J("journal", "*.csv")))


def _times(p) -> pd.Series | None:
    try:
        head = open(p, encoding="utf-8", errors="replace").readline().strip().split(",")
        col = next((c for c in TIME_COLS if c in head), None)
        if col is None:
            return None
        s = pd.to_datetime(pd.read_csv(p, usecols=[col], dtype=str)[col], utc=True, errors="coerce").dropna()
        return s.sort_values()
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("hunt:51", _qe)
        return None


def c_all_records(h=None):
    """全部の記録 (journal の CSV を毎回さがす。新しく増えた記録も自動で対象) が、いつもの調子で増えているか。
    それぞれの記録の『いつもの更新のくせ』を自分の過去7日から学ぶ: 直前の1時間 (日本時間) に、過去5営業日のうち4日以上は行が増えていたのに
    今日は増えていない → 止まった疑い。くせを学べない記録 (たまにしか増えない) と、時刻の列が無い記録は数えて報告する"""
    now = pd.Timestamp.now(tz="UTC")
    wd = now.weekday()
    if wd == 5 or (wd == 6 and now.hour < 21) or (wd == 4 and now.hour >= 22) or (wd == 0 and now.hour < 1):
        return True, "週末のため確認しない"
    prev = (now - pd.Timedelta(hours=1)).floor("h")          # 直前のまるごとの1時間
    bad, regular, rare, notime = [], [], [], []
    from .org import mode
    paused = {f for f, job in PAUSED_BY.items() if mode.paused(job)}
    for p in _journal_csvs():
        f = os.path.basename(p)
        if f in paused:
            rare.append(f)
            continue
        try:     # 見出しの行が途中にもある (列を足した時に、同時の保存の合わせ方で古い見出しが残る) = 読み違いの元
            first = open(p, encoding="utf-8", errors="replace").readline().split(",")[0].strip()
            dup = sum(1 for ln in open(p, encoding="utf-8", errors="replace") if ln.split(",")[0].strip() == first) - 1
            if dup > 0:
                bad.append(f"{f}: 見出しの行が途中に {dup}行ある")
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("hunt:77", _qe)
            pass
        t = _times(p)
        if t is None or t.empty:
            notime.append(f)
            continue
        t = t + TIME_SHIFT.get(f, pd.Timedelta(0))
        if (t == t.dt.normalize()).all():
            # 日付だけの記録 (時刻なし) は、時間帯のくせは分からない → 『何日も増えていない』だけを見る (週末をまたいでも誤報しない4日)
            age = now - t.iat[-1]
            wd = pd.bdate_range(end=(now - pd.Timedelta(days=1)).normalize().tz_localize(None), periods=10)
            have = set(t.dt.tz_localize(None).dt.normalize()) if t.dt.tz is not None else set(t.dt.normalize())
            wd = [x for x in wd if x >= min(have)]
            daily = len(wd) >= 5 and sum(x in have for x in wd) >= 0.8 * len(wd)     # いつも毎営業日増える記録か
            if daily and age > pd.Timedelta(days=4):
                bad.append(f"{f}: 最後の日付から {age.days}日 増えていない (いつもは毎営業日増える)")
            (regular if daily else rare).append(f)
            continue
        days = []
        d = prev
        while len(days) < 5 and d > prev - pd.Timedelta(days=10):
            d -= pd.Timedelta(days=1)
            if d.weekday() < 5 and d.date() not in (pd.Timestamp("2026-12-25").date(), pd.Timestamp("2027-01-01").date()):
                days.append(d)
        days = [x for x in days if x >= t.iat[0]]                     # 記録が始まる前の日は数えない
        hit = sum(((t >= x) & (t < x + pd.Timedelta(hours=1))).any() for x in days)
        if f in EVENT_DRIVEN:          # 出来事の時だけ増える記録は、時間帯のくせを見ない (間隔の長さは下で見る)
            hit, days = 0, []
        recent = t[t >= now - pd.Timedelta(days=7)]
        gaps = recent.diff().dropna()
        gaps = gaps[(gaps < pd.Timedelta(hours=40)) & (gaps > pd.Timedelta(0))]   # 週末をまたぐ間隔と、同じ時刻 (日付だけの記録) は除く
        stopped = False
        if len(days) >= 3 and hit >= 0.8 * len(days):
            stopped = not ((t >= prev) & (t < prev + pd.Timedelta(hours=1))).any()
            if stopped:
                bad.append(f"{f}: いつもは {(prev + pd.Timedelta(hours=9)):%H}時台 (日本時間) に増えるのに今日は増えていない (過去{len(days)}営業日のうち{hit}日は増えた)")
        usual_now = (len(days) >= 3 and hit >= 0.6 * len(days)) or f in EVENT_DRIVEN    # 直前の1時間に、いつも増えている記録か
        if len(gaps) >= 20 and usual_now:
            lim = max(gaps.max() * 2, pd.Timedelta(hours=1))
            if now - t.iat[-1] > lim and not stopped:
                stopped = True
                bad.append(f"{f}: 最後の行から {(now - t.iat[-1]).total_seconds() / 3600:.1f}時間 (この記録のいつもの最大の間隔の2倍 {lim.total_seconds() / 3600:.1f}時間を超えた)")
        if (len(days) >= 3 and hit >= 0.8 * len(days)) or len(gaps) >= 20:
            regular.append(f)
        else:
            rare.append(f)
    note = f"記録 {len(regular) + len(rare) + len(notime)}個を確認 (いつも増える {len(regular)}・たまに増える {len(rare)}・時刻の列なし {len(notime)}{': ' + ', '.join(notime) if notime else ''})"
    return not bad, (" / ".join(bad) + " | " + note) if bad else note


def c_workflows(h=None):
    """GitHub Actions の全部の仕事 (.github/workflows を毎回さがす) が失敗し続けていないか・止まっていないか。
    止まりの基準は、その仕事の直近20回の起動の間隔から学ぶ (いつもの最大の間隔の2倍・週末をまたぐ間隔は除く)"""
    import glob, subprocess
    repo = os.getenv("GITHUB_REPOSITORY", "ke104-debug/fx-")
    now = pd.Timestamp.now(tz="UTC")
    bad, n_ok, skipped = [], 0, []
    for p in sorted(glob.glob(J(".github", "workflows", "*.yml"))):
        f = os.path.basename(p)
        txt = open(p).read()
        if "schedule:" not in txt:
            skipped.append(f)          # 手で起動する仕事 (定期ではない) は止まりを見ない
            continue
        try:
            out = subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/{f}/runs?per_page=20",
                                  "--jq", "[.workflow_runs[] | {c: .created_at, s: .status, r: .conclusion}]"],
                                 capture_output=True, text=True, timeout=60).stdout
            runs = json.loads(out or "[]")
        except Exception as e:
            bad.append(f"{f}: 実行の記録を読めない ({str(e)[:40]})")
            continue
        if not runs:
            bad.append(f"{f}: 実行の記録が無い")
            continue
        done = [r for r in runs if r["s"] == "completed" and r["r"] not in ("cancelled", "skipped")]
        if len(done) >= 3 and all(r["r"] == "failure" for r in done[:3]):
            bad.append(f"{f}: 直近3回続けて失敗")
        ts = sorted(pd.Timestamp(r["c"]) for r in runs)
        gaps = [b - a for a, b in zip(ts, ts[1:]) if b - a < pd.Timedelta(hours=40)]
        if len(gaps) >= 5:
            lim = max(max(gaps) * 2, pd.Timedelta(minutes=30))
            # 2026-12-12: 週1回だけの定期の仕事 (eur-sim.yml: 日曜) は、手で続けて起動した時の短い間隔から基準を学んで、
            # 予定どおり次の日曜を待っているだけなのに『止まり』と誤報していた → 予定 (cron) の間隔がすべて40時間以上なら、その2倍を下限にする
            cg = _cron_gaps(txt)
            if cg and min(cg) >= pd.Timedelta(hours=40):
                lim = max(lim, max(cg) * 2)
            weekend = now.weekday() == 5 or (now.weekday() == 6 and now.hour < 22) or (now.weekday() == 0 and now.hour < 2)
            expected = True
            if now - ts[-1] > lim:      # 先週の同じ時間帯にも動いていたか (週末だけ・平日だけの仕事を『止まり』と見ないため)
                a_, b_ = (now - pd.Timedelta(days=7) - lim).strftime("%Y-%m-%dT%H:%M:%SZ"), (now - pd.Timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
                try:
                    n_last = int(subprocess.run(["gh", "api", f"repos/{repo}/actions/workflows/{f}/runs?per_page=1&created={a_}..{b_}",
                                                 "--jq", ".total_count"], capture_output=True, text=True, timeout=60).stdout.strip() or 0)
                    expected = n_last > 0
                except Exception as _qe:
                    __import__("fxpred.quiet", fromlist=["note"]).note("hunt:153", _qe)
                    pass
            if now - ts[-1] > lim and not weekend and expected:
                bad.append(f"{f}: 最後の起動から {(now - ts[-1]).total_seconds() / 3600:.1f}時間 (いつもの最大の間隔の2倍 {lim.total_seconds() / 3600:.1f}時間を超えた)")
        n_ok += 1
    note = f"定期の仕事 {n_ok}個を確認 (手で起動する仕事 {len(skipped)}個は失敗だけを毎晩のログの点検で見る)"
    return not bad, (" / ".join(bad) + " | " + note) if bad else note


def c_quick_paths(h=None):
    """5分監視の通知の通り道の通し試験 (2026-12-02 M026: 急変の通知文の書き間違いで、11/25 から急変のたびに5分監視が止まっていたのに、
    急変がまれなため誰も気づかなかった)。作った値動き (普段の動き + 最後の5分で急騰・急落) を本物の5分監視 (quick.run、送らない) に通し、
    急変の通知が作られて最後まで終わるかを確かめる。記録・状態は試験用の場所に書く"""
    import io, contextlib, random
    from . import quick as Q
    keep = (Q.fetch_1m, Q.STATE, Q.find_cause)
    from . import quiet as _q
    qkeep = {k: list(v) for k, v in _q._C.items()}      # 試験の中の失敗は『黙った失敗』に数えない
    bad = []
    try:
        for direction, word in ((1, "急騰"), (-1, "急落")):
            now = int(time.time()) // 60 * 60
            rnd = random.Random(1)
            px, bars = 160.0, []
            for i in range(5 * 1440, 0, -1):
                t = now - i * 60
                o = px
                px += rnd.gauss(0, 0.004)
                bars.append((t, o, max(o, px) + 0.002, min(o, px) - 0.002, px))
            for k in range(5):                      # 最後の5分で 0.5円
                o = px; px += direction * 0.1
                bars.append((now - (4 - k) * 60 + 60, o, max(o, px), min(o, px), px))
            Q.fetch_1m = lambda b=bars: b
            Q.STATE = os.path.join(tempfile.mkdtemp(), "quick.json")
            Q.find_cause = lambda *a, **k: []
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    Q.run(dry=True)
            except Exception as e:
                bad.append(f"{word}の時に5分監視が止まる: {type(e).__name__} {str(e)[:80]}")
                continue
            if f"{word} USD/JPY" not in buf.getvalue():
                bad.append(f"{word}を作っても急変の通知が作られない")
    finally:
        Q.fetch_1m, Q.STATE, Q.find_cause = keep
        _q._C.clear(); _q._C.update(qkeep)
    return not bad, " / ".join(bad) or "作った急騰・急落で、5分監視が急変の通知を作って最後まで終わった"


def c_code_scan(h=None):
    """コードの書き間違いの検査 (M026 の型): 全部の .py が読めるか、文字列・計算に単項の + が付いていないか (『+ +』の書き間違い)"""
    import ast, glob
    bad = []
    files = sorted(glob.glob(J("fxpred", "**", "*.py"), recursive=True) + glob.glob(J("tools", "**", "*.py"), recursive=True))
    for f in files:
        try:
            t = ast.parse(open(f, encoding="utf-8").read())
        except SyntaxError as e:
            bad.append(f"{os.path.relpath(f, ROOT)}:{e.lineno} 読めない ({e.msg})")
            continue
        for n in ast.walk(t):
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd) and not (isinstance(n.operand, ast.Constant) and isinstance(n.operand.value, (int, float))) \
                    and isinstance(n.operand, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call)):
                bad.append(f"{os.path.relpath(f, ROOT)}:{n.lineno} 単項の + ({ast.unparse(n)[:40]})")
    return not bad, " / ".join(bad[:6]) or f"コード {len(files)}個に書き間違い (読めない・『+ +』) なし"


def c_other_pairs(h=None):
    """ユーロドル・ユーロ円の取得 (3通貨の強さ・ユーロの見張りに使う)。取れなくなっても通知の強さの行が黙って消えるだけなので、ここで見張る"""
    from . import market
    if not market.is_open():
        return True, "週末のため確認しない"
    from .org import strength
    d = strength.fetch()
    if d is None or d.empty:
        return False, "ユーロドル・ユーロ円の1時間足を取れない (3通貨の強さ・ユーロの見張りが止まる)"
    age = (pd.Timestamp.now(tz="UTC") - d.index[-1]).total_seconds() / 3600
    bad = []
    if age > 3:
        bad.append(f"ユーロのペアの最新の足が {age:.1f}時間前")
    for k, lo, hi in (("eu", 0.8, 1.6), ("ej", 100, 250)):
        v = float(d[k].iat[-1])
        if not lo <= v <= hi:
            bad.append(f"{'ユーロドル' if k == 'eu' else 'ユーロ円'} の値段がありえない ({v})")
    return not bad, " / ".join(bad) or f"ユーロドル {d.eu.iat[-1]:.4f}・ユーロ円 {d.ej.iat[-1]:.2f} (最新の足 {age:.1f}時間前、{len(d)}本)"


def c_sources(h=None):
    """外から情報を取る先の全部 (fxpred/sources.py、K014)。取得先ごとの試験と、コードにあるのに見張られていない取得先の発見"""
    from . import sources
    return sources.check(deep=False)


def c_sources_deep(h=None):
    from . import sources
    return sources.check(deep=True)


def c_quiet(h=None):
    """黙って握りつぶしている失敗 (fxpred/quiet.py が場所ごとに数えた journal/quiet_fail.csv)。
    同じ場所が直近24時間のうち12時間以上で失敗し、直近2時間も失敗している = その機能は黙って止まっている疑い"""
    p = J("journal", "quiet_fail.csv")
    if not os.path.exists(p):
        return True, "黙った失敗の記録はまだない (記録は 2026-12-02 から)"
    d = pd.read_csv(p, dtype=str)
    d["t"] = pd.to_datetime(d.time_utc, utc=True, errors="coerce")
    now = pd.Timestamp.now(tz="UTC")
    d = d[d.t >= now - pd.Timedelta(hours=24)]
    bad = []
    fixed = {}   # 2026-12-03: 直した場所は、直した時刻より前の失敗を数えない (直した後も24時間ずっと NG のまま、台帳に再び載っていた)
    try:
        iss = pd.read_csv(J("journal", "issues.csv"), dtype=str)
        iss = iss[iss.status.fillna("").str.contains("修正") & iss.resolved_utc.notna()]
        for w in d["where"].unique():
            m = iss[iss.detail.fillna("").str.contains(w, regex=False)]
            if len(m):
                fixed[w] = pd.to_datetime(m.resolved_utc, utc=True, errors="coerce").max()
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("hunt:c_quiet_fixed", _qe)
    for w, g in d.groupby("where"):
        if w in fixed and pd.notna(fixed[w]):
            g = g[g.t > fixed[w]]
            if g.empty:
                continue
        hours = g.t.dt.floor("h").nunique()
        if hours >= 12 and (g.t >= now - pd.Timedelta(hours=2)).any():
            bad.append(f"{w}: 24時間のうち {hours}時間で失敗 ({g['sample'].dropna().iloc[-1] if g['sample'].notna().any() else '内容なし'})")
    return not bad, ("黙って止まっている疑い: " + " / ".join(bad[:6])) if bad else f"黙った失敗 24時間で {d['where'].nunique()}か所・続けて失敗している場所なし"


def _fake_bars(now: int, jump: float = 0.0):
    import random
    rnd = random.Random(2)
    px, bars = 160.0, []
    for i in range(5 * 1440, -1, -1):
        t = now - i * 60
        o = px
        px += rnd.gauss(0, 0.004) + (jump / 30 if i < 30 else 0)
        bars.append((t, o, max(o, px) + 0.002, min(o, px) - 0.002, px))
    return bars


def c_event_paths(h=None):
    """重要指標の前後のレポート・指標の結果のシミュレーション・急変の15分後のレポートの通し試験 (M026 と同じく、たまにしか通らない道)。
    作った指標の予定と値動きを本物の関数に通し、通知が作られて最後まで終わるかを確かめる (送らない・記録は試験用の場所)"""
    from . import calendar as cal, event_report as er, eventsim as es, specialists as sp, quiet as _q
    now = int(time.time()) // 60 * 60
    keep = (cal.events, er._ai, sp.headlines, es.PATH)
    qkeep = {k: list(v) for k, v in _q._C.items()}
    bad = []

    def fake_events(at):
        return lambda impacts=("High", "Medium"), currencies=("USD", "JPY"): [
            {"time": pd.Timestamp(at, unit="s", tz="UTC"), "title": "試験の指標", "title_en": "Test", "impact": "High", "emoji": "🔴",
             "country": "USD", "forecast": "1.0", "previous": "0.9"}]
    try:
        er._ai = lambda prompt: {}
        sp.headlines = lambda *a, **k: []
        es.PATH = os.path.join(tempfile.mkdtemp(), "eventsim.csv")
        for name, fn, at, st in (("指標の前のレポート", er.pre, now + 12 * 60, {}),
                                 ("指標の後のレポート", er.post, now - 20 * 60, {}),
                                 ("急変の15分後のレポート", er.shock_followup, now - 3600 * 5, {"shock": {"t": now - 20 * 60, "dir": "急騰", "z": 5.0}}),
                                 ("指標の結果のシミュレーション", lambda b, n, s: es.run(b, n), now - 70 * 60, {})):
            cal.events = fake_events(at)
            try:
                m = fn(_fake_bars(now, 0.3), now, st)
            except Exception as e:
                bad.append(f"{name}で止まる: {type(e).__name__} {str(e)[:60]}")
                continue
            if not m:
                bad.append(f"{name}が作られない")
    finally:
        cal.events, er._ai, sp.headlines, es.PATH = keep
        _q._C.clear(); _q._C.update(qkeep)
    return not bad, " / ".join(bad) or "作った指標の予定・急変で、指標の前後・急変の15分後のレポートと指標のシミュレーションが最後まで作られた"


def _open_hours(a: pd.Timestamp, b: pd.Timestamp) -> float:
    """a〜b のうち、為替市場が開いていた時間 (時間)。15分きざみで数える"""
    from . import market
    if b <= a:
        return 0.0
    ts = pd.date_range(a, b, freq="15min")
    return sum(market.is_open(t.to_pydatetime()) for t in ts) * 0.25


def c_checks_ran(h=None):
    """点検そのものが全部動いているか: 毎時の点検の各項目が2時間以内に、毎晩の点検の各項目が30時間以内に記録されているか。
    『点検部隊が一部の項目を黙って飛ばしている』を見つける (点検の一覧は inspector.LIGHT・DEEP から毎回読む)"""
    from . import inspector as I
    p = J("journal", "inspector.csv")
    if not os.path.exists(p):
        return False, "点検の記録が無い"
    a = pd.read_csv(p, usecols=["time_utc", "check"])
    a["t"] = pd.to_datetime(a.time_utc, utc=True, errors="coerce")
    last = a.groupby("check").t.max()
    now = pd.Timestamp.now(tz="UTC")
    bad = []
    for names, hrs in ((I.LIGHT, 2), (I.DEEP, 30)):
        for n in names:
            if n == "点検そのものが動いているか":
                continue
            # 市場が閉まっている間 (週末) は点検も止まる決まりなので、開いていた時間だけで数える (2026-12-05: 土曜に『動いていない』と誤って載せた #127)
            if n not in last or _open_hours(last[n], now) > hrs:
                when = "記録なし" if n not in last else f"最後は {(last[n] + pd.Timedelta(hours=9)):%m/%d %H:%M} (日本時間)"
                if n in last:     # 記録が1つも無い項目は、追加したばかり (次の点検で記録される)。毎回の点検は例外も記録するので黙って抜けることはない
                    bad.append(f"{n}: {when}")
    return not bad, ("動いていない点検: " + " / ".join(bad)) if bad else f"点検 {len(I.LIGHT) + len(I.DEEP)}項目がすべて決まった間隔で動いている"


def _rows(f):
    p = J("journal", f)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return sum(1 for _ in fh)


def c_record_loss(h=None):
    """行を足すだけの記録が減っていないか・見張りの取引が決済の記録なしに消えていないか (前回の点検との比較)"""
    from . import positions
    try:
        snap = json.load(open(SNAP))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("hunt:285", _qe)
        snap = {}
    bad = []
    # 2026-12-01: 行数の比べ方は、別の実行 (別の取り出し) の数と比べて誤検知した (行は消えていなかった)。
    # → 前回の点検で見た最後の300行の『中身』(短い指紋) が、今のファイルにすべてあるかで確かめる (行の書き換え・上書きも見つかる)
    import hashlib
    fp = lambda s: hashlib.md5(s.rstrip("\r\n").encode()).hexdigest()[:10]
    rows, hashes = {}, {}
    for f in sorted(set(APPEND_ONLY) | {os.path.basename(p) for p in _journal_csvs()} - set(REWRITTEN)):
        p = J("journal", f)
        if not os.path.exists(p):
            rows[f] = None
            continue
        lines = open(p, encoding="utf-8", errors="replace").read().splitlines()
        rows[f] = len(lines)
        from collections import Counter
        now_cnt = Counter(fp(x) for x in lines)          # 同じ中身の行が何行もある記録があるので、数でくらべる
        # 覚えるのは30分以上前の行だけ (2026-12-02: 続けて動いた2つの点検で、先の回の『まだ保存していない自分の行』を後の回が『消えた』と誤報した)
        cut = f"{pd.Timestamp.now(tz='UTC') - pd.Timedelta(minutes=30):%Y-%m-%d %H:%M}"
        old_enough = [x for x in lines[1:] if not (x[:4].isdigit() and x[:16] > cut)]
        hashes[f] = [fp(x) for x in old_enough[-300:]]
        old = snap.get("hashes", {}).get(f)
        if old:
            miss = [h for h, n in Counter(old).items() if now_cnt.get(h, 0) < n]
            if miss:
                bad.append(f"{f}: 前回あった行のうち {len(miss)}行が無くなった・書き換わった")
        if snap.get("rows", {}).get(f) and rows[f] is None:
            bad.append(f"{f} が無くなった")
    raw = json.load(open(positions.PATH)) if os.path.exists(positions.PATH) else []
    ids = {p["id"] for p in raw}
    closed = set()
    if os.path.exists(positions.CLOSED):
        closed = {ln.split(",", 1)[0] for ln in open(positions.CLOSED)}
    if os.path.exists(positions.UREG):
        closed |= {r["id"] for r in csv.DictReader(open(positions.UREG)) if r["event"] == "close"}
    gone = [i for i in snap.get("positions", []) if i not in ids and i not in closed]
    if gone:
        bad.append("見張りの一覧から決済の記録なしに消えた取引: " + ", ".join(gone))
    os.makedirs(os.path.dirname(SNAP) or ".", exist_ok=True)
    json.dump({"rows": rows, "hashes": hashes, "positions": sorted(ids), "time": time.time()}, open(SNAP, "w"))
    return not bad, " / ".join(bad) or "記録の消え方に異常なし (行を足すだけの記録は減っていない・取引は決済の記録とともに閉じている)"


def c_reconcile(h=None):
    """送った合図 → 見張り → 決済 の突き合わせ (直近7日)。途中で途切れた合図・出どころの無い見張りを探す"""
    from . import positions
    bad = []
    now = pd.Timestamp.now(tz="UTC")
    try:
        sg = pd.read_csv(J("journal", "signals.csv"))
        sg["t"] = pd.to_datetime(sg.time_utc, utc=True)
        live = json.load(open(J("config", "live.json"))).get("notify", [])
        sent = sg[(sg.sent.astype(str) == "True") & (sg.t >= now - pd.Timedelta(days=7)) & sg.key.isin(live)]
        raw = json.load(open(positions.PATH)) if os.path.exists(positions.PATH) else []
        cl = pd.read_csv(positions.CLOSED, dtype=str) if os.path.exists(positions.CLOSED) else pd.DataFrame(columns=["id", "opened"])
        known = [(p["key"], p["opened"]) for p in raw] + [(str(r.id).split("-")[0], pd.Timestamp(r.opened, tz="UTC").timestamp())
                                                           for r in cl.itertuples() if str(r.opened) not in ("", "nan")]
        for r in sent.itertuples():
            if r.key == "TF":
                continue     # 流れ買いは『保有中の目安』の再通知があり、見張りは最初の1回だけ
            t = r.t.timestamp()
            if not any(k == r.key and abs(o - t) < 30 * 60 for k, o in known):
                bad.append(f"送った合図 {r.time_utc} {r.key} が見張りにも決済の記録にも無い")
        u_ids = set()
        if os.path.exists(positions.UREG):
            u_ids = {x["id"] for x in csv.DictReader(open(positions.UREG)) if x["event"] == "register"}
        sig_t = [(r.key, r.t.timestamp()) for r in sg[sg.sent.astype(str) == "True"].itertuples()]
        # 2026-12-09: 組織E (OP) の紙の上の見張りは『記録のみ(組織E 見張り)』で記録される。『記録のみ』で始まるもの全部と突き合わせる (誤った NG だった)
        # 2026-12-04: 同じ向きを見張り中の合図は通知せず、記録だけで紙の上の見張り (silent) をする → その見張りは『記録のみ(保有中)』の合図と突き合わせる
        sig_hold = [(r.key, r.t.timestamp()) for r in sg[sg.verdict.astype(str).str.startswith("記録のみ")].itertuples()] if "verdict" in sg.columns else []
        for p in raw:
            if p["key"] == "U":
                if p["id"] not in u_ids and p["opened"] > 1796083200:      # 2026-12-01 以降の登録は記録があるはず
                    bad.append(f"見張りの {p['id']} に登録の記録が無い")
            elif p["key"] != "TF" and not any(k == p["key"] and abs(o - p["opened"]) < 30 * 60 for k, o in (sig_t + sig_hold if p.get("silent") else sig_t)):
                bad.append(f"見張りの {p['id']} に、もとの合図の記録が無い")
        # 二重の決済・二重の通知 (M027: 待たされた5分監視が古い記録で始まり、同じ損切りを2回通知した)。直した後 (12/2 04:00 UTC) から数える
        since = pd.Timestamp("2026-12-02 04:00", tz="UTC")
        if os.path.exists(positions.UREG):
            lg = pd.read_csv(positions.UREG, dtype=str)
            lg = lg[(lg.event == "close") & (pd.to_datetime(lg.time_utc, utc=True) >= since)]
            d = lg.id[lg.id.duplicated()].unique()
            if len(d):
                bad.append("同じ取引の決済が2回記録された: " + ", ".join(d[:4]))
        nl = J("journal", "notify_log.csv")
        if os.path.exists(nl):
            n = pd.read_csv(nl, dtype=str).dropna()
            n["t"] = pd.to_datetime(n.time_utc, utc=True, errors="coerce")
            n = n[n.t >= max(since, now - pd.Timedelta(days=7))].sort_values("t")
            dup = [f"{r.time_utc} {r.title[:30]}" for _, g in n.groupby("title") for r, dt in zip(g.itertuples(), g.t.diff())
                   if pd.notna(dt) and dt <= pd.Timedelta(minutes=3) and ("損切り" in r.title or "利確" in r.title or "決済" in r.title)]
            if dup:
                bad.append("同じ決済の通知を続けて2回送った: " + " / ".join(dup[:3]))
    except Exception as e:
        bad.append(f"突き合わせができない ({type(e).__name__} {str(e)[:60]})")
    return not bad, " / ".join(bad[:6]) or "送った合図・見張り・決済の記録はつながっている (二重の決済・通知もない)"


def c_watch_canary(h=None):
    """見張りの通し試験: 試験用の取引を本物の見張りの関数 (positions.check) に通し、引き上げ・決済の通知と決済の記録が出るか"""
    from . import positions as P
    keep = (P.PATH, P.CLOSED, P.UREG)
    from . import quiet as _q
    qkeep = {k: list(v) for k, v in _q._C.items()}      # 試験の中の失敗は『黙った失敗』に数えない
    tmp = tempfile.mkdtemp()
    try:
        P.PATH, P.CLOSED, P.UREG = tmp + "/p.json", tmp + "/c.csv", tmp + "/u.csv"
        t0 = int(time.time()) - 3 * 3600
        P.save([])
        P.add(1, 150.00, 149.80, 150.60, "U", t0, atr=0.05)
        # 値段: 150.00 → 150.30 (1R を超えて最高値) → 149.90 (引き上げた損切りより下)
        bars = [(t0 + 60 * k, 150.0 + 0.002 * k, 150.0 + 0.002 * k + 0.01, 150.0 + 0.002 * k - 0.01, 150.0 + 0.002 * k) for k in range(1, 151)]
        bars += [(t0 + 60 * (151 + k), 150.3 - 0.01 * k, 150.3 - 0.01 * k + 0.005, 150.3 - 0.01 * k - 0.005, 150.3 - 0.01 * k) for k in range(1, 41)]
        msgs = P.check(bars[:150], save_state=True)
        raised = any("引き上げ" in m[0] for m in msgs)
        msgs2 = P.check(bars, save_state=True)
        closed = any(("決済" in m[0]) or ("損切り" in m[0]) for m in msgs2)
        rec = os.path.exists(P.CLOSED) and any(ln.startswith("U-") for ln in open(P.CLOSED))
        left = P.load()
        bad = [x for x, ok in (("損切りの引き上げの通知が出ない", raised), ("決済の通知が出ない", closed),
                               ("決済の記録が残らない", rec), ("決済した取引が見張りに残っている", not left)) if not ok]
        return not bad, " / ".join(bad) or "試験用の取引で、引き上げ・決済の通知と決済の記録が出た"
    except Exception as e:
        return False, f"見張りの通し試験が失敗: {type(e).__name__} {str(e)[:80]}"
    finally:
        P.PATH, P.CLOSED, P.UREG = keep
        P.RESTORED.clear()
        _q._C.clear(); _q._C.update(qkeep)


def _tail(f, n=15, since_h=24, maxc=900):
    p = J("journal", f)
    if not os.path.exists(p):
        return "(なし)"
    d = pd.read_csv(p, dtype=str)
    if "time_utc" in d:
        d = d[pd.to_datetime(d.time_utc, utc=True, errors="coerce") >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=since_h)]
    if f == "inspector.csv" and "ok" in d:
        d = d[d.ok.astype(str) == "False"]          # 点検の結果は NG だけ (量を抑える)
    if f == "positions_log.csv":
        d = d[[c for c in ("time_utc", "id", "event") if c in d]]   # 中身の JSON は長く、数行しか渡せなくなるので省く
    # 新しい方を残す。行の途中で切らず、見出しの行は必ず付ける
    # (2026-12-02: 文字数で切っていたため先頭の行が途中から始まり、AI が『CSV が壊れている』と誤って指摘した)
    lines = d.tail(n).to_csv(index=False).splitlines()
    head, keep, size = lines[0], [], len(lines[0])
    for ln in reversed(lines[1:]):
        if size + len(ln) + 1 > maxc and keep:
            break
        keep.insert(0, ln); size += len(ln) + 1
    return "\n".join([head] + keep)


AI_GATE = os.getenv("FX_AI_GATE", "state/ai_review_gate.json")
AI_FORCE_H = 6      # 記録に変化が無くても、これより長く見直していなければ呼ぶ


def _events_fp() -> str:
    """見直しの材料になる出来事の記録 (通知・合図・見張り・決済・登録・速報) の指紋。点検の結果そのもの (inspector.csv) は入れない"""
    import hashlib
    hs = hashlib.sha1()
    for f in ("notify_log.csv", "signals.csv", "closed.csv", "positions_log.csv", "news_alerts.csv", "positions.json"):
        p = J("journal", f)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                fh.seek(0, 2); n = fh.tell(); fh.seek(max(0, n - 4000))
                hs.update(f.encode() + str(n).encode() + fh.read())
    return hs.hexdigest()


def c_ai_review(h=None):
    """AI の全体の見直し: 決まった項目ではなく、矛盾・抜け・止まり・おかしな数字を探す。根拠の無い指摘は捨てる。
    2026-12-09 利用者の案『各部分が動いたら信号を1つ出し、それで判断して点検のリソースを節約』:
    毎時 AI を2回呼んでいたが、同じ記録を何度も見直していた (Groq の枠を議論・速報と取り合い、議論の約8割が失敗していた)。
    → 心拍 (heartbeat) がすべて正常で、前回の見直しが成功していて、出来事の記録に変化が無く、6時間以内なら AI を呼ばない。
    どれか1つでも違えば今までどおり呼ぶ (止まり・失敗・新しい出来事は必ず見直すので、見つける力は減らさない)"""
    from .org import groq
    from . import positions, heartbeat
    fp = _events_fp()
    try:
        g = json.load(open(AI_GATE))
    except Exception:
        g = {}
    stale = heartbeat.stale()
    age_h = (time.time() - g.get("ok_t", 0)) / 3600
    if not stale and g.get("fp") == fp and g.get("last_ok") and age_h < AI_FORCE_H:
        return True, f"心拍はすべて正常・前回の見直し ({age_h:.1f}時間前・成功) から出来事の記録に変化なし。AI を呼ばずに済ませた (6時間ごとには必ず呼ぶ)"
    raw = json.load(open(positions.PATH)) if os.path.exists(positions.PATH) else []
    bundle = "\n\n".join([
        "## 記録の約束 (誤検知を防ぐ)\n- positions_log.csv の time_utc は『書いた時刻』。実際の決済の時刻は closed.csv の closed (と close の closed_utc)。"
        "12/01 08:43 の TL-1796092200・TLB-1796092200 の close は、見張りから消えた取引 (M023) を後から閉じた記録で、実際の決済は 04:07\n"
        "- groq_usage.csv の remaining 列は 12/01 に追加 (古い行は空)\n"
        "- 同じ時刻に同じ題の『損切りの引き上げ』が並ぶのは、あなたの取引と組織の合図が同じ値段で入った時 (12/01 13:04 の2通がそれ。以後は題に【あなたの取引】等が付く)\n"
        "- 12/01 23:15 の『📰 速報 (重要度3) USD/JPY 160.764』2行は別のニュース (植田総裁の講演と160円割れ)。12/02 以降は題に話題が付く\n"
        "- 記録の行の順番は時刻順とは限らない (同時に動いた仕事の記録を合わせるため。00:21 の後に 00:20 が来ることがある)。時刻の逆転は問題ではない\n"
        "- ここに載せた記録は、新しい方の一部だけ。資料に見えない行を『記録が無い』と言わない (確かめられないことは指摘しない)\n"
        "- 見張り中の取引 (positions.json) はまだ決済していないので closed.csv に無いのが正常。TF-1794794400 は 11/16 からの長期の流れ買い (期限 2027年)\n"
        "- 『✅ 統括AI: 問題が解決しました』は解決した問題ごとに1通送る (同じ題が何度も並ぶのは正常)\n"
        "- 12/02 02:36 と 02:37 の同じ取引の close 2回・損切りの通知2回は M027 (修正済み。以後は点検の突き合わせが見張る)",
        "## 直近24時間に送った通知 (notify_log.csv)", _tail("notify_log.csv", 40),
        "## 直近24時間の合図 (signals.csv)", _tail("signals.csv"),
        "## 見張り中の取引 (positions.json)", json.dumps([{k: q.get(k) for k in ("id", "side", "entry", "stop", "expire", "silent")} for q in raw], ensure_ascii=False)[:900],
        "## 直近の決済 (closed.csv)", _tail("closed.csv", 10, 24 * 7),
        "## 取引の登録・決済の記録 (positions_log.csv)", _tail("positions_log.csv", 15, 24 * 7),
        "## 点検部隊の直近の結果 (inspector.csv)", _tail("inspector.csv", 40, 3),
        "## ボスの未解決の台帳 (issues.csv)", _tail("issues.csv", 10, 24 * 30),
        "## 速報 (news_alerts.csv)", _tail("news_alerts.csv", 6, 24, 600)])
    # 2026-12-02 ボスの台帳: 記録をまとめて渡す量が大きくなりすぎ、Groq に断られていた (413: 1分あたりの量の上限 6〜8千トークン)。
    # → 各記録は新しい方から決まった量だけ、全体は 5000字まで
    bundle = bundle[:3200]      # 2026-12-10 5000 → 3200: Groq の1分あたりの上限 (約6千トークン) を指示と合わせて超え、429 で毎回断られていた
    _prompt = ("あなたは FX の通知システムの点検係。決まった項目の確認ではなく、次の記録全体から『おかしな所』を探す: "
                      "記録どうしの矛盾 (合図を送ったのに見張りが無い、決済したのに見張りに残る、時刻の順番がおかしい)、"
                      "抜け (あるはずの通知・記録が無い)、止まり (更新されていない)、ありえない数字 (値段・pips・回数)、同じ通知の繰り返し。"
                      "推測は書かず、根拠になるファイル名と行の値を必ず書く。見つからなければ空。JSON だけ: "
                      '{"problems": [{"what": "60字以内", "evidence": "ファイル名と値 80字以内"}]}\n\n' + bundle)
    r, who = groq.ask("点検の全体の見直し", _prompt)

    def _gate(ok_):
        try:
            os.makedirs(os.path.dirname(AI_GATE) or ".", exist_ok=True)
            json.dump({"fp": fp, "last_ok": ok_, "ok_t": time.time() if ok_ else g.get("ok_t", 0)}, open(AI_GATE, "w"))
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("hunt.ai_gate", _qe)
    if r is None:
        # 2026-12-10 利用者『AI 全体の見直しは問題が起こらないように』:
        # ① Groq のモデルが少しの間休んでいるだけなら (5分以内)、明けるのを待って1回やり直す
        try:
            rest = [u - time.time() for u in groq._load().get("exhausted", {}).values() if u > time.time()]
            if rest and min(rest) <= 300:
                time.sleep(min(rest) + 5)
                r, who = groq.ask("点検の全体の見直し", _prompt)
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("hunt.ai_review_wait", _qe)
    if r is None:
        _gate(False)      # 失敗した時は次の回に必ずやり直す
        # ② 1回呼べなかっただけでは NG にしない。最後の成功から6時間を過ぎても呼べない時だけ NG (見直しが本当に止まっている)
        last_h = (time.time() - g.get("ok_t", 0)) / 3600
        if g.get("ok_t") and last_h < AI_FORCE_H:
            return True, f"今回は AI を呼べなかった (Groq・Gemini とも混んでいる)。最後の見直しの成功は {last_h:.1f}時間前で、6時間までは次の回にやり直す"
        return False, f"AI の全体の見直しを {'一度も' if not g.get('ok_t') else f'{last_h:.0f}時間'}呼べていない (Groq・Gemini とも)"
    _gate(True)
    probs = [p for p in (r.get("problems", []) if isinstance(r, dict) else []) if str(p.get("evidence", "")).strip()]
    # 2026-12-01 ボスの台帳: 『決済済みの TL が見張りに残る』と言いながら、根拠に挙げた見張りの取引は別の TF だった (誤検知)。
    # → ① 根拠に書いた取引の番号・値が記録に実在するか機械で確かめる ② 別の AI の呼び出しで、指摘が根拠と食い違っていないか確かめ直す
    import re as _re
    cand = [p for p in probs[:6] if not any(i not in bundle for i in _re.findall(r"[A-Z]{1,3}-\d{9,}", str(p.get("evidence", ""))))]
    kept = []
    if cand:
        # 2026-12-02 ボスの台帳: 指摘を1件ずつ確かめると短い時間に何回も呼び、1分あたりの量の上限 (429) に当たっていた → まとめて1回で確かめる
        time.sleep(20)
        lst = "\n".join(f"{i}. 指摘: {p.get('what', '')} / 根拠: {p.get('evidence', '')}" for i, p in enumerate(cand))
        v, _ = groq.ask("点検の全体の見直し",
                        "次の『指摘』それぞれが、『根拠』と記録から本当に言えるか、厳しく確かめる。根拠の中の取引の番号が指摘と同じ取引を指しているか、"
                        "時刻・値・状態が指摘どおりか、同じ時刻の2行が本当に同じ内容かを見る。少しでも食い違えば false。"
                        'JSON だけ: {"checks": [{"no": 番号, "ok": true/false, "why": "30字以内"}]}\n\n' + lst + f"\n\n記録:\n{bundle[:2500]}")
        oks = {int(c.get("no", -1)) for c in (v.get("checks", []) if isinstance(v, dict) else []) if c.get("ok") is True}
        kept = [p for i, p in enumerate(cand) if i in oks]
    probs = kept
    return not probs, (" / ".join(f"要確認 (AI {who}): {p.get('what', '')} [根拠 {p.get('evidence', '')}]" for p in probs[:4])
                       or f"AI ({who}) の全体の見直しで矛盾・抜けは見つからず")


def c_org2_isolation(h=None):
    """組織2以降 (fxpred/org2plus.py) が組織1に影響していないか (2026-12-03 利用者の条件: 既存のものに影響が無ければ)。
    組織1の判断の記録を読んでいない・通知していない・値段を取りに行っていない・5分監視とは別のプロセス"""
    src = open(J("fxpred", "org2plus.py"), encoding="utf-8").read()
    code = src.split('"""', 2)[-1]          # 説明文は除く
    bad = [w for w in ("signals.csv", "positions", "boss.csv", "org.csv", "quick_ai", "levels.json", "notify", "discord", "yfinance", "urlopen", "groq", "gemini", "live_tl", "scan")
           if w in code]
    wf = open(J(".github", "workflows", "fx-quick.yml"), encoding="utf-8").read()
    sep = "python -m fxpred.org2plus ||" in wf
    msgs = []
    if bad:
        msgs.append("組織2以降のコードが組織1のもの・外の取得・通知を使っている: " + ", ".join(bad))
    if not sep:
        msgs.append("組織2以降が5分監視と別のプロセス (失敗しても続ける形) で動いていない")
    if msgs:
        return False, " / ".join(msgs)
    n = 0
    if os.path.exists(J("journal", "org2plus.csv")):
        n = len(pd.read_csv(J("journal", "org2plus.csv")))
    return True, f"組織2以降は組織1から切り離されている (共有の15分足・1分足だけを読み、通知しない)。記録 {n}件"
