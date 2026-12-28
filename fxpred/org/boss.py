"""統括AI (組織の最上位・利用者の指示 2026-11-27: 会議のまとめ役が暴走しているように見える。監査と点検部隊が弱い)。
会議のまとめ役の結論を最後に確かめ、決まりに合わなければ覆す。監査AI・点検部隊は統括AIに直接報告する。
判断は決まり (下の B1〜B6) で行う。AI (Groq/Gemini の無料枠) はボスの説明の1行と、見落としの指摘だけ (判断は変えない)。

B1 点検部隊が売買の判断に関わる問題を見つけている → 停止 (新しく入らない・合図を送らない)
B2 リスク統括が「警戒」 → 停止
B3 方向の根拠が1人の意見だけ (監査AI: 6割以上を1人が占める) → 向きを取り消す (様子見)
B4 方向が大きな流れと逆で、1時間・4時間・日足の向きがそろって流れの側にある → 向きを取り消す (11/27 の売り寄りの形)
B5 会議のまとめ役の直近4週間の成績 (向きを出した時の24時間後の当たり) が、20回以上で5割未満 → 向きを取り消す (成績が戻るまで)
B6 合図は「検証済みの作戦 (config/live.json)」かつ「最終関門 (signal_audit.gate) を通った」ものだけ承認。
   会議のまとめ役の向きと合図が逆でも、検証済みの作戦を優先する (ただし注意を書く)"""
import json
import os

import numpy as np
import pandas as pd
from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
LOG = os.path.join(ROOT, "journal", "boss.csv")


def supervisor_record(days=28) -> dict:
    """会議のまとめ役 (方向の会議) の成績: 向きを出した時 (|強さ|≥0.25) の24時間後の当たり"""
    try:
        o = pd.read_csv(os.path.join(ROOT, "journal", "org.csv"), usecols=["time_utc", "price", "overall"])
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("org.boss:27", _qe)
        return {"n": 0, "hit": None}
    o["t"] = pd.to_datetime(o.time_utc, utc=True)
    o = o.sort_values("t").drop_duplicates("t")
    s = o.set_index("t").price
    o = o[o.t >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)]
    o = o[o.t + pd.Timedelta(hours=24) <= s.index[-1]]
    o = o[o.overall.abs() >= 0.25]
    if o.empty:
        return {"n": 0, "hit": None}
    f = np.array([s.asof(t + pd.Timedelta(hours=24)) for t in o.t]) - o.price.values
    hit = float((np.sign(o.overall.values) == np.sign(f)).mean())
    return {"n": int(len(o)), "hit": hit}


def _trend_view(h: pd.DataFrame) -> tuple[int, list[str]]:
    """大きな流れ (20日平均の向き) と、1時間・4時間・日足の平均線の向き。そろっていれば その向き (+1/-1)、でなければ 0"""
    up = bool(h.trend_up.iat[-1]) if "trend_up" in h else bool(h.Close.ewm(span=480).mean().diff(24).iat[-1] > 0)
    c = h.Close
    tf = {"1時間": c, "4時間": c.resample("4h").last().dropna(), "日足": c.resample("1D").last().dropna()}
    sides = {k: (1 if x.ewm(span=20).mean().iat[-1] > x.ewm(span=50).mean().iat[-1] else -1) for k, x in tf.items()}
    big = 1 if up else -1
    agree = all(v == big for v in sides.values())
    return (big if agree else 0), [f"大きな流れ {'上' if up else '下'}"] + [f"{k} {'上' if v == 1 else '下'}" for k, v in sides.items()]


def review(res: dict, h: pd.DataFrame) -> dict:
    """会議のまとめ役の結論 (meeting.final の res) を確かめる。res に boss を足し、必要なら結論を覆す"""
    reasons, overrides = [], []
    verdict = "承認"
    direction = int(np.sign(res.get("overall", 0))) if abs(res.get("overall", 0)) >= 0.25 else 0
    # B1・B2: 止める
    blk = res.get("inspector_block") or []
    if blk:
        verdict = "停止"; overrides.append("点検部隊の報告: " + blk[0][:60])
    if res.get("risk", {}).get("level") == "警戒":
        verdict = "停止"; overrides.append("リスク統括が警戒")
    # B3: 1人の意見だけ
    if direction and any("1人の意見でほぼ決まっている" in x for x in res.get("audit", [])):
        direction = 0; overrides.append("方向の根拠が1人の意見だけ (監査AIの報告)")
    # B4: 流れと逆
    tv, tv_txt = _trend_view(h)
    if direction and tv and direction != tv:
        direction = 0; overrides.append("方向が大きな流れと逆で、1時間・4時間・日足もそろって流れの側 (" + " / ".join(tv_txt) + ")")
    # B5: 会議のまとめ役の成績
    rec = supervisor_record()
    from . import mode
    if mode.simple() and direction:
        direction = 0; overrides.append("方向の会議は休止中 (統廃合後は採点だけ。向きは出さない)")
    if direction and rec["n"] >= 20 and rec["hit"] is not None and rec["hit"] < 0.5:
        direction = 0; overrides.append(f"会議のまとめ役の直近4週間の向きの当たりが {rec['hit']:.0%} ({rec['n']}回) で5割未満")
    # 合図
    sig = res.get("market", {}).get("signal")
    if verdict != "停止" and sig is not None:
        reasons.append("合図は検証済みの作戦だけ承認 (最終関門で確認)")
    if not overrides:
        reasons.append("決まりに反する点なし")
    word = {1: "買い寄り", -1: "売り寄り", 0: "向きなし (様子見)"}[direction]
    if verdict != "停止" and overrides:
        verdict = "修正"        # 会議のまとめ役の結論を覆した
    if verdict == "停止":
        concl = "新しく入らない (" + " / ".join(overrides)[:80] + ")"
    elif mode.simple():
        concl = ("作戦の合図あり (" + str(res.get("market", {}).get("text", ""))[:50] + ")") if sig is not None else "様子見 (検証済みの作戦の合図なし)"
    elif overrides and res.get("verdict") in ("買い寄り", "売り寄り") and direction == 0:
        concl = f"様子見 (会議のまとめ役の『{res.get('verdict')}』を取り消し: {overrides[-1][:60]})"
    else:
        concl = res.get("conclusion", "")
    risk_names = sorted({who for who, _ in res.get("risk", {}).get("items", [])})
    out = {"risk_names": risk_names, "risk_heavy": res.get("risk", {}).get("heavy", []), "verdict": verdict, "direction": direction, "word": word, "overrides": overrides, "reasons": reasons,
           "record": rec, "trend": tv_txt, "conclusion": concl}
    return out


def line(b: dict) -> str:
    rec = b.get("record", {})
    oi = open_issues()
    r = f"会議のまとめ役の成績 {rec['hit']:.0%} ({rec['n']}回)" if rec.get("hit") is not None else "会議のまとめ役の成績はまだ集計中"
    return (f"👑 統括AI: {b['verdict']}・{b['word']}"
            + ("".join(f"\n　・覆した理由: {x}" for x in b["overrides"]) if b["overrides"] else "")
            + f"\n　・{r}"
            + (("\n　・未解決の問題: " + " / ".join(oi[:4])) if oi else ""))


def log(b: dict, res: dict):
    row = {"time_utc": f"{pd.Timestamp.now(tz='UTC').floor('30min'):%Y-%m-%d %H:%M}", "supervisor": res.get("verdict", ""),
           "supervisor_overall": round(float(res.get("overall", 0)), 3), "boss": b["verdict"], "direction": b["direction"],
           "overrides": " / ".join(b["overrides"])[:300], "risk_names": "|".join(b.get("risk_names", [])), "risk_heavy": "|".join(b.get("risk_heavy", [])), "record_hit": b["record"].get("hit"), "record_n": b["record"].get("n")}
    old = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame()
    if len(old) and (old.time_utc == row["time_utc"]).any():
        return
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    _jlog.append(LOG, pd.DataFrame([row]))


# ---------------------------------------------------------------- 未解決の問題の管理 (2026-11-27 利用者の指摘 K006)
# 点検部隊の NG を台帳 (journal/issues.csv) に載せ、直るまで追いかける。放置させないのが統括AIの仕事。
#  初めての NG → すぐ知らせる / 6時間たっても直らない → 6時間ごとに督促 / 24時間以上 → 『🛑 未解決』として毎回の報告の先頭に出し続ける
#  直ったら (OK に戻ったら) 解決として記録し、知らせる。Claude は作業の最初にこの台帳の未解決を確かめる (CLAUDE.md)
ISSUES = os.path.join(ROOT, "journal", "issues.csv")
COLS = ["check", "first_utc", "last_utc", "count", "detail", "status", "resolved_utc", "last_notice_utc", "ok_streak"]
# 2026-12-09 利用者『保守部がミスしても自分を正当化して直さない』: 1回 OK になっただけでは閉じない。続けて CLOSE_AFTER 回 OK で初めて解決にする。
# 知らせる前に消えた NG も、原因は未確認と明記して閉じる (『1回だけの NG・知らせる前に直った』で黙って消さない)
CLOSE_AFTER = 3


def _load_issues() -> pd.DataFrame:
    try:
        d = pd.read_csv(ISSUES, dtype=str).fillna("")
        for c in COLS:
            if c not in d:
                d[c] = "0" if c == "ok_streak" else ""
        d = d[COLS].astype(str)
        # 同じ点検の『未解決』が複数行になっていたら最後の1行だけ残す (2026-11-30: 監視と毎時の分析の保存がぶつかって3行になっていた)
        op = d[d.status == "未解決"]
        dup = op.index[op.duplicated("check", keep="last")]
        d.loc[dup, ["status", "resolved_utc"]] = ["重複 (まとめた)", pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")]
        return d
    except Exception:
        return pd.DataFrame(columns=COLS, dtype=str)


# 点検の NG の『新しい問題・督促・解決』の Discord 通知。2026-12-07 に一度止めたが、利用者の訂正で戻した
# (止めるのは Claude が自動で起動して台帳を直す予定の作業だけ。問題の追いかけと通知は続ける)
NOTIFY_ISSUES = True
# すぐ知らせる点検 (売買・見張りに直接関わる。1回の NG でも知らせる)
URGENT_CHECKS = ("見張り中の取引", "利用者の取引の見張り", "損切り・利確の向き", "合図と作戦の条件", "部品の生存確認", "見張りの通し試験", "合図・見張り・決済の突き合わせ")


def _recurrences(d: pd.DataFrame, check: str, now: pd.Timestamp, exclude=None) -> int:
    """直近14日に同じ点検で『解決』として閉じた回数"""
    try:
        m = (d.check == check) & d.status.astype(str).str.startswith("解決")
        if exclude is not None:
            m &= d.index != exclude
        t = pd.to_datetime(d.resolved_utc[m], utc=True, errors="coerce")
        return int((t >= now - pd.Timedelta(days=14)).sum())
    except Exception:
        return 0


def _need(d: pd.DataFrame, check: str, now: pd.Timestamp, i=None) -> int:
    """閉じるのに要る『続けて OK』の回数。再発するほど増やす (3 → 6 → 9 → 12 が上限)"""
    return min(CLOSE_AFTER * (1 + _recurrences(d, check, now, i)), 12)


def track_issues(rows: list[dict], deep=False, dry=False) -> list[tuple[str, str, str]]:
    now = pd.Timestamp.now(tz="UTC")
    d = _load_issues()
    msgs, new, nag, fixed = [], [], [], []
    for r in rows:
        openm = (d.check == r["check"]) & (d.status == "未解決")
        if not r["ok"]:
            if openm.any():
                i = d.index[openm][-1]
                d.loc[i, "ok_streak"] = "0"
                d.loc[i, ["last_utc", "detail"]] = [f"{now:%Y-%m-%d %H:%M}", str(r["detail"])[:300]]
                d.loc[i, "count"] = str(int(float(d.loc[i, "count"] or 0)) + 1)
                age = (now - pd.Timestamp(d.loc[i, "first_utc"], tz="UTC")).total_seconds() / 3600
                if str(d.loc[i, "last_notice_utc"]) in ("", "nan"):
                    # 2回続けて NG の時に初めて知らせる (2026-12-08: 1回だけ出てすぐ消える NG で1日51通になっていた)
                    new.append((r["check"], r["detail"]))
                    d.loc[i, "last_notice_utc"] = f"{now:%Y-%m-%d %H:%M}"
                    continue
                last = pd.Timestamp(d.loc[i, "last_notice_utc"], tz="UTC")
                if age >= 6 and (now - last) >= pd.Timedelta(hours=6):
                    nag.append((r["check"], age, r["detail"]))
                    d.loc[i, "last_notice_utc"] = f"{now:%Y-%m-%d %H:%M}"
            else:
                # 初めての NG は台帳に書くだけ (次の点検でも NG なら知らせる)。売買に関わる点検 (URGENT_CHECKS) はすぐ知らせる
                # 2026-12-10 (Gemini との議論): 時々だけ起きる障害が、たまたま3回続けて通って閉じられ、また開くのを繰り返していた。
                #  直近14日に同じ点検で閉じた回数 (再発) を数えて詳細の頭に書き、2回目以上の再発はすぐ知らせる (閉じるのに要る OK の回数も増える: _need)
                rec = _recurrences(d, r["check"], now)
                urgent = r["check"] in URGENT_CHECKS or rec >= 2
                det = (f"[再発 14日で{rec}回目] " if rec else "") + str(r["detail"])
                d.loc[len(d)] = [r["check"], f"{now:%Y-%m-%d %H:%M}", f"{now:%Y-%m-%d %H:%M}", "1", det[:300], "未解決", "",
                                 f"{now:%Y-%m-%d %H:%M}" if urgent else "", "0"]
                if urgent:
                    new.append((r["check"], r["detail"]))
        elif openm.any():
            # 毎晩だけの点検 (deep) は毎時の回では見ないので、OK になっても解決にしない
            i = d.index[openm][-1]
            try:
                streak = int(float(d.loc[i, "ok_streak"] or 0)) + 1
            except ValueError:
                streak = 1
            d.loc[i, "ok_streak"] = str(streak)
            need = _need(d, r["check"], now, i)
            if streak < need:
                continue
            noticed = str(d.loc[i, "last_notice_utc"]) not in ("", "nan")
            d.loc[i, ["status", "resolved_utc"]] = [f"解決 ({need}回続けて OK)" if noticed
                                                    else f"解決 ({need}回続けて OK・原因は未確認。週次で一覧に出す)", f"{now:%Y-%m-%d %H:%M}"]
            if noticed:   # 知らせる前に消えた NG は Discord に送らず、週次の見直しの『原因を確かめずに閉じた問題』に出す
                fixed.append(r["check"])
    if not NOTIFY_ISSUES:      # 台帳 (journal/issues.csv) には残すが、Discord には送らない
        new, nag, fixed = [], [], []
    if new:
        msgs.append(("wait", "🔧 点検部隊: 新しい問題 (統括AIが追跡を開始)",
                     "\n".join(f"・**{c}**: {str(t)[:250]}" for c, t in new)
                     + "\n━━━━━━━━━━\n直るまで統括AIが追いかけます (6時間ごとに督促、24時間を超えたら報告の先頭に出し続けます)"))
    if nag:
        msgs.append(("wait", "🛑 統括AI: 未解決の問題の督促",
                     "\n".join(f"・**{c}** — {age:.0f}時間 未解決: {str(t)[:200]}" for c, age, t in nag)
                     + "\n━━━━━━━━━━\n修正を Claude に依頼してください (Claude は作業の最初にこの一覧を確認する決まり)"))
    if fixed:
        msgs.append(("info", "✅ 統括AI: 問題が解決しました", "\n".join(f"・{c}" for c in fixed)))
    if not dry:
        os.makedirs(os.path.dirname(ISSUES), exist_ok=True)
        d.to_csv(ISSUES, index=False)
    return msgs


def open_issues() -> list[str]:
    d = _load_issues()
    d = d[d.status == "未解決"]
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for r in d.itertuples():
        age = (now - pd.Timestamp(r.first_utc, tz="UTC")).total_seconds() / 3600
        out.append(f"{'🛑' if age >= 24 else '⚠️'} {r.check} ({age:.0f}時間 未解決)")
    return out


# ---------------------------------------------------------------- 引き締め (2026-11-27 利用者: 各部隊の暴走と、お互いの甘やかしを引き締めるのがボス)
# 統括AIは各部隊と別の物差しで見張る。暴走した作戦は自分で止め (config/live.json の paused_by_boss)、戻すのは利用者の承認か再検証の後。
#  D1 作戦の暴走: 実際の連敗が23年の最大連敗を超えた / 直近20回の合計が23年の最悪の20回より悪い → その作戦を止める
#  D2 合図の数の暴走: 1週間の合図が23年の平均の3倍 (かつ +5回) を超えた → 暴走の疑い。毎週4回以上のはずの作戦が2週間0回 → 止まっている疑い
#  D3 一方向の偏り: 方向の会議・速報の AI・調査班の読みが、30回以上で9割以上同じ向き → 偏り
#  D4 点検の甘さ: ボス自身が、わざと悪い例 (流れと逆の合図・逆向きの損切り・高すぎる手数料) を点検の関数に通し、見逃したら点検が甘くなっている
#  D5 対応の甘さ: 利用者の指摘・過去のミスで『対応中』のまま3日を超えたもの
LIVE = os.path.join(ROOT, "config", "live.json")


def _pause(key: str, why: str):
    c = json.load(open(LIVE))
    if key in c.get("notify", []):
        c["notify"] = [k for k in c["notify"] if k != key]
        c.setdefault("paused_by_boss", {})[key] = {"why": why, "date": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"}
        json.dump(c, open(LIVE, "w"), ensure_ascii=False, indent=1)
        return True
    return False


def discipline(dry=False) -> tuple[list[dict], list[tuple[str, str, str]]]:
    rows, msgs = [], []
    st = json.load(open(os.path.join(ROOT, "config", "strategy_stats.json")))["stats"]
    live = json.load(open(LIVE)).get("notify", [])
    # D1
    try:
        cl = pd.read_csv(os.path.join(ROOT, "journal", "closed.csv"))
        cl["key"] = cl.id.astype(str).str.split("-").str[0]
        bad = []
        for k in live:
            g = cl[(cl.key == k) & ~cl.result.astype(str).str.contains("取り消し")]
            if g.empty or k not in st:
                continue
            R = g.pips / g.get("risk_pips", pd.Series([float("nan")] * len(g))).replace(0, float("nan"))
            loss = (g.pips <= 0).astype(int).tolist()
            run = 0
            for x in reversed(loss):
                if not x:
                    break
                run += 1
            if run > st[k].get("max_streak", 99):
                bad.append((k, f"{run}連敗 (23年の最大 {st[k]['max_streak']}連敗を超えた)"))
            last20 = R.dropna().tail(20)
            if len(last20) == 20 and last20.sum() < st[k].get("worst20", -99):
                bad.append((k, f"直近20回の合計 {last20.sum():+.1f}R (23年の最悪 {st[k]['worst20']:+.1f}R より悪い)"))
        for k, why in bad:
            if not dry and _pause(k, why):
                msgs.append(("wait", f"🛑 統括AI: 作戦を停止 ({k})", f"{why}\n23年の検証の範囲を外れたので、通知を止めました。再検証と利用者の承認で戻します"))
        rows.append({"check": "ボス: 作戦の暴走", "ok": not bad, "detail": " / ".join(f"{k}: {w}" for k, w in bad) or "どの作戦も23年の範囲内"})
    except Exception as e:
        rows.append({"check": "ボス: 作戦の暴走", "ok": False, "detail": f"確かめられない ({str(e)[:60]})"})
    # D2
    try:
        sg = pd.read_csv(os.path.join(ROOT, "journal", "signals.csv"))
        sg["t"] = pd.to_datetime(sg.time_utc, utc=True)
        now = pd.Timestamp.now(tz="UTC")
        odd = []
        for k in live:
            pw = st.get(k, {}).get("per_week")
            if not pw:
                continue
            n7 = int(((sg.key == k) & (sg.sent.astype(str) == "True") & (sg.t >= now - pd.Timedelta(days=7))).sum())
            if n7 > max(3 * pw, pw + 5):
                odd.append(f"{k}: 1週間に {n7}回 (23年の平均 {pw:.1f}回/週) → 暴走の疑い")
            since = pd.Timestamp(json.load(open(LIVE)).get("added", {}).get(k, "2026-11-27"), tz="UTC")
            if pw >= 4 and now - since >= pd.Timedelta(days=14):
                n14 = int(((sg.key == k) & (sg.t >= now - pd.Timedelta(days=14))).sum())
                if n14 == 0:
                    odd.append(f"{k}: 2週間 合図が1回も出ていない (23年の平均 {pw:.1f}回/週) → 止まっている疑い")
        rows.append({"check": "ボス: 合図の数", "ok": not odd, "detail": " / ".join(odd) or "合図の数は23年の範囲内"})
    except Exception as e:
        rows.append({"check": "ボス: 合図の数", "ok": False, "detail": f"確かめられない ({str(e)[:60]})"})
    # D3
    try:
        skew = []
        o = pd.read_csv(os.path.join(ROOT, "journal", "org.csv"), usecols=["time_utc", "verdict"]).tail(96)
        try:   # 直した後の記録だけで判断する (config/boss_resets.json。直す前の記録で督促し続けないため)
            since = json.load(open(os.path.join(ROOT, "config", "boss_resets.json"))).get("ボス: 一方向の偏り|方向の会議", {}).get("since_utc")
            if since:
                o = o[o.time_utc >= since]
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("org.boss:277", _qe)
            pass
        v = o.verdict[o.verdict.isin(["買い寄り", "売り寄り"])]
        if len(v) >= 30 and v.value_counts(normalize=True).iat[0] >= 0.9:
            skew.append(f"方向の会議: {len(v)}回中 {v.value_counts(normalize=True).iat[0]:.0%} が {v.value_counts().index[0]}")
        # 2026-12-02: 1回の調査で何行も書くので、行ではなく『読んだ時刻』ごとにまとめて数える。
        # 相場が本当に一方向に動いた時の読みは偏りではない → 同じ向きが9割以上で、しかも 4時間後の答え合わせの当たりが5割未満 (30回以上) の時だけ偏り
        c15 = None
        for f, col, name in (("news_alerts.csv", "effect", "速報の AI"), ("research.csv", "effect", "調査班")):
            p = os.path.join(ROOT, "journal", f)
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p, usecols=["time_utc", col])
            d["e"] = pd.to_numeric(d[col], errors="coerce")
            try:   # 直した後の記録だけで判断する (config/boss_resets.json の『ボス: 一方向の偏り|調査班』など)
                _since = json.load(open(os.path.join(ROOT, "config", "boss_resets.json"))).get(f"ボス: 一方向の偏り|{name}", {}).get("since_utc")
                if _since:
                    d = d[d.time_utc >= _since]
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("org.boss:d3_since", _qe)
            g = d[d.e.fillna(0) != 0].groupby("time_utc").e.mean()
            g = g[g != 0].tail(100)
            if len(g) < 30:
                continue
            share = max((g > 0).mean(), (g < 0).mean())
            if share < 0.9:
                continue
            if c15 is None:
                from .. import live_tl as _lt
                raw = _lt._bars15()
                c15 = raw["Close"] if raw is not None else pd.Series(dtype=float)
            hit = []
            for t, e in g.items():
                t = pd.Timestamp(t, tz="UTC")
                if len(c15) and t + pd.Timedelta(hours=4) <= c15.index[-1] and t >= c15.index[0]:
                    mv = c15.asof(t + pd.Timedelta(hours=4)) - c15.asof(t)
                    if mv:
                        hit.append((mv > 0) == (e > 0))
            if len(hit) >= 30 and np.mean(hit) < 0.5:
                skew.append(f"{name}: {len(g)}回中 {share:.0%} が同じ向き、しかも4時間後の当たり {np.mean(hit):.0%} ({len(hit)}回)")
            else:
                print(f"(ボス) {name}: {len(g)}回中 {share:.0%} が同じ向き。4時間後の当たり {np.mean(hit) if hit else float('nan'):.0%} ({len(hit)}回) "
                      "→ 相場どおりの可能性があり、答え合わせが30回たまるまで偏りとは言わない")
        rows.append({"check": "ボス: 一方向の偏り", "ok": not skew, "detail": " / ".join(skew) or "大きな偏りなし"})
    except Exception as e:
        rows.append({"check": "ボス: 一方向の偏り", "ok": False, "detail": f"確かめられない ({str(e)[:60]})"})
    # D4 わざと悪い例を点検の関数に通す (見逃したら点検が甘い)
    try:
        from .. import signal_audit, costs
        soft = []
        hh = pd.DataFrame({"trend_up": [True] * 3, "Close": [150.0] * 3})
        if signal_audit.rule_ok("H4", -1, hh)[0]:
            soft.append("流れと逆の『流れの方向』の合図を通した")
        if signal_audit.rule_ok("SF", -1, hh)[0]:
            soft.append("流れと逆の急変に付いていくを通した")
        if costs.check(150.0, 149.99)[0] != "見送り":
            soft.append("手数料が損切り幅の2割を超える合図を通した")
        # K010・M023: 『登録したのに見張りの一覧に無い取引』を点検部隊が見つけられるか (一時的な場所で試す。本物の記録には触らない)
        import tempfile as _tf, time as _tm
        from .. import inspector as _ins, positions as _pos
        keep = (_pos.PATH, _pos.UREG, _pos.CLOSED)
        try:
            tmp = _tf.mkdtemp()
            _pos.PATH, _pos.UREG, _pos.CLOSED = tmp + "/p.json", tmp + "/u.csv", tmp + "/c.csv"
            json.dump([], open(_pos.PATH, "w"))
            _pos._u_register("register", {"id": "U-canary", "side": 1, "entry": 150.0, "stop": 149.8, "target": 150.6, "key": "U",
                                          "opened": int(_tm.time()) - 3600, "expire": int(_tm.time()) + 86400})
            if _ins.c_user_watch(None)[0]:
                soft.append("見張りから消えた利用者の取引を見逃した")
        finally:
            _pos.PATH, _pos.UREG, _pos.CLOSED = keep
            _pos.RESTORED.clear()
        rows.append({"check": "ボス: 点検の甘さ", "ok": not soft, "detail": " / ".join(soft) or "わざと入れた悪い例をすべて止めた"})
    except Exception as e:
        rows.append({"check": "ボス: 点検の甘さ", "ok": False, "detail": f"確かめられない ({str(e)[:60]})"})
    # D5
    try:
        late = []
        now = pd.Timestamp.now(tz="UTC")
        for f, name in (("critiques.json", "利用者の指摘"),):
            for x in json.load(open(os.path.join(ROOT, "config", f))):
                if "対応中" in str(x.get("status", "")) and now - pd.Timestamp(x["date"], tz="UTC") > pd.Timedelta(days=3):
                    late.append(f"{name} {x['id']}")
        rows.append({"check": "ボス: 対応の甘さ", "ok": not late, "detail": " / ".join(late) or "3日を超えて対応中のものなし"})
    except Exception as e:
        rows.append({"check": "ボス: 対応の甘さ", "ok": False, "detail": f"確かめられない ({str(e)[:60]})"})
    return rows, msgs
