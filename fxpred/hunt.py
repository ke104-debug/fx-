"""点検部隊の『問題探し』(2026-12-01 利用者の指摘 K011: 点検が決めた項目だけを見るのは論外。点検の目的は問題を探すこと)。
決めた項目の一覧に頼らず、システム全体の『あるべき姿』が崩れていないかを探す。

1. 記録の消え方 (毎時): 行を足すだけの記録が減っていないか。見張りの一覧から、決済の記録なしに取引が消えていないか
   (M023 の『上書きで消えた』型の問題を、どのファイルでも見つける)
2. 突き合わせ (毎時): 送った合図 → 見張り → 決済 が途中で途切れていないか。見張りの取引に出どころ (合図か利用者の登録) があるか
3. 見張りの通し試験 (毎時): 作った試験用の取引を、本物と同じ見張りの関数に通し、損切りの引き上げ・決済の通知・決済の記録が出るか
4. AI の全体の見直し (毎晩): その日の通知・合図・見張り・決済・点検の結果・未解決の問題をまとめて AI (Groq) に渡し、
   『決まった項目ではなく、矛盾・抜け・止まり・おかしな数字』を探させる。根拠が書けない指摘は捨てる。指摘は『要確認』として台帳へ
見つけた問題は点検部隊の結果として記録され、ボスAIの台帳で直るまで追いかけられる"""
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
    except Exception:
        snap = {}
    bad = []
    rows = {f: _rows(f) for f in APPEND_ONLY}
    for f, n in rows.items():
        old = snap.get("rows", {}).get(f)
        if old is not None and n is not None and n < old:
            bad.append(f"{f} の行が減った ({old} → {n}行)")
        if old is not None and n is None:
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
    json.dump({"rows": rows, "positions": sorted(ids), "time": time.time()}, open(SNAP, "w"))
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
        for p in raw:
            if p["key"] == "U":
                if p["id"] not in u_ids and p["opened"] > 1796083200:      # 2026-12-01 以降の登録は記録があるはず
                    bad.append(f"見張りの {p['id']} に登録の記録が無い")
            elif p["key"] != "TF" and not any(k == p["key"] and abs(o - p["opened"]) < 30 * 60 for k, o in sig_t):
                bad.append(f"見張りの {p['id']} に、もとの合図の記録が無い")
    except Exception as e:
        bad.append(f"突き合わせができない ({type(e).__name__} {str(e)[:60]})")
    return not bad, " / ".join(bad[:6]) or "送った合図・見張り・決済の記録はつながっている"


def c_watch_canary(h=None):
    """見張りの通し試験: 試験用の取引を本物の見張りの関数 (positions.check) に通し、引き上げ・決済の通知と決済の記録が出るか"""
    from . import positions as P
    keep = (P.PATH, P.CLOSED, P.UREG)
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


def _tail(f, n=15, since_h=24):
    p = J("journal", f)
    if not os.path.exists(p):
        return "(なし)"
    d = pd.read_csv(p, dtype=str)
    if "time_utc" in d:
        d = d[pd.to_datetime(d.time_utc, utc=True, errors="coerce") >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=since_h)]
    return d.tail(n).to_csv(index=False)[:2500]


def c_ai_review(h=None):
    """AI の全体の見直し (毎時): 決まった項目ではなく、矛盾・抜け・止まり・おかしな数字を探す。根拠の無い指摘は捨てる"""
    from .org import groq
    from . import positions
    raw = json.load(open(positions.PATH)) if os.path.exists(positions.PATH) else []
    bundle = "\n\n".join([
        "## 記録の約束 (誤検知を防ぐ)\n- positions_log.csv の time_utc は『書いた時刻』。実際の決済の時刻は closed.csv の closed (と close の closed_utc)。"
        "12/01 08:43 の TL-1796092200・TLB-1796092200 の close は、見張りから消えた取引 (M023) を後から閉じた記録で、実際の決済は 04:07\n"
        "- groq_usage.csv の remaining 列は 12/01 に追加 (古い行は空)",
        "## 直近24時間に送った通知 (notify_log.csv)", _tail("notify_log.csv", 40),
        "## 直近24時間の合図 (signals.csv)", _tail("signals.csv"),
        "## 見張り中の取引 (positions.json)", json.dumps(raw, ensure_ascii=False)[:2000],
        "## 直近の決済 (closed.csv)", _tail("closed.csv", 10, 24 * 7),
        "## 取引の登録・決済の記録 (positions_log.csv)", _tail("positions_log.csv", 15, 24 * 7),
        "## 点検部隊の直近の結果 (inspector.csv)", _tail("inspector.csv", 40, 3),
        "## ボスの未解決の台帳 (issues.csv)", _tail("issues.csv", 10, 24 * 30),
        "## 速報 (news_alerts.csv)", _tail("news_alerts.csv", 10)])
    r, who = groq.ask("点検の全体の見直し",
                      "あなたは FX の通知システムの点検係。決まった項目の確認ではなく、次の記録全体から『おかしな所』を探す: "
                      "記録どうしの矛盾 (合図を送ったのに見張りが無い、決済したのに見張りに残る、時刻の順番がおかしい)、"
                      "抜け (あるはずの通知・記録が無い)、止まり (更新されていない)、ありえない数字 (値段・pips・回数)、同じ通知の繰り返し。"
                      "推測は書かず、根拠になるファイル名と行の値を必ず書く。見つからなければ空。JSON だけ: "
                      '{"problems": [{"what": "60字以内", "evidence": "ファイル名と値 80字以内"}]}\n\n' + bundle)
    if r is None:
        return False, "AI の全体の見直しを呼べなかった (Groq・Gemini とも)"
    probs = [p for p in (r.get("problems", []) if isinstance(r, dict) else []) if str(p.get("evidence", "")).strip()]
    # 2026-12-01 ボスの台帳: 『決済済みの TL が見張りに残る』と言いながら、根拠に挙げた見張りの取引は別の TF だった (誤検知)。
    # → ① 根拠に書いた取引の番号・値が記録に実在するか機械で確かめる ② 別の AI の呼び出しで、指摘が根拠と食い違っていないか確かめ直す
    import re as _re
    kept = []
    for p in probs[:6]:
        ev = str(p.get("evidence", ""))
        ids = _re.findall(r"[A-Z]{1,3}-\d{9,}", ev)
        if any(i not in bundle for i in ids):
            continue                                  # 記録に無い番号を根拠にしている
        v, _ = groq.ask("点検の全体の見直し",
                        "次の『指摘』は『根拠』と記録から本当に言えるか、厳しく確かめる。根拠の中の取引の番号が指摘と同じ取引を指しているか、"
                        "時刻・値・状態が指摘どおりかを見る。少しでも食い違えば false。JSON だけ: {\"ok\": true/false, \"why\": \"40字以内\"}\n\n"
                        f"指摘: {p.get('what', '')}\n根拠: {ev}\n\n記録:\n{bundle[:6000]}")
        if isinstance(v, dict) and v.get("ok") is True:
            kept.append(p)
    probs = kept
    return not probs, (" / ".join(f"要確認 (AI {who}): {p.get('what', '')} [根拠 {p.get('evidence', '')}]" for p in probs[:4])
                       or f"AI ({who}) の全体の見直しで矛盾・抜けは見つからず")
