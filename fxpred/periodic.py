"""週次・月次の見直し (毎週土曜10時 / 毎月最初の土曜10時、日本時間)

  集計: 送ったシグナルの勝率・損益 (pips)、信頼度の帯ごとの成績、送らなかったシグナルの「もし入っていたら」の成績、
        毎朝の予想の当たり (方向・値幅・大きなずれ)
  調整: 件数が十分ある時だけ、小さく動かす。調整は journal/learning.json に保存し、監視がそのまま使う
    週次 … 毎時の分析の通知の基準点 (send_at) を ±5 点だけ動かせる (範囲 55〜85)
    月次 … 条件ごとの配点 (cond_weights) を、成績の良い条件は +5・悪い条件は -5 (各 0〜45、合計100に正規化)
"""
import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from . import dailyplan as dp
from . import edge

SIGNALS = os.path.join(dp.J, "signals.csv")
SAME_SLOT = ("TL", "TLB", "MC", "MC4", "D1")        # 15分足の確定の直後に出る合図 (合図の時刻を含む15分足から先を見る)
_FINE: dict = {}


def fine_bars() -> pd.DataFrame | None:
    """採点に使う15分足 (Yahoo 60日)。5分監視が書き出した新しいものがあればそれを使い、5分間は使い回す"""
    import time as _t
    if _FINE.get("t") and _t.time() - _FINE["t"] < 300:
        return _FINE["d"]
    d = None
    try:
        p = "state/shared/bars15.pkl"
        if os.path.exists(p) and _t.time() - os.path.getmtime(p) < 20 * 60:
            d = pd.read_pickle(p)[["Open", "High", "Low", "Close"]]
        if d is None:
            from . import live_tl
            d = live_tl._bars15()
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("periodic:fine_bars", _qe)
    _FINE.update(t=_t.time(), d=d)
    return d


def _atr14(d: pd.DataFrame) -> pd.Series:
    c = d.Close
    return pd.concat([d.High - d.Low, (d.High - c.shift()).abs(), (d.Low - c.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()


def _score(key: str, side: int, e: float, stop: float, tgt: float | None, t: pd.Timestamp, m15: pd.DataFrame, a15: pd.Series, h: pd.DataFrame, a1: pd.Series):
    """記録だけの合図・送らなかった合図を、本番の見張りと同じ決まり (positions.make → positions.walk。損切り・建値・追いかけ・期限・時刻の手じまい) で
    15分足に通す。戻り値 (理由, pips, 決済の時刻)。まだ終わっていない・足が無い・利確も追いかけも無い作戦は None"""
    from . import positions
    if tgt is None and key not in positions.TRAIL:
        return None
    if key in SAME_SLOT:
        from . import live_tl
        t0 = t.floor("15min")
        j = a15.index.searchsorted(t0) - 1                 # 合図の時に確定していた最後の15分足の ATR
        atr = max(float(a15.iat[j]), live_tl.MIN_ATR.get(key, 0.0)) if j >= 0 else None
    else:
        t0 = t.ceil("15min")
        k = a1.index.searchsorted(t - pd.Timedelta(hours=1), side="right") - 1
        atr = (float(a1.iat[k]) if k >= 0 else None) if key in ("S", "H3") else abs(e - stop)
    if key in positions.TRAIL and not (atr and atr == atr):
        return None
    i = m15.index.searchsorted(t0)
    if i >= len(m15) or m15.index[0] > t0 or m15.index[i] - t0 > pd.Timedelta(hours=1):
        return None
    p = positions.make(side, e, stop, tgt if tgt is not None else e + side * 50.0, key, int(t.timestamp()), atr=atr)
    w = m15.iloc[i:]
    ep = w.index.as_unit("s").asi8
    n = int(np.searchsorted(ep, p["expire"])) + 1         # 期限の足まで
    w, ep = w.iloc[:n], ep[:n]
    p["checked"] = int(ep[0])
    done, _ = positions.walk(p, list(zip(ep.tolist(), w.Open.tolist(), w.High.tolist(), w.Low.tolist(), w.Close.tolist())))
    if not done:
        return None
    px, why, ct = done
    return why, round(side * (px - e) * 100, 1), f"{pd.Timestamp(ct, unit='s'):%Y-%m-%d %H:%M}"


def _open_now() -> set:
    """見張り中 (登録したがまだ決済していない) の取引の (作戦, 入った時刻の分)"""
    from . import positions
    import csv
    reg, closed = {}, set()
    try:
        if os.path.exists(positions.UREG):
            for r in csv.DictReader(open(positions.UREG)):
                if r["event"] == "register":
                    reg[r["id"]] = json.loads(r["data"])
                elif r["event"] == "close":
                    closed.add(r["id"])
        for q in (json.load(open(positions.PATH)) if os.path.exists(positions.PATH) else []):
            reg[q["id"]] = q
        if os.path.exists(positions.CLOSED):
            closed |= {ln.split(",", 1)[0] for ln in open(positions.CLOSED)}
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("periodic:open_now", _qe)
    return {(q.get("key"), f"{pd.Timestamp(q['opened'], unit='s'):%Y-%m-%d %H:%M}") for i, q in reg.items() if i not in closed}


def evaluate_signals(h: pd.DataFrame, sent_only: bool = False, fine: pd.DataFrame | None = None) -> pd.DataFrame:
    """記録したシグナルの結果 (利確 / 損切り / 追いかけの決済 / 期限)。closed_utc = 決済の時刻。
    - 見張りで決済した記録があれば、それが結果
    - 見張り中の取引は『判定待ち』(2026-12-24 見直し2: それまでは仮の2R利確で勝ちに数え、1日の損失の上限を甘くしていた)
    - 記録の無い合図 (送らなかったもの) は、本番と同じ決まりで15分足に通す (同: それまでは最初の1時間を見ず、2R の利確を仮に置いて1時間足で数え、
      組織Cの平均が約2倍に見えていた)。足が無い・決まりが分からないものは『判定待ち』"""
    if not os.path.exists(SIGNALS):
        return pd.DataFrame()
    s = pd.read_csv(SIGNALS)
    if sent_only:
        s = s[s.sent.astype(str) == "True"]
    cp = os.path.join(dp.J, "closed.csv")
    closed = pd.read_csv(cp, dtype=str) if os.path.exists(cp) else pd.DataFrame(columns=["id", "opened", "closed", "result", "pips"])
    by = {}
    for c in closed.itertuples():
        by[(str(c.id).split("-")[0], c.opened)] = c
    opened = _open_now()
    out, m15, a15, a1 = [], None, None, None
    for r in s.itertuples():
        key = str(getattr(r, "key", ""))
        c = by.get((key, r.time_utc))
        if c is not None:
            out.append({**r._asdict(), "result": str(c.result), "pips": float(c.pips), "closed_utc": c.closed}); continue
        got = None
        if (key, r.time_utc) not in opened:
            if m15 is None:
                m15 = fine if fine is not None else fine_bars()
                m15 = m15 if m15 is not None else pd.DataFrame(columns=["Open", "High", "Low", "Close"], index=pd.DatetimeIndex([], tz="UTC"))
                a15, a1 = _atr14(m15), _atr14(h)
            if len(m15):
                tgt = float(r.target) if str(r.target) not in ("", "nan") else None
                got = _score(key, int(r.side), float(r.entry), float(r.stop), tgt, pd.Timestamp(r.time_utc, tz="UTC"), m15, a15, h, a1)
        res, pips, ct = got or ("判定待ち", np.nan, None)
        out.append({**r._asdict(), "result": res, "pips": pips, "closed_utc": ct})
    return pd.DataFrame(out)


def _stats(x: pd.DataFrame) -> str:
    x = x[x.result != "判定待ち"]
    if x.empty:
        return "0回"
    return f"{len(x)}回 勝率{(x.pips > 0).mean():.0%} 合計{x.pips.sum():+.0f}pips 平均{x.pips.mean():+.1f}"


def review(h: pd.DataFrame, days: int, monthly: bool) -> tuple[str, str]:
    learn = dp.load_learning()
    since = h.index[-1] - timedelta(days=days)
    ev = evaluate_signals(h)
    lines, changes = [], []
    if not ev.empty:
        ev["t"] = pd.to_datetime(ev.time_utc, utc=True)
        ev = ev[ev.t >= since]
    sent = ev[ev.sent.astype(str) == "True"] if not ev.empty else ev
    skipped = ev[ev.sent.astype(str) == "False"] if not ev.empty else ev
    sent_s = sent.copy()
    if len(sent_s):
        sent_s["sent"] = "True"
    cancel = sent_s[sent_s.result.astype(str).str.contains("取り消し")] if len(sent_s) else sent_s
    pending = sent_s[sent_s.result == "判定待ち"] if len(sent_s) else sent_s
    lines += ["**シグナルの成績**",
              f"送った合図: {len(sent_s)}回 (結果が出た {len(sent_s) - len(pending) - len(cancel)}回: "
              f"{_stats(sent_s.drop(cancel.index).drop(pending.index)) if len(sent_s) else '0回'} / 誤りで取り消し {len(cancel)}回 / 進行中 {len(pending)}回)"]
    for r in sent_s.itertuples():
        side = "買い" if int(r.side) == 1 else "売り"
        res = r.result if r.result != "判定待ち" else "進行中"
        pips = "" if pd.isna(r.pips) else f" {r.pips:+.1f}pips"
        miss = (" ← システムの誤り (取り消し)" if "取り消し" in str(r.result)
                else " (結果は勝ちだが、作戦の条件に合っていなかった合図: M001)" if "取り消し" in str(r.verdict) else "")
        lines.append(f"・{(pd.Timestamp(r.time_utc, tz='UTC') + timedelta(hours=9)):%m/%d %H:%M} {r.strategy} {side} {float(r.entry):.3f} → {res}{pips}{miss}")
    if len(cancel):
        lines.append(f"うちシステムの誤りで取り消した合図 {len(cancel)}回 (取り消しの通知の時点の値段で計算。実際に損切りした場合の損は記録していない)")
    lines.append(f"記録だけの作戦 (通知していない旧い作戦 H3/H4 など。手数料を引かない参考): {_stats(skipped) if len(skipped) else '0回'}")
    if len(sent):
        sent = sent.drop(cancel.index)
        b = pd.cut(sent.confidence, [0, 64, 74, 100], labels=["55〜64%", "65〜74%", "75%以上"])
        for lab, g in sent.groupby(b, observed=True):
            lines.append(f"・信頼度{lab}: {_stats(g)}")
    # 影の運用 (通知していない新しい作戦) の成績
    try:
        from . import lab, shadow
        d = lab.prep(h.iloc[-(days * 24 + 900):])
        for name, c in shadow.CANDIDATES.items():
            t = c["fn"](d, **c["params"])
            t = t[t.time >= since]
            if len(t) and "pips" not in t:          # 損益を R (損切り幅=1) で返す作戦は pips に直す
                t = t.assign(pips=t.R * t.risk)
            lines.append(f"影の運用「{name}」: " + (f"{len(t)}回 勝率{(t.pips > 0).mean():.0%} 合計{t.pips.sum():+.0f}pips 平均{t.pips.mean():+.1f}" if len(t) else "0回"))
    except Exception as e:
        lines.append(f"影の運用: 集計できず ({e})")
    # 毎朝の予想
    if os.path.exists(dp.REVIEW):
        rv = pd.read_csv(dp.REVIEW)
        rv = rv[pd.to_datetime(rv.time_utc, utc=True) >= since]
        if len(rv):
            lines += ["", "**毎朝の予想**",
                      f"方向 {rv.hit_dir.mean():.0%} / 値幅 {rv.in_range.mean():.0%} / 大きなずれ {(rv.big_miss.fillna('') != '').sum()}日 ({len(rv)}日中)"]
    # ---- 調整 (件数が足りない時は変えない)
    done = sent[sent.result != "判定待ち"] if len(sent) else sent
    sk = skipped[skipped.result != "判定待ち"] if len(skipped) else skipped
    send_at = learn.get("send_at", edge.SEND_AT)
    low = done[done.confidence < send_at + 10] if len(done) else done
    if len(low) >= 8 and low.pips.sum() < 0:
        learn["send_at"] = min(85, send_at + 5)
        changes.append(f"基準ぎりぎりの通知がマイナス ({_stats(low)}) → 通知の基準を {send_at}% → {learn['send_at']}% に上げる")
    near = sk[sk.confidence >= send_at - 10] if len(sk) else sk
    if len(near) >= 8 and near.pips.sum() > 0 and (near.pips > 0).mean() >= 0.5:
        learn["send_at"] = max(55, send_at - 5)
        changes.append(f"見送ったシグナルがプラス ({_stats(near)}) → 通知の基準を {send_at}% → {learn['send_at']}% に下げる")
    if monthly and len(done) >= 20:
        w = dict(learn.get("cond_weights") or edge.COND_WEIGHTS)
        for cond in w:
            has = done[done.conditions.fillna("").str.contains(cond)]
            not_ = done[~done.conditions.fillna("").str.contains(cond)]
            if len(has) >= 10 and len(not_) >= 10:
                diff = has.pips.mean() - not_.pips.mean()
                if diff > 3: w[cond] = min(60, w[cond] + 5); changes.append(f"「{cond}」がそろった時の成績が良い ({diff:+.1f}pips) → 配点+5")
                if diff < -3: w[cond] = max(-30, w[cond] - 5); changes.append(f"「{cond}」がそろっても成績が悪い ({diff:+.1f}pips) → 配点-5")
        learn["cond_weights"] = w
    if not changes:
        need = "20回以上 (月次)" if monthly else "8回以上"
        changes.append(f"変更なし (判断に必要な件数 {need} に届いていない、または成績に偏りがない)")
    lines += ["", "**調整**"] + [f"・{c}" for c in changes]
    lines += [f"現在の通知の基準: {learn.get('send_at', edge.SEND_AT)}% / 配点: " +
              " ".join(f"{k}{v}" for k, v in (learn.get("cond_weights") or edge.COND_WEIGHTS).items())]
    learn.setdefault("history", []).append({"date": f"{pd.Timestamp.now(tz=dp.JST):%Y-%m-%d}",
                                            "type": "月次" if monthly else "週次", "changes": changes})
    learn["history"] = learn["history"][-24:]
    os.makedirs(dp.J, exist_ok=True)
    json.dump(learn, open(dp.LEARN, "w"), ensure_ascii=False, indent=1)
    try:   # 進言AI (AIの組織の足りない部分・弱っている部分)
        from .org import advisor, auditor, review as org_review
        for title, fn in [("改善研究部隊・進言AI", advisor.advise), ("シミュレーション・検証部隊 (進言の再検証)", org_review.run),
                          ("統括補佐AI の答え合わせ", lambda: __import__("fxpred.org.aide", fromlist=["x"]).score(h))]:
            try:   # 1つの部の失敗で、後ろの見直し (競争リーグ・論文・CFTC・監査など) が全部消えないように
                lines += ["", f"**{title}**"] + [f"・{x}" for x in fn()]
            except Exception as e:
                lines += ["", f"**{title}**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
                print(f"{title}のエラー:", e)
        from .org import quick_ai
        lines += [f"・{x}" for x in quick_ai.score(h)]
        from .org import postmortem
        lines += ["", "**原因究明部隊**"] + [f"・{x}" for x in postmortem.run(h)]
        try:
            from .org import gem
            ai = gem.call("週次の振り返り", "FX (ドル円) の自動売買チームの週次の振り返り。以下の記録だけを根拠に、来週試すべき改善案を3つ、"
                          "それぞれ40字以内で出す。過去に合わせ込むだけの案は避け、確かめ方も一言添える。JSON だけ: {\"ideas\": [\"\", \"\", \"\"]}\n\n"
                          + "\n".join(lines)[-3000:])
            if isinstance(ai, dict) and ai.get("ideas"):
                lines += ["", "**改善案 (Gemini。提案として検証部隊へ)**"] + [f"・{str(x)[:80]}" for x in ai["ideas"][:3]]
                from .org import proposals
                for x in ai["ideas"][:3]:
                    proposals.add("改善研究部隊 (Gemini)", str(x)[:80], built_on="週次の記録", status="提案")
        except Exception as e:
            print("週次の改善案のエラー:", e)
        _res = _meeting_safe(h)
        _found = auditor.audit(h, res=_res)
        try:   # 検証部隊の補助 (Groq): 提案の一覧を読み、過去への合わせ込みの危険が高いものを指摘
            from .org import groq, proposals
            pr = proposals.load()
            pr = pr[pr.status.isin(["提案", "候補"])].tail(15)
            if len(pr):
                r, who = groq.ask("検証の補助", "FX の売買ルールの提案の一覧。過去への合わせ込み (たまたまの結果を拾っている) の危険が高いものと、"
                                  "確かめ方が足りないものを最大3つ、各50字以内で指摘する。JSON だけ: {\"issues\": [\"\"]}\n\n"
                                  + "\n".join(f"{x.id} {x.title} / 結果: {x.holdout} / 状態: {x.status}" for x in pr.itertuples()))
                if isinstance(r, dict) and r.get("issues"):
                    lines += ["", f"**検証部隊の補助 ({who})**"] + [f"・{str(x)[:80]}" for x in r["issues"][:3]]
        except Exception as e:
            print("検証の補助のエラー:", e)
        try:
            from . import nightly
            lines += ["", "**夜の復習で何度も出た仮説 (直近4週間)**"] + [f"・{x}" for x in nightly.weekly_hypotheses()]
        except Exception as e:
            print("仮説のまとめのエラー:", e)
        try:   # 見逃しの反省 (2026-12-03 利用者の指示): 大きな動きをどの入り方が拾えたか
            from . import missed
            ml = missed.weekly()
            if ml:
                lines += ["", f"**{ml[0]}**"] + [f"・{x.lstrip('- ')}" for x in ml[1:]]
        except Exception as e:
            print("見逃しの反省のまとめのエラー:", e)
        try:   # AI の読めない出力 (REVIEW) と、教訓・合図の検討 (2026-12-04 利用者の指示: TradingAgents の仕組み)
            from .org import ai_review as _rv
            _n = pd.Timestamp.now(tz="UTC")
            lines += ["", "**AI の出力の確認**", "・" + _rv.line(_n - pd.Timedelta(days=7), _n, "直近7日")]
            import os as _o
            _lp = _o.path.join(_o.path.dirname(__file__), "..", "journal", "lessons.csv")
            if _o.path.exists(_lp):
                _l = pd.read_csv(_lp, dtype=str)
                _l = _l[pd.to_datetime(_l.written_utc, utc=True) >= _n - pd.Timedelta(days=7)]
                lines.append(f"・教訓 {len(_l)}件 (うち判断できない {int((_l.undetermined == 'True').sum())}件・REVIEW {int((_l.status == 'REVIEW').sum())}件)")
        except Exception as e:
            print("AI の出力の確認のまとめのエラー:", e)
        try:   # 指標・速報で得た分とそれ以外の分 (2026-12-02 利用者の指摘 K013: ニュース・指標の急な動きによる偶然の利益と分けて見る)
            from . import luck
            lines += ["", "**指標・速報で得た分とそれ以外の分**"] + [f"・{x}" for x in luck.report(days)]
        except Exception as e:
            lines += ["", "**指標・速報で得た分とそれ以外の分**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
            print("指標・速報の分け方のエラー:", e)
        try:   # 部署ごとの本番の成績・回数の基準・組み合わせ・目標との差 (2026-12-08 組織の問題 ⑤⑥⑦)
            from .org import scorecard
            lines += ["", "**部署ごとの成績 (本番)・目標との差**"] + [f"・{x}" for x in scorecard.report()]
        except Exception as e:
            lines += ["", "**部署ごとの成績 (本番)・目標との差**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
        try:   # 関門の仮の成績 (2026-12-09 議論 A8: 送らなかった合図を取っていたら。関門が損を防いだか、利益を捨てたか)
            from .org import gateaudit as _ga
            lines += ["", "**関門の仮の成績 (送らなかった合図)**"] + [f"・{x}" for x in _ga.report(h)]
        except Exception as e:
            lines += ["", "**関門の仮の成績 (送らなかった合図)**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
        try:   # 2026-12-09 利用者『保守部が自分を正当化しない』: 原因を確かめずに閉じた問題を週次で必ず出す
            import os as _o2
            _ip = _o2.path.join(_o2.path.dirname(__file__), "..", "journal", "issues.csv")
            _iv = pd.read_csv(_ip, dtype=str).fillna("")
            _iv = _iv[(_iv.status.str.contains("原因は未確認|1回だけ")) & (pd.to_datetime(_iv.resolved_utc, utc=True, errors="coerce") >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7))]
            lines += ["", f"**原因を確かめずに閉じた問題 (直近7日 {len(_iv)}件)**"] + [f"・{r.check}: {r.detail[:80]}" for r in _iv.tail(10).itertuples()]
        except Exception as e:
            print("原因未確認の問題の一覧のエラー:", e)
        try:   # 買い派と売り派の議論 (裏の検証 2026-12-07)。通知・判断には使わず、正解率だけ報告
            from .org import debate as _db
            lines += ["", "**買い派と売り派の議論 (裏の検証)**"] + [x if x.startswith("・") else f"・{x}" for x in _db.report()]
        except Exception as e:
            lines += ["", "**買い派と売り派の議論 (裏の検証)**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
        try:   # Groq の使い道 (利用者の指示 2026-11-30: 800回をどの仕事にどれだけ使ったか)
            from .org import groq as _gq
            lines += ["", "**Groq の使い道**"] + _gq.usage_report()
        except Exception as e:
            lines += ["", "**Groq の使い道**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
            print("Groq の使い道のエラー:", e)
        try:   # 2つの組織 (A・B) の競争 (利用者の構想 2026-11-29)
            from .org import rivalry
            lines += ["", "**2つの組織の競争 (組織A・組織B)**"] + rivalry.report()
        except Exception as e:
            lines += ["", "**2つの組織の競争 (組織A・組織B)**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
            print("2つの組織の競争のエラー:", e)
        try:   # 組織の競争リーグ (統括AIが入れ替えを提案する)
            from . import league
            league.settle()
            lines += ["", "**組織の競争リーグ**"] + [f"{x}" for x in league.table()]
        except Exception as e:
            print("競争リーグのエラー:", e)
        try:   # 作戦の進化 (2026-12-30)
            from . import evolve
            lines += ["", "**作戦の進化 (紙の上)**"] + evolve.table()
        except Exception as e:
            lines += ["", "**作戦の進化 (紙の上)**", f"・⚠️ エラーで作れませんでした ({str(e)[:60]})"]
        try:   # 論文からの自主学習 (週1回、無料の arXiv と AI の無料枠。仮説を提案に登録するだけ)
            from . import paperstudy
            lines += ["", "**論文の自主学習**"] + [f"・{x}" for x in paperstudy.run()]
        except Exception as e:
            print("論文の自主学習のエラー:", e)
        try:
            from .org import memory
            n_cf = memory.update_cftc()
            lines += ["", "**投機筋の持ち高 (CFTC)**", f"・{memory.crowd_line().replace(chr(10), chr(10) + '・')}" + (f" (今週 {n_cf}週分を追加)" if n_cf else "")]
        except Exception as e:
            print("CFTC のエラー:", e)
        try:
            from . import nightlab
            lines += ["", "**夜の検証部屋**"] + [f"・{x.strip()}" for x in nightlab.summary()]
        except Exception as e:
            print("夜の検証部屋のエラー:", e)
        try:
            from .org import readiness
            lines += ["", "**自動売買への準備度**"] + [f"・{x}" for x in readiness.check(h)]
        except Exception as e:
            print("準備度のエラー:", e)
        lines += ["", "**監査AI (問題点)**"] + [f"・{x}" for x in _found + auditor.ai_audit(_found, _res)]
    except Exception as e:
        import traceback; traceback.print_exc(); print("進言AIのエラー:", e)
    title = f"📊 {'月次' if monthly else '週次'}の見直し USD/JPY ({(since + timedelta(days=1)).tz_convert(dp.JST):%m/%d}〜{h.index[-1].tz_convert(dp.JST):%m/%d})"
    return title, "\n".join(lines)


def _meeting_safe(h):
    try:
        from .org import meeting
        return meeting.final(h)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("periodic:245", _qe)
        return None


def run(monthly=False, dry=False):
    from . import notify, regime as rg, scan
    h = rg.prepare(scan.load_recent())
    out = [review(h, 7, False)]
    if monthly:
        out.append(review(h, 31, True))
    for title, body in out:
        print(title); print(body)
        if not dry:
            notify.send(title, body, color=15105570)
