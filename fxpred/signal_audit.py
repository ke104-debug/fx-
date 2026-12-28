"""合図の点検 (2026-11-27 の不具合の再発防止)。
11/27 17:22、5分監視の道だけ流れの確認が抜けていて、上昇の流れの中で「レンジ逆張り (流れの方向)」の売りを出した。利用者は入って損切り。
1. 送る前の点検 `rule_ok`: 合図が、その作戦の検証済みの条件 (名前どおりの条件) を満たしているか。満たさなければ送らない
2. 送った後の点検 `review_open`: 見張り中の合図を毎回点検し、入った時点で条件を満たしていなかったと分かったら
   「⚠️ 合図の取り消し」を1回だけ送り、見張りを閉じる (記録には『取り消し』として残す)
ルールそのものは変えない。名前と中身の食い違いを止めるためのもの。"""
import pandas as pd

# 作戦ごとの「必ず満たすべき条件」(検証済みの形)。流れの方向 = 大きな流れ (20日平均の向き、trend_up) と同じ向き
WITH_TREND = {"H4": "レンジ逆張り (流れの方向)", "S": "急変の反動 (流れの方向)", "SF": "急変に付いていく (流れの方向)", "S5": "急変の反動 (5分版)"}


def rule_ok(key: str, side: int, h: pd.DataFrame, i: int | None = None) -> tuple[bool, str]:
    i = len(h) - 1 if i is None else i
    if key in WITH_TREND and "trend_up" in h:
        up = bool(h.trend_up.iat[i])
        if (side == 1) != up:
            return False, (f"{WITH_TREND[key]}の合図なのに、大きな流れ (20日平均) が{'上向き' if up else '下向き'}で"
                           f"{'売り' if side == -1 else '買い'}になっている")
    return True, ""


def review_open(h: pd.DataFrame, dry=False) -> list[tuple[str, str, str]]:
    """見張り中の合図 (利用者が自分で登録したものは除く) を点検。食い違いがあれば取り消しの通知を作り、見張りを閉じる"""
    from . import positions
    ps = positions.load()
    out, keep = [], []
    now_px = float(h.Close.iat[-1])
    for p in ps:
        if p.get("key") == "U":
            keep.append(p); continue
        t = pd.Timestamp(p["opened"], unit="s", tz="UTC") - pd.Timedelta(hours=1)
        j = h.index.searchsorted(t, side="right") - 1
        if j < 0:
            keep.append(p); continue
        ok, why = rule_ok(p["key"], p["side"], h, j)
        if ok:
            keep.append(p); continue
        pips = p["side"] * (now_px - p["entry"]) * 100
        word = "売り" if p["side"] == -1 else "買い"
        body = (f"**{word} {p['entry']:.3f} の合図を取り消します (システムの誤り)**\n"
                f"理由: {why}。検証済みの作戦の条件を満たしていませんでした\n"
                f"今 {now_px:.3f} ({pips:+.0f}pips)\n━━━━━━━━━━\n"
                "・この合図で入っている場合は、決済を検討してください (この合図は作戦の根拠がありません)\n"
                "・損切りの注文 ({:.3f}) が残っていれば、決済するまでは消さないでください\n"
                "・見張りはここで終えます".format(p["stop"]))
        out.append(("wait", f"⚠️ 合図の取り消し USD/JPY {word} {p['entry']:.3f}", body))
        if not dry:
            positions._record(p, now_px, "取り消し (作戦の条件の食い違い)", int(pd.Timestamp.now(tz="UTC").timestamp()))
    if out and not dry:
        positions.save(keep)
    return out


# ---------------------------------------------------------------- 監査AI・点検部隊の指摘を判断に使う (2026-11-27 利用者の指摘: 意見を言うだけで参考にされていない)
# 今の売買の判断に関わるものだけ (記録の遅れでは止めない)。
# 2026-12-24 見直し5: 『合図と作戦の条件』『損切り・利確の向き』は過去の合図の記録を読み返す点検なので、NG でも新しい合図は止めない (知らせと台帳だけ)。
# 12/17 12:45 の1行の NG で、関係のない合図が 12/23 まで全部止まった (16件)。代わりに、今送る合図そのものを this_signal_ok と rule_ok で確かめる
CRITICAL = ("見張り中の取引", "通知している作戦の根拠")
MAX_OFF = 1.0       # 入る値段が今の値段からこれ (円) 以上離れていれば送らない


def inspector_block(hours=2, key: str | None = None) -> list[str]:
    """点検部隊の直近の結果で、売買の判断に関わる問題 (CRITICAL) が NG のままなら、その内容を返す。
    2026-12-03: 『見張り中の取引』『通知している作戦の根拠』は、問題の中に名前が出てくる作戦だけを止める
    (それまでの13回は誤報か別の作戦の問題で、関係の無い作戦の合図まで全部止めていた)"""
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "journal", "inspector.csv")
    try:
        d = pd.read_csv(path)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:65", _qe)
        return []
    d = d[pd.to_datetime(d.time_utc, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)]
    if d.empty:
        return []
    last = d.groupby("check").tail(1)
    bad = last[(last.check.isin(CRITICAL)) & (last.ok.astype(str) != "True")]
    import re as _re
    if key:
        mine = lambda r: bool(_re.search(rf"(?<![A-Za-z]){_re.escape(key)}(?![A-Za-z])", str(r.detail)))
        bad = bad[[mine(r) for r in bad.itertuples()]]
    return [f"{r.check}: {str(r.detail)[:80]}" for r in bad.itertuples()]


def audit_notes(hours=1.5) -> list[str]:
    """監査AIの直近の指摘 (毎時の会議の記録の『監査』欄)"""
    import os
    try:
        o = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "journal", "org.csv"), usecols=["time_utc", "監査"])
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:80", _qe)
        return []
    o = o[pd.to_datetime(o.time_utc, utc=True) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)].dropna()
    if o.empty:
        return []
    return [x.strip() for x in str(o["監査"].iat[-1]).split(";") if x.strip()]


FLOW_KEYS = ("TL", "TLB")   # 流れ×タイミング (組織A・B)
SHOCK_KEYS = ("SF", "S")     # 荒れた動きに乗る作戦。値動きの荒さ・指標の前後を理由には止めない (利用者の指摘 K002)


def this_signal_ok(side: int, entry: float | None, stop: float | None, target: float | None = None, price: float | None = None) -> tuple[bool, str]:
    """今送る合図そのものの点検: 損切り・利確が正しい側にあるか、入る値段が今の値段から離れすぎていないか。数字が読めない時も止める"""
    num = lambda x: x is not None and float(x) == float(x) and abs(float(x)) != float("inf")
    if side not in (1, -1):
        return False, f"向きが読めない ({side})"
    if entry is None and stop is None:
        return True, ""
    if not num(entry) or not num(stop):
        return False, f"入る値段か損切りが読めない ({entry}→{stop})"
    if side * (float(entry) - float(stop)) <= 0:
        return False, f"損切りが逆側 ({float(entry):.3f}→{float(stop):.3f})"
    if target not in (None, "") and num(target) and side * (float(target) - float(entry)) <= 0:
        return False, f"利確が逆側 ({float(entry):.3f}→{float(target):.3f})"
    if price is not None and num(price) and abs(float(entry) - float(price)) > MAX_OFF:
        return False, f"入る値段 {float(entry):.3f} が今の値段 {float(price):.3f} から{MAX_OFF * 100:.0f}pips以上離れている"
    return True, ""


def gate(side: int, key: str | None = None, entry: float | None = None, stop: float | None = None, target: float | None = None,
         price: float | None = None, fresh: bool = False) -> tuple[bool, list[str]]:
    """合図を送る前の最終関門。(止める?, 通知に書く注意)。
    - 今送る合図そのものの向き・値段がおかしい → 止める (2026-12-24 見直し5)
    - 点検部隊が売買の判断に関わる問題を見つけたまま → 止める
    - fresh=True (合図に使った足が今のものだと確かめ済み) なら、毎時の足の遅れ (『データの遅れ』) では止めない (2026-12-29: 12/25 9:55 の
      五十日の売りは、1分足は届いていたのに、毎時の足の遅れで送られなかった)
    - 監査AIの指摘 → 通知の注意に必ず書く。『1人の意見でほぼ決まっている』会議の向きと逆の合図は注意を強める"""
    ok, why = this_signal_ok(side, entry, stop, target, price)
    if not ok:
        return True, [f"この合図の点検で止めた: {why}"]
    blk = inspector_block(key=key)
    if blk:
        return True, ["点検部隊が問題を検出中のため送らない: " + " / ".join(blk)]
    try:   # 1日の損失の上限 (2026-12-04 利用者の指示)。作戦の例外なし
        from .org import money as _mo
        ds = _mo.day_stop()
        if ds:
            return True, [ds]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:day_stop", _qe)
    notes = [f"監査AI: {x}" for x in audit_notes()]
    try:   # 統括AI (組織の最上位) の直近の判断
        import os
        b = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "journal", "boss.csv")).iloc[-1]
        if pd.Timestamp(b.time_utc, tz="UTC") >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=1.5):
            if b.boss == "停止":
                # 止めた理由のうち『点検部隊の報告』は、上の inspector_block(key) で作戦ごとに確かめ済み (この作戦に関係する問題なら、もう止めている)
                # ボスが止める理由は2つだけ (B1 点検部隊の報告 / B2 リスク統括が警戒)。点検の報告の文の中にも ' / ' があるので、言葉で見分ける
                rest = "リスク統括が警戒" if "リスク統括が警戒" in str(b.overrides) else ""
                if rest and fresh and "データの遅れ" in _risk_names() and not _risk_names(True):
                    return False, ["統括AI: 停止中 (毎時の足の遅れ) だが、合図に使った足は新しいので送る"] + notes
                if not rest and "点検部隊の報告" in str(b.overrides):
                    return False, ["統括AI: 停止中 (点検の問題) だが、この作戦には関係しない問題なので送る"] + notes
                # 止めた理由がリスク統括の『警戒』だけで、その中身が作戦ごとの『止めなくてよい理由』だけなら送る (2026-12-02 利用者の方針:
                # 検証で不利とわかっている時だけ止める)。止めなくてよい理由の根拠 (23年):
                #  急変の作戦: 値動きが普段の2.5倍以上の時の SF +0.13R (作る +0.08 / 確かめ +0.19)
                #  流れ×タイミング: 損失の上限で止まる取引 日 作る +0.37R / 確かめ +0.42R・週 +0.28 / +0.60。けん制の時期の買い +0.12R (ふだん +0.13R)
                #  SF・S・TF (2026-12-03): 損失の上限で止まる取引は 2〜17回で、作る・確かめるの向きがそろわない (止めて良くなる根拠なし)。
                #   けん制の時期の買い SF 15回 +0.65R・S 12回 -0.02R (ふだん +0.08 / -0.13) → 止めない。TF 7回 -0.40R (ふだん +0.82) → 止める
                ok_names = {"TL": ("資金管理", "介入警戒"), "TLB": ("資金管理", "介入警戒"), "MC": ("資金管理", "介入警戒"), "MC4": ("資金管理", "介入警戒"), "D1": ("資金管理", "介入警戒"),
                            # 五十日の朝の買い (GTB): 20日の高値圏で円安の時も 23年 +0.21R (作る +0.25 / 確かめ +0.16) → 止めない。
                            # 9:55 の売り (GT) は同じ時 作る +0.10 / 確かめ 0.00 → 止めたまま (2026-12-29)
                            "GTB": ("資金管理", "介入警戒"),
                            "SF": ("値動き異常", "指標警戒", "週末・時間帯", "資金管理", "介入警戒"),
                            "S": ("値動き異常", "指標警戒", "週末・時間帯", "資金管理", "介入警戒"),
                            "TF": ("資金管理",)}.get(key or "", ())
                if rest == "リスク統括が警戒" and ok_names and _risk_only(ok_names, fresh) and ("介入警戒" not in _risk_names() or _iv_stage() < 4):
                    why = "・".join(x for x in _risk_names() if x in ok_names)
                    tail = "。滑りに注意" if key in SHOCK_KEYS else ""
                    return False, [f"統括AI: 停止中 ({why}) だが、この作戦は23年の検証で止めない方が成績が良い (または止める根拠が無い) ので送る{tail}"] + notes
                return True, [f"統括AIが停止中: {b.overrides}"]
            if int(b.direction) == -side:
                notes = ["統括AIの見立てと逆向き (検証済みの作戦なので送るが、慎重に)"] + notes
            else:
                notes = ["統括AI: 承認 (検証済みの作戦・点検の問題なし)"] + notes
    except Exception as e:
        print("統括AIの判断を読めませんでした:", e)
    return False, notes


def stopped_notice(notes: list[str]) -> None:
    """点検部隊の問題で合図を止めた時、相場のチャンネルに1日1回 (日本時間) 知らせる (2026-12-23: 点検の誤りで6日間 合図が止まり、
    督促は別のチャンネルに出ていて利用者が気づけなかった)。他の理由 (リスク統括・損失の上限) で止めた時は送らない。失敗しても本体は止めない"""
    if not notes or not notes[0].startswith(("点検部隊が問題を検出中", "この合図の点検で止めた")):
        return
    try:
        import os
        from . import notify
        title = "⚠️ チャンス通知が止まっています"
        now = pd.Timestamp.now(tz="UTC")
        p = os.path.join(os.path.dirname(__file__), "..", "journal", "notify_log.csv")
        if os.path.exists(p):
            d = pd.read_csv(p, dtype=str, on_bad_lines="skip")
            d = d[d.title.astype(str).str.startswith(title)]
            if (pd.to_datetime(d.time_utc, utc=True).dt.tz_convert("Asia/Tokyo").dt.date == now.tz_convert("Asia/Tokyo").date()).any():
                return
        notify.send(title, "合図は出ましたが、システムの点検の問題で送りませんでした。直るまで新しい合図は届きません。\n"
                    f"理由: {notes[0][:300]}\n今日はこの知らせをもう送りません。Claude に修正を頼んでください", 16776960, ops=False)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:stopped_notice", _qe)


def cost_gate(entry: float, stop: float) -> tuple[bool, str]:
    """手数料の確認 (利用者の指摘 K001): 手数料が損切り幅の2割以上なら送らない、1割以上なら注意。重要指標の5分以内は広がると見る"""
    from . import costs
    near = False
    try:
        from . import calendar as cal
        now = pd.Timestamp.now(tz="UTC")
        near = any(abs((e["time"] - now).total_seconds()) <= 300 for e in cal.events(impacts=("High",)))
    except Exception as e:
        print("指標の時刻を確かめられませんでした:", e)
    verdict, txt = costs.check(entry, stop, event_near=near)
    return verdict == "見送り", txt


def _risk_names(fresh: bool = False) -> list[str]:
    """直近の統括AIの記録で、『警戒』にしたリスクの担当 (『注意』だけの担当は止める理由ではないので含めない。2026-12-29。前の形の記録には
    その区別が無いので全部)。fresh=True (合図に使った足が新しい) なら、毎時の足の遅れは除く"""
    import os
    try:
        b = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "journal", "boss.csv")).iloc[-1]
        v = b.get("risk_heavy")
        v = v if isinstance(v, str) and v else b.get("risk_names", "")
        return [x for x in str(v).split("|") if x and x != "nan" and not (fresh and x == "データの遅れ")]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:_risk_names", _qe)
        return ["不明"]


def _risk_only(allowed: tuple, fresh: bool = False) -> bool:
    """リスクの理由が allowed の担当だけか"""
    names = _risk_names(fresh)
    return bool(names) and all(x in allowed for x in names)


def _iv_stage() -> int:
    """今の介入警戒の段階 (読めなければ 4 = 止める側に倒す)"""
    try:
        from . import specialists as sp
        from .org import analysts as an
        return int(an.intervention_now(sp.headlines(query="為替介入 OR 財務官 OR 財務相", hours=48) + sp.headlines(hours=24))["stage"])
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:_iv_stage", _qe)
        return 4


def _risk_only_wild() -> bool:
    """直近の統括AIの記録で、リスクの理由が値動き異常・指標警戒・週末/時間帯だけか (介入警戒・連敗などが入っていれば False)"""
    import os
    try:
        b = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "journal", "boss.csv")).iloc[-1]
        names = _risk_names()
        return bool(names) and all(x in ("値動き異常", "指標警戒", "週末・時間帯") for x in names)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("signal_audit:140", _qe)
        return False
