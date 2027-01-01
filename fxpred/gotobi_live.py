"""組織F: 五十日の仲値の前後。2026-12-10 から**通知する** (利用者『よいなら実装してみて』。それまでは記録だけ)。
流れに乗る組織A〜D とは別の理由 (輸入企業のドル買いが 9:55 の仲値で終わる) で動く、通常の相場の作戦。
2026-12-10 の決まり (23年・1分足・往復0.4pips・損切り15pips):
  GTB 8:00 に買い → 9:55 に手じまい: +0.129R・勝率52% (作る +0.102 / 確かめ +0.159)。10分遅れても +0.098R
  GT  9:55 に売り → 12:00 に手じまい: +0.236R・勝率55% (作る +0.235 / 確かめ +0.237)。遅れに弱い (3分遅れ +0.142R・10分遅れ +0.070R)
  → 売りは 9:40〜9:54 に『9:55 ちょうどに売る準備を』の予告を1回送り、9:55 の後の通知は10分以内だけ送る (それより遅い回は記録だけ)
以下は 2026-12-05 時点の説明:
週末の研究所の時刻で決まる取引 (journal/weekend_events.csv) で見つかった:
  五十日 (5・10・15・20・25日と月末。休みなら前の営業日) の 9:55 に売り、11:00 に手じまい。
  23年 (1分足・往復0.4pips): 1回 +2.81pips (作る +2.40 / 確かめ +3.26・t 5.6・2022年以降 +3.97・プラスの年 22/23)、他の平日は +0.70
  ばらつき (1回の標準偏差) は約16pips と大きい。研究は損切りなし。見張りでは念のため 30pips の損切りを置く (研究ではほぼ届かない幅)
- 5分監視 (quick.py) から呼ぶ。9:55〜10:40 (日本時間) に初めて動いた回で、9:55 に始まる1分足の始値で紙の上の売りを記録する
  (監視が遅れても入る値段は 9:55。損切りの判定も 9:55 からの1分足でたどる)
- 手じまいは positions.check の期限 (11:00 に始まる1分足の始値)
- 2026-12-06 朝の買いも足した (GTB): 五十日の 8:00 に買い、9:55 に手じまい。23年: 1回 +2.09pips (作る +1.93 / 確かめ +2.26・2022年以降 +2.16)・
  勝率 57% (作る58%/確かめ56%)・プラスの年 20/23・手数料2倍 (0.8pips) でも +1.69・五十日以外の日は +0.28 (効果は五十日だけ)。
  8:00 は早朝の薄い時間 (5〜7時) の後で、手数料は1.25倍の時間帯。売りと続けると 1日 +4.89pips・勝率 61%
本番の成績を見てから、通知するかを利用者と決める"""
import json
import os

import pandas as pd

KEY = "GT"
STOP_PIPS = 15        # 2026-12-10 30 → 15 (23年で R に直して確かめた幅)
HOL = os.path.join(os.path.dirname(__file__), "..", "config", "jp_holidays.json")


def _holidays() -> set:
    try:
        return {pd.Timestamp(x).date() for x in json.load(open(HOL))["days"]}
    except Exception:
        return set()


def is_gotobi(day: pd.Timestamp, hol: set | None = None) -> bool:
    """day (日本時間の日付) が五十日の取引日か。5・10・15・20・25日・月末が休みなら、その前の営業日に移す"""
    hol = _holidays() if hol is None else hol
    biz = lambda t: t.weekday() < 5 and t.date() not in hol
    day = pd.Timestamp(day).normalize()
    if not biz(day):
        return False
    end = day + pd.offsets.MonthEnd(0)
    for dd in (5, 10, 15, 20, 25, None):
        t = end if dd is None else day.replace(day=dd)
        while not biz(t):
            t -= pd.Timedelta(days=1)
        if t == day:
            return True
    return False


def _biz(t, hol) -> bool:
    return t.weekday() < 5 and t.date() not in hol and not (t.month == 12 and t.day == 31) and not (t.month == 1 and t.day <= 3)


def strength(day: pd.Timestamp, hol: set | None = None) -> dict:
    """五十日のうち、効果が大きかった日 (2026-12-30 reports/flows_study.md)。
    買い: 次の営業日まで4日以上 (3連休以上の前)。売り: 四半期末 (3・6・9・12月) の最後の5営業日。止めたり量を変えたりはしない (知らせるだけ)"""
    hol = _holidays() if hol is None else hol
    day = pd.Timestamp(day).normalize()
    nxt = day + pd.Timedelta(days=1)
    while not _biz(nxt, hol):
        nxt += pd.Timedelta(days=1)
    left = sum(_biz(t, hol) for t in pd.date_range(day, day + pd.offsets.MonthEnd(0)))
    return {"GTB": (nxt - day).days >= 4, KEY: day.month % 3 == 0 and left <= 5}


STRONG = {"GTB": "⭐ **強い五十日 (3連休以上の前)**: 23年の買いは平均 +0.35R・勝率66% (ふつうの五十日 +0.08R・52%)。172回だけの成績なので、必ず勝つ日ではない",
          "GT": "⭐ **強い五十日 (四半期末)**: 23年の売りは平均 +0.60R・勝率62% (ふつうの五十日 +0.16R・54%)。165回だけの成績なので、必ず勝つ日ではない"}


def _eve_notice(st, now_epoch) -> list:
    """五十日の前の平日の21時台に1回。8:00 は寝ている時間なので、前の晩に予約の準備ができるように (2026-12-30)"""
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    today = f"{now:%Y-%m-%d}"
    if now.hour != 21 or now.weekday() >= 5 or st.get("gt_eve") == today or not (_notify_on(KEY) or _notify_on("GTB")):
        return []
    d = now.tz_localize(None).normalize() + pd.offsets.BDay(1)
    if not is_gotobi(d):
        return []
    st["gt_eve"] = today
    k = strength(d)
    return [(f"🌙 次の五十日の準備 {d:%m/%d}({'月火水木金'[d.weekday()]}) USD/JPY",
             "\n".join([f"・**8:00 に買い → 9:55 に手じまい** (損切り {STOP_PIPS}pips)", f"・**9:55 に売り → 12:00 に手じまい** (損切り {STOP_PIPS}pips)"]
                       + [STRONG[x] for x in ("GTB", KEY) if k[x]]
                       + ["時刻を指定できる注文 (時間指定の成行) が使える会社なら、今のうちに予約できます。損切りも一緒に置けるかを確かめてください",
                          "当日に介入や大きなニュースがあれば見送り。予約した場合は取り消しを忘れずに"]), 3447003)]


LEGS = [   # (作戦, 向き, 入る (時, 分), 見張る終わり (時, 分), 状態の名前)
    ("GTB", 1, (8, 0), (8, 45), "gtb_day"),
    (KEY, -1, (9, 55), (10, 40), "gt_day"),
]


SEND_WITHIN = {"GTB": 15, KEY: 4}     # 入る時刻から何分以内なら通知するか (それより遅い回は記録だけ)。GT 10→4 (2026-12-29): 6分遅れは確かめる期間 +0.057R (t 1.2)・10分遅れは +0.013R で、得がほぼ消える


def check(st: dict, now_epoch: int, bars: list, dry: bool = False) -> list:
    out = []
    try:
        out += _exit_notice(st, now_epoch)
    except Exception as e:
        print("(組織F) 手じまいの予告のエラー:", e)
    try:
        out += _pre_notice(st, now_epoch, dry, bars[-1][4] if bars else None)
    except Exception as e:
        print("(組織F) 予告のエラー:", e)
    try:
        out += _eve_notice(st, now_epoch)
    except Exception as e:
        print("(組織F) 前の晩の知らせのエラー:", e)
    for leg in LEGS:
        r = _leg(st, now_epoch, bars, dry, *leg)
        if r:
            out.append(r)
    return out


def _notify_on(key: str) -> bool:
    try:
        from . import scan
        return key in scan.notify_keys()
    except Exception:
        return False


def _exit_notice(st, now_epoch) -> list:
    """8:00 の買いを持っている人へ、9:55 の手じまいの予告 (2026-12-30: それまでは 9:55 を過ぎてから『期限で決済』を送っていて、利用者の手じまいが 10:02 になり +0.4 → -7.4pips)"""
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    today = f"{now:%Y-%m-%d}"
    if not (9 * 60 + 40 <= now.hour * 60 + now.minute < 9 * 60 + 55) or st.get("gtb_exit") == today or not is_gotobi(now.tz_localize(None)):
        return []
    from . import positions
    t0 = int(now.normalize().timestamp()) + 7 * 3600
    mine = [p for p in positions.load() if p.get("key") == "U" and p["side"] == 1 and p["opened"] >= t0]
    if not mine and not _notify_on("GTB"):
        return []
    st["gtb_exit"] = today
    own = "".join(f"\n・あなたの登録: 買い {p['entry']:.3f}" for p in mine)
    return [("⏰ 9:55 ちょうどに手じまい USD/JPY (五十日の朝の買い)",
             "朝の買いを持っているなら、**9:55 ちょうどに決済**する作戦です。9:55 の後は下がりやすいので、次の通知を待たず、時計を見て決済してください" + own, 15548997)]


def _pre_notice(st, now_epoch, dry, price=None) -> list:
    """売りは遅れに弱いので、9:40〜9:54 に予告を1回 (五十日だけ)"""
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    if not (9 * 60 + 40 <= now.hour * 60 + now.minute < 9 * 60 + 55) or not _notify_on(KEY):
        return []
    today = f"{now:%Y-%m-%d}"
    if st.get("gt_pre") == today or not is_gotobi(now.tz_localize(None)):
        return []
    st["gt_pre"] = today
    from .fmt import org_label
    units = ""
    if price:
        try:      # 9:55 ちょうどに入れるよう、通貨数を予告に書く (9:55 の後の通知を待つと遅れる。2026-12-29)
            from . import sizing
            from .org import council
            units = "\n━━━━━━━━━━\n" + sizing.marker(price, round(price + STOP_PIPS / 100, 3), KEY, None, council.cap_for(KEY))
        except Exception as e:
            print("(組織F) 予告の通貨数のエラー:", e)
    star = STRONG[KEY] + "\n" if strength(now.tz_localize(None))[KEY] else ""
    return [(f"{org_label(KEY)}⏰ 予告: 9:55 ちょうどに売り USD/JPY (五十日の仲値)",
             star + "今日は五十日。**9:55 の仲値が決まった直後に売り**、12:00 に手じまう作戦です。\n"
             f"・損切りは入った値段の {STOP_PIPS}pips 上\n"
             "・23年: 1回平均 +0.24R・勝率55% (作る +0.24R / 確かめ +0.24R)。輸入企業のドル買いが仲値で終わり、その後に戻りやすい\n"
             "・**時刻がすべて**: 9:54 なら +0.17R、9:55 ちょうど +0.24R、1分遅れ +0.14R、3分遅れ +0.10R、6分遅れ +0.06R (2016年〜)。"
             "3分を過ぎたら見送ってください\n"
             "・日本時間 9:55 の直後にもう1通送りますが、それを待つと遅れます。時計を見て 9:55 に入ってください" + units, 3447003)]


def _bar_at(bars, te):
    """入る時刻の1分足。まだ届いていなければ、直前2分以内の足の終わりの値 (5分待つと得が減る。2026-12-29)"""
    b = [x for x in bars if x[0] == te]
    if not b or b[0][1] is None:
        p_ = [x for x in bars if te - 120 <= x[0] < te and x[4] is not None]
        b = [(te, p_[-1][4])] if p_ and bars[-1][0] < te else []
    return b if b and b[0][1] is not None else []


def _wait_bar(bars, te, now_epoch, fetch=None, sleep=None, tries=4, step=20):
    """2026-12-30 の 9:55 の売りは、見張りが 9:55:46 に回った時に足が1本も届いておらず、次の回 (6分後) では期限の4分を過ぎて送れなかった。
    その場で20秒おきに取り直す (最長80秒。五十日の入る時刻だけ)。最後まで届かなければ、5分以内の最後の値を使う。戻り値 (足, 待った秒)"""
    import time
    from . import quick
    fetch, sleep, w = fetch or quick.fetch_1m, sleep or time.sleep, 0
    for _ in range(tries):
        sleep(step); w += step
        try:
            bars = fetch() or bars
        except Exception as e:
            print("(組織F) 1分足の取り直しに失敗:", type(e).__name__)
        b = _bar_at(bars, te)
        if b:
            return b, w
    p_ = [x for x in bars if te - 300 <= x[0] < te and x[4] is not None]
    return ([(te, p_[-1][4])] if p_ else []), w


def _leg(st, now_epoch, bars, dry, key, side, t0, t1, sk):
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    h = now.hour + now.minute / 60
    if not (t0[0] + t0[1] / 60 <= h < t1[0] + t1[1] / 60):
        return
    today = f"{now:%Y-%m-%d}"
    if st.get(sk) == today:
        return
    if not is_gotobi(now.tz_localize(None)):
        st[sk] = today
        return
    te = int(now.replace(hour=t0[0], minute=t0[1], second=0, microsecond=0).timestamp())
    b = _bar_at(bars, te)
    import time as _time
    if not b and not dry and 0 <= now_epoch - te < 120 and abs(_time.time() - now_epoch) < 120:      # 本番で、入る時刻の直後だけ
        b, w_ = _wait_bar(bars, te, now_epoch)
        now_epoch += w_
    if not b:
        # 2026-12-10: 見張りは入る時刻の約40秒後に回るので、Yahoo にまだその1分足が無いことがある。
        # 前は ここで『今日は済み』にして二度と試さず、12/10 は GTB・GT とも記録も通知も出なかった → 済みにせず次の回 (5分後) にもう一度
        print(f"(組織F) {t0[0]}:{t0[1]:02d} の1分足がまだ無い。次の回にもう一度 ({key})")
        return
    st[sk] = today
    e = float(b[0][1])
    from . import positions, scan
    if any(p.get("key") == key for p in positions.load()):
        return
    stop = round(e - side * STOP_PIPS / 100, 3)
    word = "買い" if side == 1 else "売り"
    cond = "五十日の仲値の前" if side == 1 else "五十日の仲値の後"
    late = (now_epoch - te) / 60
    send, why = _notify_on(key), ""
    if send and late > SEND_WITHIN[key]:
        send, why = False, f"遅れ {late:.0f}分 (通知は {SEND_WITHIN[key]}分以内だけ)"
    notes = []
    if send:
        from . import signal_audit
        blk, notes = signal_audit.gate(side, key=key, entry=e, stop=stop, price=bars[-1][4], fresh=True)
        if blk:
            send, why = False, "関門: " + " / ".join(notes)[:80]
            if not dry:
                signal_audit.stopped_notice(notes)
    if send:      # どの組織でも、同じ向きの取引を見張り中なら新しい通知は送らない (2026-12-04 利用者の指示)
        uc = positions._user_closed()
        held = [p for p in positions.load() if p["side"] == side and not p.get("silent") and p.get("key") != "TF" and p["id"] not in uc]
        if held:
            send, why = False, "同じ向きを見張り中 (" + ", ".join(p["key"] for p in held) + ")"
    if not send:
        if not dry:
            scan.log_signal(pd.Timestamp(te, unit="s", tz="UTC"), key, {"side": side, "entry": e, "stop": stop, "target": None}, 0,
                            "記録のみ(組織F 見張り)" + (f" {why}" if why else ""), sent=False, conditions=cond)
            positions.add(side, e, stop, e + side * 50.0, key, te, silent=True)
        print(f"(組織F 五十日の仲値) 紙の上で {word} {e:.3f} ({t0[0]}:{t0[1]:02d}) 損切り {stop:.3f} {why}")
        return
    from . import fmt, sizing
    from .org import council
    end = "9:55" if key == "GTB" else "12:00"
    reasons = [("五十日の朝は輸入企業のドル買いが 9:55 の仲値に向けて集まりやすい" if side == 1 else
                "五十日の仲値 (9:55) が決まると輸入企業のドル買いが終わり、その後は戻りやすい"),
               "流れに乗る組織A〜D とは別の理由で動く、通常の相場で戦う作戦 (組織F)",
               f"{end} に手じまい (時刻で決まる作戦。利確の値は置かない)"]
    if strength(now.tz_localize(None))[key]:
        reasons = [STRONG[key]] + reasons
    cautions = [f"入る値段は {t0[0]}:{t0[1]:02d} の値段 {e:.3f} で数える (この通知は {late:.0f}分後)"] + notes
    if key == KEY:
        cautions = ["遅れに弱い: 9:55 から3分遅れると +0.14R・10分遅れると +0.07R。遅れたら見送るのも可"] + cautions
    title, body = fmt.signal(side, e, stop, None, 0, reasons, cautions, f"{end} まで", None, key=key)
    import re as _r2   # 時刻で手じまう作戦なので、決まり文句の利確の目安と『5割未満でもプラス』を直す
    body = _r2.sub(r"\*\*利確 [0-9.]+\*\*（[+-]?\d+pips）", f"利確は置かず **{end} に手じまい**", body)
    body = body.replace("損切りより利益を大きく取るので5割未満でもプラス", "時刻で手じまう作戦")
    body += "\n━━━━━━━━━━\n" + sizing.marker(e, stop, key, None, council.cap_for(key))
    if not dry:
        import re as _re
        _w = _re.search(r"勝率 (\d+)%", title)
        scan.log_signal(pd.Timestamp(te, unit="s", tz="UTC"), key, {"side": side, "entry": e, "stop": stop, "target": None},
                        int(_w.group(1)) if _w else 0, word, sent=True, conditions=f"{cond} (組織F)")
        positions.add(side, e, stop, e + side * 50.0, key, te)
    print(f"(組織F 五十日の仲値) 通知 {word} {e:.3f} 損切り {stop:.3f}")
    return (title, body, 5763719 if side == 1 else 15548997)
