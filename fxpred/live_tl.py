"""流れ × タイミングの通知 (利用者の手法 2026-11-27)。5分監視から呼ぶ。中身は flowtiming.py (研究と同じ関数)。
- 15分足が確定するたび (0・15・30・45分の直後) に、Yahoo の15分足 (60日) で流れを計算し直す
- 流れの変化 (大きな流れ・4時間足のどちらかが変わった) は、その場で知らせる (日本時間 10時〜翌1時)
- 流れがそろった中でトレンド転換ラインを抜けたら、入る合図を送る。15分以内に入る前提 (遅れるほど不利)"""
import json
import os
import numpy as np
import pandas as pd

KEY = "TL"
# 2つの組織 (利用者の構想 2026-11-29: 少し違う組織をもう一つ用意し、両方からチャンスを通知して成果を競わせる)。
# 違いは流れの長さだけ (どちらも23年で作る・確かめる両方プラス)。同じ合図でも組織ごとに別々に通知する (利用者の指示)
# 15分以内に入れない時の指値 (2026-12-08 検証。深さATR・有効時間・23年の成績。成行が遅れるほど下がる: 組織A 15分遅れ +0.115R・1時間遅れ -0.009R)
LIMIT_ORDER = {"TL": (0.5, 4, "23年 +0.14R"),
               "MC": (0.5, 8, "23年 +0.08R")}
# 損切り幅 (=15分足の ATR) の最低 (2026-12-08 利用者『流石に負けすぎ』: 12/08 の A部・C部は損切り 4.4pips で、C部は7分で損切り)。
#  23年: 組織C は最低5pips で 平均 +0.059R → +0.068R (作る +0.039→+0.048 / 確かめ +0.082→+0.091 / 2022- +0.125→+0.137) と両方良い → 入れる。
#  組織A は確かめ +0.174→+0.190 だが作る +0.148→+0.141 と下がる → 入れない (どちらとも言えない)。ATR 4pips 未満の合図は 2022年以降 A -0.56R・C -0.57R
MIN_ATR = {"MC": 0.05}
ORGS = {"TL": dict(name="組織A", big=3.0, mid=0.5), "TLB": dict(name="組織B", big=5.0, mid=1.0)}


def _bars15() -> pd.DataFrame | None:
    try:
        import yfinance as yf
        x = yf.download("USDJPY=X", period="60d", interval="15m", progress=False, auto_adjust=False)
        x.columns = x.columns.get_level_values(0)
        x.index = pd.to_datetime(x.index, utc=True)
        x = x[["Open", "High", "Low", "Close"]].dropna()
        return x[x.index + pd.Timedelta(minutes=15) <= pd.Timestamp.now(tz="UTC")]     # 確定した足だけ
    except Exception as e:
        print("15分足を取れませんでした (yfinance):", e)
    try:   # 代わり: チャート API を直接 (query1 → query2)。2026-12-08 組織の問題⑨
        from .quick import chart
        r = chart("15m", "60d")
        q = r["indicators"]["quote"][0]
        x = pd.DataFrame({"Open": q["open"], "High": q["high"], "Low": q["low"], "Close": q["close"]},
                         index=pd.to_datetime(r["timestamp"], unit="s", utc=True)).dropna()
        print("15分足は代わりの取り方で取得")
        return x[x.index + pd.Timedelta(minutes=15) <= pd.Timestamp.now(tz="UTC")]
    except Exception as e:
        print("15分足を取れませんでした (代わりも失敗):", e)
    try:   # 2026-12-10: Yahoo が両方だめな時は Twelve Data (別の会社。利用者が登録)
        from . import twelve
        x = twelve.bars15()
        if x is not None and len(x):
            print("15分足は Twelve Data から取得 (Yahoo が取れなかった)")
            return x
    except Exception as e:
        print("Twelve Data も失敗:", e)
    return None


def check(st: dict, now_epoch: int, price: float, dry=False) -> list[tuple[str, str, int]]:
    now = pd.Timestamp(now_epoch, unit="s", tz="UTC")
    if now.minute % 15 > 6:
        return []
    slot = f"{now.floor('15min'):%Y-%m-%d %H:%M}"
    if st.get("tl_slot") == slot:
        return []
    st["tl_slot"] = slot
    from . import explore as ex, flowtiming as ft, fmt, positions, scan, signal_audit
    raw = _bars15()
    _hb = __import__("fxpred.heartbeat", fromlist=["beat"])
    if raw is None or len(raw) < 2500:
        st.pop("tl_slot", None)            # 取れなかった時は『済み』にせず、次の回 (5分後) にもう一度 (2026-12-29。それまではその15分の合図を捨てていた)
        if not dry:
            _hb.beat("15分足の判定", False, f"15分足を取れない・足りない ({0 if raw is None else len(raw)}本)")
        return []
    # 2026-12-10 (ChatGPT との議論『心拍が正常でも判定が止まっていることがある』): 動いた印ではなく、最新の15分足を判定できたかで印を出す。
    # 印の備考に、動いたコードの版と設定の指紋を残す (『いつの間にか違うことをしている』を後から追えるように)
    _age = (pd.Timestamp(now) - (raw.index[-1] + pd.Timedelta(minutes=15))).total_seconds() / 60
    if not dry:
        if _age <= 35:
            _hb.beat("15分足の判定", True, _hb.version())
        else:
            _hb.beat("15分足の判定", False, f"最新の15分足が {_age:.0f}分前のまま (Yahoo の更新が止まっている疑い)")
    if not dry and _age > 12:               # 最後の足がまだ届いていない・止まっている: 古い足の合図を今の合図として送らず、次の回にもう一度 (2026-12-29)
        print(f"(流れ×タイミング) 確定した最新の15分足がまだ無い ({_age:.0f}分前の足まで)。次の回にもう一度")
        st.pop("tl_slot", None)
        return []
    d = ex.bars(tf=None, src=raw.copy())
    d = d[d.atr > 0]
    out = []
    jh = (now + pd.Timedelta(hours=9)).hour
    active = jh >= 10 or jh < 1
    # 組織A (流れ×タイミング) だけは 8〜10時も 23年でプラス (+0.087R・作る +0.059 / 確かめ +0.112 / 2022年以降 +0.083)。
    # 1〜8時は全部の組織でマイナス (組織A -0.20〜-0.28R・組織C -0.17〜-0.44R) なので送らない。
    # 利用者が朝から起きている日 (config/notify.json の early_a の日付) だけ、組織Aを8時から送る (2026-12-07 利用者『今日ずっと起きてる』)
    try:
        _ea = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "notify.json"))).get("early_a", [])
    except Exception:
        _ea = []
    active_a = active or (8 <= jh < 10 and f"{(now + pd.Timedelta(hours=9)):%Y-%m-%d}" in _ea)
    # 流れの変化
    f = ft.flow_state(d)
    prev = st.get("tl_flow")
    st["tl_flow"] = f
    if prev and (prev["big"] != f["big"] or prev["mid"] != f["mid"]) and active:
        ch = []
        if prev["big"] != f["big"]:
            ch.append(f"大きな流れ (3日) が {'上→下' if f['big'] == -1 else '下→上'}")
        if prev["mid"] != f["mid"]:
            ch.append(f"中くらいの流れ (半日) が {'上→下' if f['mid'] == -1 else '下→上'}")
        out.append((f"🔄 流れの変化 USD/JPY {price:.3f}", " / ".join(ch) + f"\n今の流れ: {ft.words(f)}", 9807270))
    try:   # 取った15分足を、別のプロセスの AI の研究室のために書き出すだけ (読み取り専用の共有。取得を増やさない)
        import os as _os
        _os.makedirs("state/shared", exist_ok=True)
        d.to_pickle("state/shared/bars15.pkl")
    except Exception as e:
        print("15分足の書き出しに失敗:", e)
    try:   # 組織の競争リーグ (紙の上の取引を記録するだけ。通知しない)
        from . import league
        if not dry:
            league.record(d, now)
    except Exception as e:
        print("競争リーグのエラー:", e)
    sent = {}
    for key, o in ORGS.items():
        try:
            a_key = next(iter(sent), None)          # 先に通知した組織 (組織A)
            same = a_key is not None and sent[a_key][0] == int(ft.trendline_signal(d, big=o["big"], mid=o["mid"])[-1])
            msgs = _entry(key, o, d, now, price, active_a if key == "TL" else active, dry, silent=same)
            if msgs and same:
                # 同じ時・同じ向き → 1通にまとめる (利用者の指示: 被った通知として通知)
                side, idx = sent[a_key]
                t, b, col = out[idx]
                t = t.replace(fmt.org_label(a_key), "【組織1・A・B部 共通】", 1)   # 2026-12-08 名前の整理 (組織1・A部)
                out[idx] = (t, b + f"\n━━━━━━━━━━\n🤝 {fmt.org_label(key).strip('【】')} (流れ {o['big']:g}日+{o['mid']:g}日) も同じ合図。2つの組織の判断が一致", col)
            elif msgs:
                sent[key] = (int(ft.trendline_signal(d, big=o["big"], mid=o["mid"])[-1]), len(out))
                out += msgs
        except Exception as e:
            print(f"({o['name']}) 流れ×タイミングのエラー:", e)
    try:   # 勢いが逆へ変わったら利確 (組織C の MC だけ。2026-12-04 利用者の指摘『流れが変わったら本来得られた利益を逃す』)
        out += momentum_exit(d, now, price, dry)
    except Exception as e:
        print("(勢いの反転の決済) エラー:", e)
    # 組織C: 勢いの変わり目 (MACD)。2026-12-04 利用者の指示『毎日3通知を送れる様に』
    try:
        from . import macd_live
        ms = macd_live.signals(d)
        c_sent = None
        for key in ("MC", "MC4"):
            s = int(ms[key][-1])
            if not s:
                continue
            same = [k for k, v in sent.items() if v[0] == s]
            if same or (c_sent and c_sent[0] == s):        # 同じ時・同じ向きの合図は1通にまとめる
                idx = sent[same[0]][1] if same else c_sent[1]
                t_, b_, col_ = out[idx]
                out[idx] = (t_, b_ + f"\n━━━━━━━━━━\n🤝 組織1・C部 (MACD{'・4時間足の一目' if key == 'MC4' else ''}) も同じ向きの合図", col_)
                continue
            msgs = _entry(key, dict(name="組織C", big=3.0, mid=0.5), d, now, price, active, dry, sig=ms[key], reason=macd_live.REASON[key])
            if msgs:
                c_sent = (s, len(out))
                out += msgs
    except Exception as e:
        print("(組織C) MACD のエラー:", e)
    # 組織D: もみ合い放れ (2026-12-04 利用者の指示『トレンドの強さを参考に、一目・移動平均で確認して入る』)
    try:
        from . import breakout_live
        r = breakout_live.signals(d)
        s = int(r["D1"][-1])
        if s:
            done = [i for i, (t_, b_, _) in enumerate(out) if ("買い" in t_ if s == 1 else "売り" in t_) and "流れの変化" not in t_]
            if done:                                 # 同じ時・同じ向きの合図は1通にまとめる
                t_, b_, col_ = out[done[0]]
                out[done[0]] = (t_, b_ + f"\n━━━━━━━━━━\n🤝 組織1・D部 (もみ合い放れ) も同じ向きの合図: {breakout_live.reason(r)}", col_)
            else:
                out += _entry("D1", dict(name="組織D", big=3.0, mid=0.5), d, now, price, active, dry, sig=r["D1"], reason=breakout_live.reason(r))
    except Exception as e:
        print("(組織D) もみ合い放れのエラー:", e)
    return out


# 23年の比較 (2026-12-04、決済の仕方 7通り × いつでも/1R以上伸びた後 + 利益の確保 3通り。reports/technical_study.md):
#  組織A・B・D は今の決め方 (2Rで建値・4ATRで追いかけ) が最も良い。流れの変化で早く降りると勝ちは増えるが、大きく伸びる取引を切ってしまい平均が下がる
#  組織C (MC) だけは『1R 以上伸びた後に15分足の MACD ヒストグラムが逆になったら降りる』が良い: +0.078R → +0.089R (作る +0.055→+0.061 / 確かめ +0.104→+0.122)・勝ち 17%→27%
# 2026-12-06 置き換え: 組織C は『勢いの反転で降りる』をやめ、『日本時間0時か24時間の早い方で手じまう』(positions.MIDNIGHT) に。
#  同じ計算 (1分足ではなく15分足・手数料は時間帯の倍率) で 勢いの反転あり +0.058R (作る +0.039 / 確かめ +0.079 / 2022- +0.134) →
#  0時の手じまい +0.085R (+0.069 / +0.104 / +0.152)、手数料2倍でも -0.014 → +0.014。両方を合わせると +0.055R で良くならない
EXIT_MOMENTUM = {}


def momentum_exit(d: pd.DataFrame, now: pd.Timestamp, price: float, dry: bool) -> list:
    from . import positions
    c = d.Close
    m = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    hs = int(np.sign((m - m.ewm(span=9).mean()).iat[-1]))
    ps, keep, out = positions.load(), [], []
    uc = positions._user_closed()
    for p in ps:
        need = EXIT_MOMENTUM.get(p.get("key"))
        risk = p.get("risk0") or p.get("risk") or 0
        if need is None or not risk or hs != -p["side"] or p["side"] * (p.get("best", p["entry"]) - p["entry"]) < need * risk:
            keep.append(p); continue
        s, e = p["side"], p["entry"]
        pips = s * (price - e) * 100
        if not p.get("silent") and p["id"] not in uc:
            from .fmt import org_label
            out.append(((org_label(p.get("key")) or "").replace("】", " の合図】", 1) + f"✅ 勢いが逆へ → 利確 USD/JPY ({'買い' if s == 1 else '売り'} {e:.2f})",
                        f"**今の値段 {price:.2f} で決済を**（{pips:+.0f}pips、最も伸びた所 {p['best']:.2f}）\n"
                        f"1R 以上伸びた後に、15分足の MACD ヒストグラムが逆向きになった (勢いが{'下' if s == 1 else '上'}へ変わった)\n"
                        "組織C (MACD) の取引はここで降りるのが23年で良い (持ち続ける +0.078R → 降りる +0.089R・勝ち 17% → 27%)", 5763719))
        if not dry:
            positions._record(p, price, "勢いの反転で利確", int(now.timestamp()))
    if not dry and len(keep) != len(ps):
        positions.save(keep)
    return out


def _trial(name: str, default):
    """採用を利用者に聞いている案の切り替え (config/notify.json)。入れるまでは何も変えない (2026-12-24)"""
    try:
        return json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "notify.json"))).get(name, default)
    except Exception:
        return default


def _entry(key: str, o: dict, d: pd.DataFrame, now: pd.Timestamp, price: float, active: bool, dry: bool, silent: bool = False,
           sig=None, reason: str | None = None) -> list:
    """入る合図 (最後に確定した15分足)。組織ごとに同じ手順・同じ関門。sig を渡すと流れ×タイミング以外の作戦 (MACD の組織C)"""
    from . import flowtiming as ft, fmt, positions, scan, signal_audit
    f = ft.flow_state(d, o["big"], o["mid"])
    flow_key = sig is None
    if sig is None:
        sig = ft.trendline_signal(d, big=o["big"], mid=o["mid"])
    s = int(sig[-1])
    print(f"({o['name']} 流れ×タイミング) {ft.words(f)} / 合図 {s}")
    if not s or not active or key not in scan.notify_keys():
        return []
    a = float(d.atr.iat[-1]); c = float(d.Close.iat[-1])
    a = max(a, MIN_ATR.get(key, 0.0))      # 静かな時の狭すぎる損切りを防ぐ (2026-12-08。下の MIN_ATR の検証)
    stop = c - s * 1.0 * a
    # 足の確定から ATR の半分以上動いた後 (2026-12-02 利用者の方針: 検証で不利とわかっている時だけ止める。チャンスは決まりで捨てない)
    #  23年 (1分足・確定の3分後の値段で入り、損切りは確定値 - 1ATR のまま): 有利な向きに動いた後 作る +0.05R / 確かめ +0.21R → 送る (根拠が弱いと書く)
    #  不利な向きに動いた後 作る +0.28R / 確かめ -0.29R (期間で逆・確かめの期間はマイナス) → 見送りのまま
    moved = s * (price - c) / a
    late_note = None
    if moved > 0.5:
        late_note = (f"⚡ 合図の足の確定 ({c:.3f}) から有利な向きに {moved:.1f}ATR 動いた後の通知。23年ではこの形も平均プラス "
                     f"(作る +0.05R / 確かめ +0.21R) だが、ふだんより根拠は弱い。損切りは確定値が基準なので幅が広い")
    elif moved < -0.5 and not flow_key:     # MACD (組織C) は動いた後の成績を確かめていないので止めない (検証で不利とわかった時だけ止める)
        late_note = (f"⚡ 合図の足の確定 ({c:.3f}) から逆向きに {-moved:.1f}ATR 動いた後の通知。損切りは確定値が基準なので幅が狭い")
    elif moved < -0.5:
        if not dry:
            scan.log_signal(now.floor("min"), key, {"side": s, "entry": price, "stop": stop, "target": None}, 0, "見送り(動いた後)", sent=False, conditions="遅れ")
        return []
    # 同じ向きをすでに見張り中でも送る (2026-12-03 検証: 持っている間に出た合図は 23年 組織A 580回 +0.138R (作る +0.137 / 確かめ +0.140)、
    # 組織B 667回 +0.149R (+0.141 / +0.158)。止めると2回目・3回目の押し目を逃していた)。同じ15分の枠ですでに送った合図は送らない
    # 2026-12-04 利用者の指示『既にシステムからの通知で買いに入っているのに、再びチャンス通知を送られても困る』:
    # どの組織の合図でも、同じ向きの取引を見張り中 (通知したもの・あなたの取引) なら新しいチャンス通知は送らない。
    # 23年では持っている間の合図も平均 +0.14R なので、紙の上では記録を続ける (silent で見張り、成績を確かめる)。流れ買い (TF・長期) は数えない
    uc = positions._user_closed()
    held = [p for p in positions.load() if p["side"] == s and not p.get("silent") and p.get("key") != "TF" and p["id"] not in uc]
    if held:
        print(f"({o['name']}) 同じ向きを見張り中 ({', '.join(p['key'] for p in held)}) → 通知せず記録だけ")
        if not dry:
            scan.log_signal(now.floor("min"), key, {"side": s, "entry": price, "stop": stop, "target": None}, 0, "記録のみ(保有中)", sent=False, conditions="保有中")
            if not ((pd.Timestamp.now(tz="UTC") - now) > pd.Timedelta(minutes=15)):
                positions.add(s, price, stop, price + s * 50.0, key, int(now.timestamp()), atr=a, silent=True)
        return []
    if key in _trial("records_only", []):          # 案1: 通知せず、紙の上の記録だけ続ける組織 (今は空 = 何も変えない)
        print(f"({o['name']}) 記録だけの組織 → 通知しない")
        if not dry:
            scan.log_signal(now.floor("min"), key, {"side": s, "entry": price, "stop": stop, "target": None}, 0, "記録のみ(紙の上)", sent=False, conditions="紙の上")
            if not ((pd.Timestamp.now(tz="UTC") - now) > pd.Timedelta(minutes=15)):
                positions.add(s, price, stop, price + s * 50.0, key, int(now.timestamp()), atr=a, silent=True)
        return []
    holding = 0
    try:
        import os as _os
        sg = pd.read_csv(_os.path.join(_os.path.dirname(__file__), "..", "journal", "signals.csv"), dtype=str).tail(50)
        slot = now.floor("15min")
        if ((sg.key == key) & (sg.sent == "True") & (pd.to_datetime(sg.time_utc, utc=True).dt.floor("15min") == slot)).any():
            return []
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("live_tl:same_slot", _qe)
    blk, notes = signal_audit.gate(s, key=key, entry=price, stop=stop, price=c, fresh=not dry)
    cb, ct = signal_audit.cost_gate(price, stop)
    if blk or cb:
        print(f"({o['name']}) 止めた:", notes if blk else ct)
        if not dry:
            scan.log_signal(now.floor("min"), key, {"side": s, "entry": price, "stop": stop, "target": None}, 0, "見送り(関門)", sent=False, conditions="関門")
            if blk:
                signal_audit.stopped_notice(notes)
        return []
    from .org import infodesk
    reasons = [f"流れ: {ft.words(f)}", reason or "押し目 (戻り) のトレンド転換ラインを15分足で抜けた", infodesk.fundamentals_note(s, "TL" if flow_key else key)]
    if not flow_key:
        reasons.append("組織A (流れ×タイミング) より1回の期待値は低い (23年 +0.12〜0.13R)。トレンドが弱い時の始まりを取る作戦" if key == "D1"
                       else "組織A (流れ×タイミング) より1回の期待値は低い (23年 +0.07〜0.08R)。回数を増やすための作戦")
    try:   # 相場の状態とその状態での23年の成績 (2026-12-10 次の段階3。止めない・判断の材料)
        from . import regime as _rg
        _n = _rg.signal_note(key, d)
        if _n:
            reasons.append(_n)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("live_tl:regime", _qe)
    try:   # ローソク足の反転の形を、環境の裏付けとして書く (2026-12-03 利用者の方針。止めない)
        from . import candles
        reasons.append(candles.pullback_note(d, s))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("live_tl:candles", _qe)
    cautions = [f"15分以内に入るのが基本 (遅れるほど成績は下がるが、{c + s * 0.5 * a:.3f} より先まで動いていても23年では平均プラス)", ct] + notes
    lim = LIMIT_ORDER.get(key)
    if lim and not late_note:   # 15分以内に入れない時の指値 (2026-12-08 組織の問題②。23年・作る/確かめるの両方でプラス)
        lp = c - s * lim[0] * a
        cautions = [f"⏰ 遅れる時は指値 {lp:.3f} (有効{lim[1]}時間)・損切り {lp - (price - stop):.3f} ({lim[2]})"] + cautions
    if _trial("limit_first", False) and not late_note:      # 案2: 追いかけず、合図の値段に指値を置く (今は False = 何も変えない)
        cautions = [f"📌 成行で追わず 指値 {price:.3f}・15分で取り消し (23年 約定87%)"] + cautions
    if late_note:
        cautions = [late_note] + cautions
    if holding:
        cautions = [f"同じ向きの合図をすでに {holding}つ見張り中 (これは{holding + 1}つ目)。23年では持っている間の合図も平均 +0.14R。合わせた損失の大きさに注意"] + cautions
    if s == 1:   # 介入警戒 (2026-12-02): 過去のけん制の時期も買いの合図は平均 +0.12R (ふだん +0.13R) → 止めずに注意を書く
        try:
            from . import specialists as _sp
            from .org import analysts as _an
            _iv = _an.intervention_now(_sp.headlines(query="為替介入 OR 財務官 OR 財務相", hours=48) + _sp.headlines(hours=24))
            if _iv["stage"] >= 3:
                cautions = [f"🇯🇵 介入警戒中 (段階{_iv['stage']}): 実弾介入では数十pips 一気に下がり、損切りが滑ることがある。損切り注文は必ず入れる"] + cautions
        except Exception as _e:
            print("介入警戒の確認のエラー:", _e)
    state = ("good" if ft.good_state(d, sig)[-1] else "other") if flow_key else None      # ボリンジャー・移動平均線で見た状態 → 信頼度 (K009)
    title, body = fmt.signal(s, price, stop, None, 0, reasons, cautions, f"{(now + pd.Timedelta(hours=9)):%m/%d %H:%M} から15分以内", None,
                             key=key, state=state)
    if late_note:
        title = "⚡ 動いた後 " + title
    try:   # 送る前の検討 (2026-12-04 利用者の指示): プレモーテムと、1回の損の推奨 (上限は config/risk.json)。向きは変えない
        from .org import council
        cl = council.run(key, s, price, stop, reasons, now=now, dry=dry)
        from . import sizing
        lines_ = cl["lines"] + [sizing.marker(price, stop, key, cl.get("pct"), council.cap_for(key))]   # 通貨数 (送る直前に計算。2026-12-04 利用者の指示)
        body += "\n━━━━━━━━━━\n" + "\n".join(lines_)
    except Exception as e:
        print("(合図の検討) エラー:", e)
    if not dry:
        import re as _re   # 記録の勝率は通知の題と同じ値に (2026-12-07 点検 NG: 記録は決め打ちの28、通知は23年の勝率18%で食い違っていた)
        _w = _re.search(r"勝率 (\d+)%", title)
        scan.log_signal(now.floor("min"), key, {"side": s, "entry": price, "stop": stop, "target": None}, int(_w.group(1)) if _w else 28, "買い" if s == 1 else "売り",
                        sent=True, conditions=f"{'流れ×タイミング' if flow_key else 'もみ合い放れ' if key == 'D1' else 'MACD'} ({o['name']})")
        positions.add(s, price, stop, price + s * 50.0, key, int(now.timestamp()), atr=a, silent=silent)
        try:   # 2つの組織の競争: 通知した時の相場の環境 (環境別の成績・得意分野の認定に使う)
            from .org import rivalry
            if flow_key:
                rivalry.record_env(key, pd.Timestamp(int(now.timestamp()), unit="s", tz="UTC"), d, state)
        except Exception as e:
            print("競争の記録のエラー:", e)
    return [(title, body, 5763719 if key == "TL" else 3447003)]


def flow_brief() -> tuple[str, int] | None:
    """朝の報告・相場の状況の通知用: 『3日 上・半日 下 → 待つ』と、そろった向き (1/-1/0)"""
    from . import explore as ex, flowtiming as ft
    raw = _bars15()
    if raw is None or len(raw) < 2500:
        return None
    d = ex.bars(tf=None, src=raw.copy()); d = d[d.atr > 0]
    f = ft.flow_state(d)
    w = lambda x: "上" if x == 1 else "下"
    look = {1: "押し目の買いを探す", -1: "戻りの売りを探す", 0: "流れがそろわず、待つ"}[f["aligned"]]
    return f"3日 {w(f['big'])}・半日 {w(f['mid'])} → {look}", f["aligned"]
