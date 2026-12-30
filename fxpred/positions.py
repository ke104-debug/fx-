"""通知した売買を「保有中」として記録し、決済のタイミング (利確・損切り・期限・建値への移動) を通知する。
保有中の一覧は journal/positions.json (git で管理し、毎時の分析と5分監視の両方から使う)。
決済の通知は、活動時間にかかわらず送る (お金に直結するため)。"""
import json
import os
import time

import pandas as pd

from fxpred import jlog as _jlog   # 記録は最後に足すだけ (前の行に触らない)

PATH = os.path.join(os.path.dirname(__file__), "..", "journal", "positions.json")
CLOSED = os.path.join(os.path.dirname(__file__), "..", "journal", "closed.csv")
HOLD_H = {"H3": 14, "H4": 48, "H5": 24, "S": 72, "SF": 24, "TF": 24 * 120, "TL": 24, "TLB": 24, "MC": 24, "MC4": 24, "D1": 24, "OP": 4, "GT": 125 / 60, "GTB": 115 / 60, "U": 168}   # 2026-12-04 MC・MC4・D1 も24時間 (それまで既定の48時間になっていた)   # U = 利用者が自分で登録した取引 (7日)
# 決済・ポジション管理部隊の出口の決め方 (reports/exits.md, 23年): 急変の反動 (S) と東京レンジ抜け (H3) は
# 利確を置かずに伸ばす方が作る期間・確かめる期間とも良かった → 1R 進んだら損切りを「最高値から 2ATR」に引き上げ続け、期限は3倍
TRAIL = {"S": dict(after_r=1.0, atr=2.0, hold_x=3), "H3": dict(after_r=1.0, atr=2.0, hold_x=3), "U": dict(after_r=1.0, atr=2.0, hold_x=1),
         "TL": dict(after_r=2.0, atr=4.0, hold_x=1), "TLB": dict(after_r=2.0, atr=4.0, hold_x=1),
         "MC": dict(after_r=2.0, atr=4.0, hold_x=1), "MC4": dict(after_r=2.0, atr=4.0, hold_x=1), "D1": dict(after_r=2.0, atr=4.0, hold_x=1),
         "OP": dict(after_r=2.0, atr=4.0, hold_x=1)}   # 2026-12-03 建値 1R → 2R (23年 +0.148R → +0.184R、作る +0.153・確かめ +0.218、最大下落 -126R → -65R)   # 2026-12-03 2ATR → 4ATR (23年 +0.113R → +0.148R、作る・確かめるとも良い)   # TL: 1R で建値・2ATR (15分足) で追いかけ・24時間 (検証どおり)


UREG = os.path.join(os.path.dirname(__file__), "..", "journal", "positions_log.csv")   # 全部の取引の登録・決済 (行を足すだけ)
RESTORED: list[str] = []      # 見張りの一覧から消えていて、load() が戻した取引 (5分監視がすぐ知らせる)


def _u_register(event: str, p: dict):
    """取引の登録・決済を、行を足すだけの記録 (journal/positions_log.csv) にも残す (2026-12-01: 利用者の取引だけでなく全部の取引)。
    2026-12-01 M023: 『自分の取引を登録』で positions.json に足した取引が、4分後に5分監視が保存した古い positions.json で上書きされ、
    見張りから消えていた (保存がぶつかった時に監視側を優先する決まりのため)。行を足すだけの CSV は両方の行が残る (union merge)"""
    import csv
    new = not os.path.exists(UREG)
    os.makedirs(os.path.dirname(UREG), exist_ok=True)
    with open(UREG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "id", "event", "data"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M", time.gmtime()), p["id"], event, json.dumps(p, ensure_ascii=False)])


def load() -> list[dict]:
    ps = json.load(open(PATH)) if os.path.exists(PATH) else []
    # 利用者が登録した取引で、見張りの一覧から消えてしまったものを戻す (決済・期限で閉じたものは戻さない)
    try:
        if os.path.exists(UREG):
            import csv
            rows = list(csv.DictReader(open(UREG)))
            closed_ids = {r["id"] for r in rows if r["event"] == "close"}
            if os.path.exists(CLOSED):
                closed_ids |= {ln.split(",", 1)[0] for ln in open(CLOSED)}
            have = {p["id"] for p in ps}
            for r in rows:
                if r["event"] == "register" and r["id"] not in have and r["id"] not in closed_ids:
                    d = json.loads(r["data"])
                    if d.get("expire", 0) > time.time():
                        ps.append(d); have.add(r["id"])
                        # 登録から15分以内 = 5分監視が新しい登録を初めて拾っただけ (同時の保存で一覧が上書きされても、次の回に必ずここで入る)。
                        # 警報はそれより古い取引が消えていた時だけ (2026-12-01 20:26 の警報は、20:19 の登録を初めて拾った時の誤報だった)
                        fresh = time.time() - float(d.get("opened", 0)) < 15 * 60
                        if d.get("key") == "U" and r["id"] not in RESTORED and not fresh:
                            RESTORED.append(r["id"])
                        elif fresh:
                            print(f"新しく登録された取引を見張りに入れた: {r['id']}")
                        else:
                            print(f"見張りの一覧から消えていた取引を戻した: {r['id']}")
            ps = [p for p in ps if p["id"] not in closed_ids]
    except Exception as e:
        print("利用者の取引の記録を読めない:", e)
    return ps


def save(ps: list[dict]):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    json.dump(ps, open(PATH, "w"), ensure_ascii=False, indent=1)


def conflict(side: int) -> str | None:
    """保有中との関係: 同じ向きを保有中なら "same"、逆向きを保有中なら "opposite" """
    ps = load()
    if any(p["side"] == side for p in ps):
        return "same"
    if any(p["side"] == -side for p in ps):
        return "opposite"
    return None


def weekend_note(now_epoch: int) -> tuple[str, str, int] | None:
    """市場が閉まる8時間前 (ふだんは金曜の23時・日本時間) から、保有中があれば、またぐ前の確認を送る。
    2026-12-29: 12/25 夕方と 1/1 朝の休場は曜日で見ていなかったので送られなかった"""
    from datetime import datetime, timedelta, timezone
    from . import market
    nc = market.next_close(datetime.fromtimestamp(now_epoch, timezone.utc))
    if nc is None:
        return None
    hol = market.holiday(nc[0])
    jst = lambda x: x + timedelta(hours=9)
    reopen = jst(nc[1]) + timedelta(hours=2 if nc[1].weekday() == 6 else 0)       # 日曜 20時 (UTC) は夏冬のずれを含めて広めなので、2時間後と書く
    # 2026-12-04 利用者の指摘『週末前の確認が少しおかしい』: あなたが決済済みの取引・通知していない紙の上の見張り (silent) まで『保有中』に並べ、
    # 利確を置かない取引に仮の値 (入値+50円) を『利確』と書いていた → あなたが持っているはずの取引だけ、作戦の名前と今の損切りで書く
    uc = _user_closed()
    ps = [p for p in load() if not p.get("silent") and p["id"] not in uc]
    if not ps:
        return ("📅 休場のお知らせ USD/JPY", f"{hol}の休場 (日本時間 {jst(nc[0]):%m/%d %H}時ごろ〜{reopen:%m/%d %H}時ごろ) の間は、値段が動かず合図も出ません。\n"
                "システムの合図で保有中の取引はありません。証券会社の年末年始の取引時間は、別に確かめてください", 9807270) if hol else None
    from .fmt import org_label
    lines = []
    for p in ps:
        tp = "利確は置かない (追いかけ)" if p.get("mode") == "trail" or p.get("key") == "TF" else f"利確 {p['target']:.2f}"
        who = "あなたの登録した取引" if p.get("key") == "U" else (org_label(p.get("key")) or p.get("key"))
        lines.append(f"・{who} {'買い' if p['side'] == 1 else '売り'} {p['entry']:.2f}（今の損切り {p['stop']:.2f} / {tp}）")
    long_ = any(p.get("key") == "TF" for p in ps)
    span = f"{hol}の休場 (日本時間 {jst(nc[0]):%m/%d %H}時ごろ〜{reopen:%m/%d %H}時ごろ)" if hol else "週末"
    return ("📅 休場前の確認 USD/JPY" if hol else "📅 週末前の確認 USD/JPY",
            (f"⚠️ **{span}の間は値段が動かず、損切りも働きません**\n" if hol else "")
            + "システムの合図で持っているはずの取引:\n" + "\n".join(lines) + "\n━━━━━━━━━━\n週明けは窓を開けて、損切りより不利な価格で決済されることがあります。\n"
            + ("流れ買い (TF) は数か月持つ作戦で、23年の検証も週末をまたいだ成績です。持ち続けるなら損切り注文は必ず入れておく。\n" if long_ else "")
            + "短い取引は、週末をまたがずに決済するか、損切りの位置を見直すことをおすすめします。\n"
            "もう決済した取引があれば教えてください (以後の通知を『記録用』にします)", 16776960)


# 日本時間0時に手じまう作戦 (2026-12-06 週末の研究所 ta_exit): 組織C (MC) は 0時ちょうどか24時間の早い方で手じまうと、
# 23年 +0.059 → +0.085R (作る +0.039 → +0.069 / 確かめ +0.082 → +0.104 / 2022- +0.125 → +0.152)・手数料2倍でも上・23年中15年で良い。
# 組織A (TL) は作る期間で少し悪くなる (+0.148 → +0.145) ので入れない (2026-12-06 再確認: 2時・4時も作る期間で下がり、年ごとは12〜14/23年)
# 組織E (OP) は日本時間1時 (2026-12-06): 23年 +0.147 → +0.160R (作る +0.122 → +0.132 / 確かめ +0.177 → +0.193)。1本遅れ・手数料2倍・両方でも
# 作る・確かめるとも上 (手数料2倍+1本遅れ -0.013 → +0.007)・23年中15〜17年で良い
MIDNIGHT = {"MC": 0, "OP": 1}      # 作戦 → 手じまう時刻 (日本時間の時)


def _next_midnight_jst(t_epoch: int, hour: int = 0) -> int:
    """t_epoch の後で最初に来る日本時間 hour 時ちょうど"""
    import pandas as pd
    j = pd.Timestamp(t_epoch, unit="s", tz="UTC").tz_convert("Asia/Tokyo")
    nxt = j.normalize() + pd.Timedelta(hours=hour)
    if nxt <= j:
        nxt += pd.Timedelta(days=1)
    return int(nxt.timestamp())


def make(side: int, entry: float, stop: float, target: float, key: str, t_epoch: int, atr: float | None = None, silent: bool = False, extra: dict | None = None) -> dict:
    """見張りに入れる取引の形 (期限・追いかけ方・手じまいの時刻)。見張りと、送らなかった合図の採点 (periodic) で同じものを使う"""
    tr = TRAIL.get(key) if atr else None
    p = ({"id": f"{key}-{t_epoch}", "side": side, "entry": round(entry, 3), "stop": round(stop, 3), "target": round(target, 3),
               "key": key, "opened": t_epoch, "expire": t_epoch + HOLD_H.get(key, 48) * 3600 * (tr["hold_x"] if tr else 1),
               "half_sent": False, "risk0": round(abs(entry - stop), 4), **({"mode": "trail", "atr": round(atr, 4), "best": round(entry, 3), "risk": abs(entry - stop)} if tr else {}),
               **({"silent": True} if silent else {}), **(extra or {})})   # silent: 別の組織と同じ合図をまとめて通知した時の片方 (記録だけ)
    if key in MIDNIGHT:
        p["expire"] = min(p["expire"], _next_midnight_jst(t_epoch, MIDNIGHT[key]))
        p["midnight"] = True
        p["midnight_h"] = MIDNIGHT[key]
    return p


def add(side: int, entry: float, stop: float, target: float, key: str, t_epoch: int, atr: float | None = None, silent: bool = False, extra: dict | None = None):
    ps = load()
    ps.append(make(side, entry, stop, target, key, t_epoch, atr=atr, silent=silent, extra=extra))
    save(ps)
    _u_register("register", ps[-1])     # 全部の取引 (2026-12-01: 11:30 の流れ×タイミングの買いも上書きで消えていた)


def _record(p, px, why, t):
    """決済の記録。risk_pips (最初の損切り幅) を残し、統括AIが R で作戦の暴走を見張れるようにする"""
    import pandas as _pd
    row = {"id": p["id"], "side": p["side"], "entry": p["entry"], "exit": round(px, 3), "pips": round(p["side"] * (px - p["entry"]) * 100, 1),
           "result": why, "opened": time.strftime("%Y-%m-%d %H:%M", time.gmtime(p["opened"])), "closed": time.strftime("%Y-%m-%d %H:%M", time.gmtime(t)),
           "risk_pips": round((p.get("risk0") or p.get("risk") or abs(p["entry"] - p["stop"])) * 100, 1)}
    old = _pd.read_csv(CLOSED) if os.path.exists(CLOSED) else _pd.DataFrame()
    _jlog.append(CLOSED, _pd.DataFrame([row]))
    try:
        _u_register("close", {**p, "closed_utc": row["closed"], "result": row["result"]})   # 書いた時刻と別に、実際の決済の時刻を残す
    except Exception as e:
        print("取引の決済の記録に失敗:", e)


SKIPPED = os.path.join(os.path.dirname(__file__), "..", "journal", "user_skipped.json")


def _user_skipped() -> set:
    """利用者が入らなかった (見送った) システムの合図の取引 (journal/user_skipped.json)。2026-12-10 利用者『仮定の時は保有中(仮)にするか、保有にしないで』:
    見張り・記録・採点は続けるが、保有中には入れず『仮 (入っていない)』として扱う"""
    try:
        import json as _j
        return set(_j.load(open(SKIPPED)).get("ids", []))
    except Exception:
        return set()


def _user_closed() -> set:
    """利用者が自分ではもう決済した、システムの合図の取引 (config/user_closed.json)。見張り・記録は続け、通知に『決済済み・記録用』と書く"""
    try:
        import json as _j
        ids = set(_j.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "user_closed.json"))).get("ids", []))
    except Exception:
        ids = set()
    try:     # 自分の取引の決済で自動で加わる分 (journal は Actions がコミットする。2026-12-14)
        ids |= set(_j.load(open(os.path.join(os.path.dirname(__file__), "..", "journal", "user_closed.json"))).get("ids", []))
    except Exception:
        pass
    return ids | _user_skipped()     # 見送った取引も、利用者は持っていない (保有中・同じ向きの判定・損の枠に入れない)


# 利用者の取引 (U) の通知に、やることの『手順』を付ける (2026-12-14 利用者『やる事は書いてあったけど手順が書いてなくて
# リソース食った』: 利確の目安の通知を見て、決済の登録のしかたを Claude に聞く必要があった)
U_CLOSE = ("\n━━━━━━━━━━\n📝 **決済したときの手順** (Claude に頼まなくてできます)\n"
           "① GitHub アプリ → リポジトリ fx- → Actions\n② 『自分の取引を登録』→ Run workflow\n"
           "③ 操作『決済』、決済価格に約定した値 (空なら今の値) → Run\n"
           "1分ほどで成績に記録され、見張りが終わります (押さないと、この後も通知が届きます)")
U_STOP = ("\n🔧 **損切りを動かす手順**: SBI の注文照会 → 逆指値の注文を『訂正』→ 新しい損切りの値にする。"
          "システムへの登録の変更は不要です (システムは自分の損切りで見張り続けます)")
U_AUTO = "\n📝 記録はシステムが自動で済ませました。決済の登録は不要です (注文の逆指値が無ければ SBI で決済してください)"


def _u_steps(title: str) -> str:
    if title.removeprefix("【あなたの取引】").startswith(("✅", "🛑", "⏱")):
        return U_AUTO
    if "📝 登録" in title:
        return ""
    return (U_STOP if title.removeprefix("【あなたの取引】").startswith(("🔼", "🎯", "⚠️")) else "") + U_CLOSE


def _emit(p, out, msg):
    if p.get("silent"):
        return
    t, b, c = msg      # どの取引の知らせかを題で見分ける (12/01 22:04 に同じ題の『損切りの引き上げ』が2通届いた)
    if p.get("key") == "U":
        t = "【あなたの取引】" + t
        b = b + _u_steps(t)
    else:
        try:
            from .fmt import org_label
            t = (org_label(p.get("key")) or f"【{p.get('key')}】").replace("】", " の合図】", 1) + t
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("positions:140", _qe)
            pass
    msg = (t, b, c)
    if p["id"] in _user_skipped():
        t, b, c = msg
        msg = (f"【仮・あなたは入っていない】{t}", "※あなたはこの合図では入っていません。下は『入っていたら』の記録です。操作は不要です。\n" + b, c)
    elif p["id"] in _user_closed():
        t, b, c = msg
        if "損切りの引き上げ" in t:     # 決済済みの合図の引き上げは通知しない (記録は続く。2026-12-14 利用者『やかましい』)
            return
        msg = (f"【記録用・あなたは決済済み】{t}", "※あなたはこの取引をすでに決済しています。下は『通知どおり持ち続けていたら』の記録です。操作は不要です。\n" + b, c)
    out.append(msg)


DECAY_H = 8     # 入って8時間たっても含み損なら『見込みが薄い』と知らせる (23年の組織A/C: 従っても成績はほぼ同じで、損を早く小さくできる)
FLOW_N = 10     # 15分足で直近10本の安値 (売りなら高値) を終値で割ったら『流れが変わった』 (reports/weekend_lab.md の決済の比較で、組織Aでは使わない場合より少し良い)


_FLOW_CACHE: dict = {}


def _flow_bars():
    """流れの判定に使う15分足 (組織Aと同じ取り方)。1回の実行で1度だけ取る"""
    if "d" not in _FLOW_CACHE:
        from . import live_tl
        _FLOW_CACHE["d"] = live_tl._bars15()
    return _FLOW_CACHE["d"]


GAIN_PIPS, FADE_FROM = 15, 10


def _gain_watch(p: dict, bars: list[tuple], out: list):
    """利用者の取引 (U) の含み益の節目 (2026-12-30 利用者『利確のタイミング遅すぎ』)。
    それまでは損切り幅 (34〜50pips) と同じだけ伸びるまで何も言わず、+14〜20pips から戻った取引が続いた。
    +15pips に初めて届いた時と、+10pips 以上の最高から半分以下に戻った時に、1回ずつ事実だけ知らせる。損切り・期限・A〜F部の決まりは変えない"""
    side, e, sent = p["side"], p["entry"], p.setdefault("flow_sent", [])
    q = [b for b in bars if b[0] >= p["opened"]]
    if not q:
        return
    word = "買い" if side == 1 else "売り"
    top = max(side * ((b[2] if side == 1 else b[3]) - e) for b in q) * 100
    now = side * (q[-1][4] - e) * 100
    if "gain" not in sent and top >= GAIN_PIPS and now > top / 2:
        sent.append("gain")
        _emit(p, out, (f"💰 含み益 +{now:.0f}pips USD/JPY ({word} {e:.3f})",
                       f"**現在 {q[-1][4]:.3f}** (一番良かった時 +{top:.0f}pips)。全部利確・半分だけ利確・損切りを建値まで動かす、のどれかを決める場面です", 5763719))
    elif "fade" not in sent and top >= FADE_FROM and now <= top / 2:
        sent.append("fade")
        _emit(p, out, (f"⚠️ 含み益が半分以下に戻りました USD/JPY ({word} {e:.3f})",
                       f"**現在 {q[-1][4]:.3f} ({now:+.1f}pips)**、一番良かった時は +{top:.0f}pips。残すか手じまうかを決めてください", 16098851))


def _flow_watch(p: dict, bars: list[tuple], out: list):
    """利用者の取引 (U) の『流れが変わった → 損切りを検討』の通知 (2026-12-07 利用者の指示)。
    確定した15分足だけで判定 (未来を見ない)。同じ理由の通知は1回だけ。損切りの位置は利用者が決めるので動かさない"""
    side, e = p["side"], p["entry"]
    word = "買い" if side == 1 else "売り"
    sent = p.setdefault("flow_sent", [])
    tp = p.get("tp1")
    if tp and "tp1" not in sent:       # 利確の目安 (近い高値/安値の手前) に届いたら1回知らせる
        hit = [b for b in bars if b[0] >= p["opened"] and ((side == 1 and b[2] >= tp) or (side == -1 and b[3] <= tp))]
        if hit:
            sent.append("tp1")
            _emit(p, out, (f"🎯 利確の目安 {tp:.3f} に届きました USD/JPY ({word} {e:.2f})",
                           f"**{tp:.3f}（{side * (tp - e) * 100:+.0f}pips）** {p.get('tp1_why', '')}\n"
                           "ここで利確する (半分だけでも) か、損切りを建値より上に上げて伸ばすかを決めてください", 5763719))
    d = pd.DataFrame(bars, columns=["t", "Open", "High", "Low", "Close"])
    d.index = pd.to_datetime(d.t, unit="s", utc=True)
    q = d.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    if len(q) and q.index[-1] + pd.Timedelta(minutes=15) > pd.Timestamp(bars[-1][0], unit="s", tz="UTC") + pd.Timedelta(minutes=1):
        q = q.iloc[:-1]                    # まだ終わっていない15分足は使わない
    q = q[q.index >= pd.Timestamp(p["opened"], unit="s", tz="UTC") - pd.Timedelta(days=4)]
    if len(q) < FLOW_N + 2:
        return
    c, last_t = float(q.Close.iat[-1]), q.index[-1]
    if last_t < pd.Timestamp(p["opened"], unit="s", tz="UTC"):
        return
    pips = side * (c - e) * 100
    why = []
    lo, hi = q.Low.iloc[-FLOW_N - 1:-1].min(), q.High.iloc[-FLOW_N - 1:-1].max()
    if "break" not in sent and ((side == 1 and c < lo) or (side == -1 and c > hi)):
        why.append(("break", f"15分足の終値 {c:.3f} が直近{FLOW_N}本 (2時間半) の{'安値' if side == 1 else '高値'} {lo if side == 1 else hi:.3f} を{'割りました' if side == 1 else '超えました'}"))
    try:
        from . import flowtiming as ft
        tr = 0
        if "trend" not in sent:      # 2026-12-30: 1分足から作った数日分の15分足では3日の平均が落ち着かず、同じ時刻に組織Aは『大きな流れ 上』、ここは『下でそろう』と食い違った。
            d15 = _flow_bars()       # 組織Aと同じ60日分の足で判定する。取れない・足りない時は言わない
            tr = int(ft.trend(d15)[-1]) if d15 is not None and len(d15) >= 1500 else 0
        if "trend" not in sent and tr == -side:
            why.append(("trend", f"大きな流れ (3日) と中くらいの流れ (半日) がそろって{'下' if side == 1 else '上'}向きに変わりました"))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("positions.flow", _qe)
    hrs = (bars[-1][0] - p["opened"]) / 3600
    if "decay" not in sent and hrs >= DECAY_H and pips < 0:
        why.append(("decay", f"入ってから{hrs:.0f}時間たっても含み損のまま (伸びる見込みが薄れています)"))
    try:   # 毎時の方向の会議 (journal/org.csv) が3時間以内にはっきり逆向きになった
        import os as _os
        og = _os.path.join(_os.path.dirname(__file__), "..", "journal", "org.csv")
        if "meeting" not in sent and _os.path.exists(og):
            m = pd.read_csv(og, usecols=[0, 2, 3]).iloc[-1]
            if (pd.Timestamp.now(tz="UTC") - pd.Timestamp(m.iloc[0], tz="UTC")).total_seconds() < 3 * 3600 and side * float(m.overall) <= -0.25:
                why.append(("meeting", f"方向の会議が逆向きになりました ({m.verdict} {float(m.overall):+.2f})"))
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("positions.flow_meeting", _qe)
    if not why:
        return
    for k, _ in why:
        sent.append(k)
    _emit(p, out, (f"⚠️ 利益の見込みが薄れました → 損切りを検討 USD/JPY ({word} {e:.2f})",
                   f"**現在 {c:.3f}（{pips:+.0f}pips）** 損切り {p['stop']:.3f}\n" + "\n".join("・" + w for _, w in why)
                   + "\n入った時の前提が崩れています。損切りを待たずに決済するか、損切りを近づけるのを検討してください。"
                   + "\n※根拠: 直近の安値/高値割れでの手じまいは、23年の検証で組織Aの成績を少し上げた (+0.144→+0.147R、2022年以降 +0.194→+0.228R)。"
                   "流れの逆転・8時間たっても含み損での手じまいは23年で良くも悪くもない (損を早めに小さくできる)。会議の逆向きは参考 (未検証)。決めるのはあなたです",
                   15105570))


# 見送った合図の『入り直しの合図』(2026-12-16 利用者『システムに今入ってないから、仮保有でよろしく。今入るべきなら、もう一度通じて』)。
# 利用者が見送った (user_skipped.json) 合図だけが対象。1つの合図に1回だけ。次の3つがそろった時に送る (どれも元の合図より不利にならない側):
#   1. 今の値段から、システムが見張っている損切りまでの幅が、元の合図の損切り幅の1.2倍以内 (損の大きさがほぼ同じ)
#   2. 元の合図の値より、元の損切り幅の半分以上は先に進んでいない (追いかけて高い所で買わない)
#   3. 合図の期限まで1時間以上ある。1日の損失の上限 (day_stop) で新しい通知が止まっている時は送らない
# 売買の決まり・ほかの作戦の合図・重みは変えない。送ったものは journal/reentry.csv に残す (後で『入り直していたら』を答え合わせする)
REENTRY = dict(stop_x=1.2, chase_x=0.5, min_left_h=1.0)
REENTRY_LOG = os.path.join(os.path.dirname(__file__), "..", "journal", "reentry.csv")


def _reentry(p: dict, c: float, now: int, out: list, skipped: set) -> None:
    if p["id"] not in skipped or p.get("silent") or p.get("reentry_sent") or p.get("key") in ("U", "TF"):
        return
    side, e, st = p["side"], p["entry"], p["stop"]
    r0 = p.get("risk0") or p.get("risk")
    if not r0 or r0 <= 0:
        return
    dist = side * (c - st)
    if not (0 < dist <= REENTRY["stop_x"] * r0):
        return
    if side * (c - e) > REENTRY["chase_x"] * r0:
        return
    left_h = (p["expire"] - now) / 3600
    if left_h < REENTRY["min_left_h"]:
        return
    try:
        from .org import money as _mo
        if _mo.day_stop():
            return
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("positions.reentry_daystop", _qe)
    p["reentry_sent"] = now
    word = "買い" if side == 1 else "売り"
    try:
        from .fmt import org_label
        lab = (org_label(p.get("key")) or f"【{p.get('key')}】").replace("】", " の合図】", 1)
    except Exception:
        lab = f"【{p.get('key')} の合図】"
    exp_jst = time.strftime("%m/%d %H:%M", time.gmtime(p["expire"] + 9 * 3600))
    out.append((f"{lab}↩️ 入り直しの合図 USD/JPY ({word} {e:.3f})",
                f"見送った{word} {e:.3f} に、今なら元の合図に近い条件で入れます\n"
                f"**今 {c:.3f}** / 損切り **{st:.3f}** (今から {dist * 100:.1f}pips。元の合図は {r0 * 100:.1f}pips)\n"
                f"合図の期限 {exp_jst} (日本時間) まで約{left_h:.0f}時間\n"
                "入るなら: GitHub アプリ → Actions →『自分の取引を登録』→ 操作『登録』・約定価格・損切りに上の値 → Run\n"
                "入らなければ操作は不要です (『仮』の記録は続きます)\n"
                "※入り直しの決まりは 2026-12-16 に足したもので、まだ検証していません。送った回は記録して答え合わせします", 3447003))
    try:
        _jlog.append(REENTRY_LOG, {"time_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(now)), "id": p["id"], "key": p.get("key"),
                                   "side": side, "entry": e, "price": round(c, 3), "stop": st, "risk0_pips": round(r0 * 100, 1),
                                   "dist_pips": round(dist * 100, 1), "left_h": round(left_h, 1)})
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("positions.reentry_log", _qe)


def walk(p: dict, bars: list[tuple]) -> tuple[tuple | None, float | None]:
    """足 (t, o, h, l, c) をたどって、決済 (値, 理由, 時刻) と、引き上げた損切りを返す。p の stop・best は書き換える。
    見張り (check) と、送らなかった合図の採点 (periodic.evaluate_signals) で同じものを使う (2026-12-24 見直し2)"""
    side, e, stop, tgt, now = p["side"], p["entry"], p["stop"], p["target"], bars[-1][0]
    done = None
    trail = p.get("mode") == "trail"
    moved = None
    for t, o, h, l, c in bars:
        if t < p.get("checked", p["opened"]):
            continue
        if t >= p["expire"]:          # 2026-12-05 期限の後の足では判定しない (期限の時刻の値段で手じまう)
            break
        # 損切りを引き上げた足は、引き上げる前の損切りでは決済されていないので、もう一度は判定しない
        if t > p.get("moved_t", -1) and ((side == 1 and l <= stop) or (side == -1 and h >= stop)):
            # 2026-12-24 見直し6: 足の始まりが損切りをもう越えていたら (週明けの窓・急変)、始まりの値で決済したと記録する
            # (それまでは損切りの値で記録し、飛んだ分の損が消えていた。23年の検証 explore.run は前から始値で計算している)
            px = o if o is not None and side * (o - stop) < 0 else stop
            done = (px, "損切り" if side * (stop - e) < 0 else "追いかけの決済", t); break
        if not trail and ((side == 1 and h >= tgt) or (side == -1 and l <= tgt)):
            done = (tgt, "利確", t); break
        if trail:
            p["best"] = max(p["best"], h) if side == 1 else min(p["best"], l)
            cfg = TRAIL[p["key"]]
            if side * (p["best"] - e) >= cfg["after_r"] * p["risk"]:
                ns = round(p["best"] - side * cfg["atr"] * p["atr"], 3)
                ns = max(ns, e) if side == 1 else min(ns, e)          # after_r 進んだら少なくとも建値
                if side * (ns - stop) >= 0.5 * p["atr"] or (side * (stop - e) < 0 <= side * (ns - e)):
                    stop = ns; p["stop"] = ns; moved = ns; p["moved_t"] = t
    c = bars[-1][4]
    if not done and now >= p["expire"]:
        # 期限の時刻に始まる1分足の始値で手じまう (2026-12-05: それまでは監視が動いた時の値段で、検証より数分遅れていた)
        at = [b_ for b_ in bars if b_[0] >= p["expire"] and b_[1] is not None]
        done = (at[0][1], "期限で決済", at[0][0]) if at and at[0][0] - p["expire"] <= 600 else (c, "期限で決済", now)
    return done, moved


def check(bars: list[tuple], save_state: bool = True) -> list[tuple[str, str, int]]:
    """1分足 (t, o, h, l, c) で保有中を確認し、決済などの通知 (タイトル, 本文, 色) を返す"""
    ps, keep, out = load(), [], []
    now = bars[-1][0]
    skipped = _user_skipped()
    def _one(p):
        side, e, stop, tgt = p["side"], p["entry"], p["stop"], p["target"]
        word = "買い" if side == 1 else "売り"
        trail = p.get("mode") == "trail"
        done, moved = walk(p, bars)
        stop, c = p["stop"], bars[-1][4]
        if done:
            px, why, t = done
            pips = side * (px - e) * 100
            mark = {"利確": "✅", "損切り": "🛑", "期限で決済": "⏱", "追いかけの決済": "✅"}[why]
            title = f"{mark} {why} USD/JPY ({word} {e:.2f})"
            body = (f"**{why}: {px:.2f}**（{pips:+.0f} pips）\n"
                    f"エントリー {e:.2f} → 決済 {px:.2f}\n"
                    + (f"⚠️ 値段が飛び、損切り {stop:.2f} より {abs(px - stop) * 100:.0f}pips 不利な値で記録しました\n" if why in ("損切り", "追いかけの決済") and abs(px - stop) >= 0.01 else "")
                    + ("損切りラインに到達しました。ルールどおり決済してください。" if why == "損切り" else
                       "引き上げた損切り (利益を守るライン) に到達しました。利益を確定してください。" if why == "追いかけの決済" else
                       "利確ラインに到達しました。" if why == "利確" else
                       (f"日本時間{p.get('midnight_h', 0)}時の手じまいです (この作戦は夜中の薄い時間まで持たない方が23年で良い)。損益にかかわらず決済を推奨します。"
                        if p.get("midnight") and abs(p["expire"] - _next_midnight_jst(int(p["opened"]), p.get("midnight_h", 0))) < 60 else
                        "保有期限です。損益にかかわらず決済を推奨します。"))
                    + "\n※注文で損切り・利確を入れていれば自動で決済済みです")
            _emit(p, out, (title, body, 5763719 if why in ("利確", "追いかけの決済") else 15548997 if why == "損切り" else 9807270))
            if save_state:
                _record(p, px, why, t)
            return False
        if moved is not None:
            _emit(p, out, (f"🔼 損切りの引き上げ USD/JPY ({word} {e:.2f})",
                        f"**損切りを {moved:.2f} へ**（現在 {c:.2f}、{side * (c - e) * 100:+.0f}pips）\n"
                        f"ここで決済されても {side * (moved - e) * 100:+.0f}pips。利確は置かずに伸ばします", 3447003))
        # 利確までの半分まで進んだら、損切りを建値に動かす提案 (1回だけ。伸ばす取引では出さない)
        prog = side * (c - e) / max(abs(tgt - e), 1e-9)
        if not trail and prog >= 0.5 and not p.get("half_sent"):
            # 2026-11-27: 以前は「損切りを建値に移す」と勧めていたが、急変に付いていくでは成績が下がる (+0.21R → +0.18R) ので勧めない
            _emit(p, out, (f"🔵 含み益 USD/JPY ({word} {e:.2f})",
                        f"**現在 {c:.2f}**（{side * (c - e) * 100:+.0f} pips、利確 {tgt:.2f} まで{(1 - prog) * 100:.0f}%）\n"
                        f"損切りは動かさず、利確 {tgt:.2f} か期限まで待つのが検証どおりです (途中で建値に動かすと23年の成績が下がる)。", 3447003))
            p["half_sent"] = True
        if p.get("key") == "U":
            try:
                _gain_watch(p, bars, out)
            except Exception as _qe:
                __import__("fxpred.quiet", fromlist=["note"]).note("positions.gain", _qe)
            _flow_watch(p, bars, out)
        try:
            _reentry(p, c, now, out, skipped)
        except Exception as _qe:
            __import__("fxpred.quiet", fromlist=["note"]).note("positions.reentry", _qe)
        p["checked"] = now
    for p in ps:
        # 2026-12-06 点検 (AI) の指摘: 1件の記録が壊れていると全部の見張りが止まっていた。その1件だけ飛ばして残し、ほかは続ける
        try:
            if _one(p) is not False:
                keep.append(p)
        except Exception as _qe:
            print("(見張り) 保有中の1件を確かめられず:", type(_qe).__name__, str(_qe)[:80])
            __import__("fxpred.quiet", fromlist=["note"]).note("positions.check", _qe)
            keep.append(p)
    if save_state and (ps or os.path.exists(PATH)):
        save(keep)
    return out


def summary() -> str:
    ps = load()
    gone = _user_closed()
    sk = _user_skipped()
    kari = [p for p in ps if p.get("id") in sk and not p.get("silent")]
    rec = [p for p in ps if p.get("id") in gone and p.get("id") not in sk]
    ps = [p for p in ps if p.get("id") not in gone]     # 利用者が決済済み・見送った取引は『保有中』に入れない (記録用の見張りは続く)
    tail = ("　｜　仮 (入っていない): " + " / ".join(f"{'買' if p['side'] == 1 else '売'} {p['entry']:.2f}(損切 {p['stop']:.2f})" for p in kari)) if kari else ""
    if not ps:
        return "なし" + (f" (記録用の見張り {len(rec)}件)" if rec else "") + tail
    return " / ".join(f"{'買' if p['side'] == 1 else '売'} {p['entry']:.2f}(損切 {p['stop']:.2f} "
                      + ("利確なし・伸ばす" if p.get("key") == "TF" else f"利確 {p['target']:.2f}") + ")" for p in ps) + tail
