"""利用者が自分で入った取引を登録し、損切り・利確・損切りの引き上げを5分監視で知らせる。
GitHub の「自分の取引を登録」(my-trade.yml) から呼ばれる。リポジトリは公開なので、記録に残るのは向きと価格だけ (数量・金額は扱わない)。

損切りを空欄にした時の決め方 (決済・ポジション管理部隊):
  直近12時間の安値 (売りなら高値) の少し外 (0.2ATR)。ただし 0.8〜2.5ATR の範囲に収める
利確の目安: 直近5日の一番近い高値 (売りなら安値) の手前、損切り幅の0.8〜2倍 (2026-12-07 までは3倍で高すぎた)。ただし固定の利確では決済せず、1R 進んだら損切りを建値へ、その後は最も伸びた値から2ATR後ろに引き上げ続ける
  (23年の検証で、伸ばす決済が固定の利確より良かった作戦と同じ管理)。期限は7日。
python -m fxpred.mytrade register 買い 159.02 [損切り]
python -m fxpred.mytrade close [決済価格]
python -m fxpred.mytrade cancel  (約定していなかった登録を取り消す。成績に入れない)
python -m fxpred.mytrade list"""
import json
import os
import sys
import time

import pandas as pd

from . import notify, positions, regime as rg, scan


def _bars():
    return rg.prepare(scan.load_recent())


def plan(side: int, entry: float, stop: float | None, h: pd.DataFrame) -> dict:
    a = float(h.atr.iat[-1])
    if stop is None:
        sw = (h.Low.iloc[-12:].min() - 0.2 * a) if side == 1 else (h.High.iloc[-12:].max() + 0.2 * a)
        dist = min(max(abs(entry - sw), 0.8 * a), 2.5 * a)
        stop, how = entry - side * dist, "直近12時間の安値の少し外" if side == 1 else "直近12時間の高値の少し外"
    else:
        how = "入力した損切り"
    risk = abs(entry - stop)
    tp, why = _target(side, entry, risk, a, h)
    return {"stop": round(stop, 3), "target": round(tp, 3), "tp_why": why, "atr": a, "risk_pips": risk * 100, "how": how}


def _target(side: int, entry: float, risk: float, a: float, h: pd.DataFrame) -> tuple[float, str]:
    """利確の目安 (2026-12-07 利用者の指摘『利確の目安が高すぎる』: 以前は損切り幅の3倍で、届かない値だった)。
    直近5日 (1時間足120本) で入った値より上 (売りなら下) にある一番近い高値 (安値) の少し手前。ただし損切り幅の0.8〜2倍に収める。
    無ければ損切り幅の2倍。実際の手じまいは引き続き損切りの引き上げ (伸ばす管理) が基本で、目安に届いたら知らせる"""
    w = h.iloc[-120:]
    lo_r, hi_r = 0.8 * risk, 2.0 * risk
    if side == 1:
        lv = sorted(x for x in w.High.values if x - entry >= lo_r)
    else:
        lv = sorted((x for x in w.Low.values if entry - x >= lo_r), reverse=True)
    if lv and abs(lv[0] - entry) <= hi_r:
        return lv[0] - side * 0.1 * a, f"直近5日の{'高値' if side == 1 else '安値'} {lv[0]:.3f} の少し手前"
    return entry + side * 2 * risk, "損切り幅の2倍 (近くに高値/安値が無い)"


def register(side_word: str, price: str, stop: str = "") -> str:
    side = 1 if side_word.strip() in ("買い", "買", "buy", "BUY", "1") else -1
    entry = float(price)
    h = _bars()
    st = float(stop) if stop and stop.strip() else None
    if st is not None and side * (entry - st) <= 0:
        raise SystemExit("損切りが入った値段の反対側にありません (買いなら下、売りなら上)")
    p = plan(side, entry, st, h)
    now = int(time.time())
    # 2026-12-30: 利用者と Claude が同じ売りを2分違いで登録し、二重になった → 10分以内の同じ向き・同じ値段は受け付けない
    if any(q.get("key") == "U" and q["side"] == side and abs(q["entry"] - entry) < 1e-6 and now - q["opened"] < 600 for q in positions.load()):
        _out("📝 すでに登録済みです USD/JPY", f"{'買い' if side == 1 else '売り'} {entry:.3f} は10分以内に登録されています。二重には登録しません", 9807270)
        return "登録済み"
    positions.add(side, entry, p["stop"], p["target"], "U", now, atr=p["atr"], extra={"tp1": p["target"], "tp1_why": p["tp_why"]})
    word = "買い" if side == 1 else "売り"
    lines = [f"**{word} {entry:.3f}** を登録しました",
             f"損切り **{p['stop']:.3f}** ({p['risk_pips']:.0f}pips・{p['how']})",
             f"利確の目安 **{p['target']:.3f}** ({p['tp_why']}・{abs(p['target'] - entry) * 100:.0f}pips)。届いたら通知します",
             "・15分足で流れが変わったら (直近2時間半の安値割れ・3日と半日の流れがそろって逆向き) すぐ『損切りを検討』と通知します",
             "・1R (損切り幅と同じだけ) 進んだら損切りを建値へ、その後は最も伸びた値から2ATR後ろに引き上げ続けます (その都度通知)",
             "・損切り・引き上げた損切りに届いた時、7日の期限、週末前に通知します",
             "・損切りは注文 (逆指値) で入れておくのがおすすめです。引き上げの通知が来たら注文を直してください"]
    try:   # 参考: 組織の今の見立て
        from .org import meeting
        res = meeting.final(h)
        ov = res["overall"]
        rel = "同じ向き" if ov * side >= 0.25 else "逆向き" if ov * side <= -0.25 else "中立"
        lines += ["━━━━━━━━━━", f"参考: 方向の会議は{rel} ({res['verdict']} {ov:+.2f}) / リスク {res['risk']['level']}"
                  + ("".join(f"\n・{w}: {y}" for w, y in res["risk"]["items"][:3]))]
    except Exception as e:
        print("組織の見立てを付けられませんでした:", e)
    body = "\n".join(lines)
    _out(f"📝 登録: {word} USD/JPY {entry:.3f}", body, 3447003)
    return body


def cancel(*_) -> str:
    """登録の取り消し (約定していなかった・登録の間違い)。成績 (closed.csv) には入れず、見張りから外すだけ (2026-12-07 利用者『買いで入ったはずが約定していなかった』)"""
    ps = positions.load()
    mine = [p for p in ps if p.get("key") == "U"]
    if not mine:
        _out("📝 登録の取り消し", "登録中の自分の取引はありません", 9807270)
        return "なし"
    p = mine[-1]
    positions._u_register("close", {**p, "result": "取り消し (約定していなかった)", "closed_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime())})
    positions.save([q for q in ps if q["id"] != p["id"]])
    body = f"{'買い' if p['side'] == 1 else '売り'} {p['entry']:.3f} の登録を取り消しました (約定していなかった)。見張りを終え、成績には入れません"
    _out("📝 登録を取り消し USD/JPY", body, 9807270)
    return body


def close(price: str = "") -> str:
    ps = positions.load()
    mine = [p for p in ps if p.get("key") == "U"]
    if not mine:
        _out("📝 決済の登録", "登録中の自分の取引はありません", 9807270)
        return "なし"
    p = mine[-1]
    px = float(price) if price and price.strip() else float(_bars().Close.iat[-1])
    positions._record(p, px, "自分で決済", int(time.time()))
    positions.save([q for q in ps if q["id"] != p["id"]])
    _mark_signal_closed(p, ps)
    pips = p["side"] * (px - p["entry"]) * 100
    body = f"{'買い' if p['side'] == 1 else '売り'} {p['entry']:.3f} → {px:.3f} ({pips:+.0f}pips)。見張りを終えました"
    _out("📝 決済を登録 USD/JPY", body, 5763719 if pips >= 0 else 15548997)
    return body


def _mark_signal_closed(u: dict, ps: list) -> None:
    """自分の取引 (U) を決済したら、それと同じ合図 (同じ向き・入った値が5pips以内・U より前の24時間以内) を『あなたは決済済み』にする。
    2026-12-14 利用者『利確した取引の損切り引上げ通知やかましい』: U を閉じても元の合図 (例 TL) の引き上げ通知が続いていた"""
    hit = [q["id"] for q in ps if q.get("key") not in ("U", "TF") and q.get("side") == u["side"]
           and abs(q.get("entry", 0) - u["entry"]) <= 0.05 and 0 <= u.get("opened", 0) - q.get("opened", 0) <= 86400]
    if not hit:
        return
    path = os.path.join(os.path.dirname(__file__), "..", "journal", "user_closed.json")
    try:
        d = json.load(open(path))
    except Exception:
        d = {"note": "自分の取引 (U) を決済した時に自動で加える、同じ合図の id (2026-12-14)。config/user_closed.json と同じ扱い", "ids": []}
    d["ids"] = sorted(set(d.get("ids", [])) | set(hit))
    json.dump(d, open(path, "w"), ensure_ascii=False, indent=1)


def skip(*_) -> str:
    """直近のシステムの合図 (通知したもの) に入らなかった時。見張り・記録は続け、保有中には入れず『仮』にする (2026-12-10 利用者)"""
    gone = positions._user_closed()
    cand = [p for p in positions.load() if not p.get("silent") and p.get("key") not in ("U", "TF") and p["id"] not in gone]
    if not cand:
        _out("📝 見送りの登録", "見送りにできる合図 (保有中の通知) はありません", 9807270)
        return "なし"
    p = max(cand, key=lambda q: q.get("opened", 0))
    try:
        d = json.load(open(positions.SKIPPED))
    except Exception:
        d = {"note": "利用者が入らなかった (見送った) システムの合図の id。見張り・記録・採点は続け、保有中には入れず『仮 (入っていない)』と書く (2026-12-10 利用者)", "ids": []}
    d["ids"] = sorted(set(d.get("ids", [])) | {p["id"]})
    json.dump(d, open(positions.SKIPPED, "w"), ensure_ascii=False, indent=1)
    word = "買い" if p["side"] == 1 else "売り"
    body = (f"{word} {p['entry']:.3f} ({p.get('key')}) は入らなかったものとして『仮』にしました。保有中には入れず、『入っていたら』の結果を記録し続けます"
            "\n値段が合図の値の近くに戻り、損切りまでの幅が元の合図とほぼ同じになったら『↩️ 入り直しの合図』を1回だけ送ります")
    _out("📝 見送りを登録 USD/JPY", body, 9807270)
    return body


def show() -> str:
    mine = [p for p in positions.load() if p.get("key") == "U"]
    body = "\n".join(f"・{'買い' if p['side'] == 1 else '売り'} {p['entry']:.3f} 損切り {p['stop']:.3f} 利確目安 {p['target']:.3f}" for p in mine) or "登録中の取引はありません"
    _out("📝 登録中の自分の取引", body, 9807270)
    return body


OUT = "state/mytrade_msg.json"


def _out(title, body, color):
    """送る内容をいったん保存する (保存 (git push) が成功してから notify_last で送る)"""
    os.makedirs("state", exist_ok=True)
    json.dump({"title": title, "body": body, "color": color}, open(OUT, "w"), ensure_ascii=False)
    print(title + "\n" + body)


def notify_last(cmd="list", *_):
    if cmd == "list":
        show()
    if os.path.exists(OUT):
        m = json.load(open(OUT))
        notify.send(m["title"], m["body"], m["color"])


if __name__ == "__main__":
    cmd, *args = sys.argv[1:] or ["list"]
    print({"register": register, "close": close, "cancel": cancel, "skip": skip, "list": show, "notify_last": notify_last}[cmd](*args))
