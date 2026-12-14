"""通知の見た目 (視認性重視)。売買の判断・エントリー・損切り・利確・信頼度を必ず先頭に置く"""


def pips(a, b, side=1):
    """ポジションから見た損益 (pips)。損切りは常にマイナス、利確は常にプラスになる"""
    return round(side * (b - a) * 100)


import re


def clean(x: str) -> str:
    """条件の説明を短い言葉に"""
    x = x.split("、ただし")[0]
    rules = [(r"^時間足 \((.+)が(上昇|下降)\)$", r"\1が\2"),
             (r"^時間足 \((上昇|下降)の時間足なし.*\)$", "時間足の方向がそろっていない"),
             (r"^時間足 \((.+)\)$", r"時間足: \1"),
             (r"^価格帯 \(重要な価格帯が近くにない\)$", "下値・上値から離れた位置"),
             (r"^価格帯 \((.+)\)$", r"\1"),
             (r"^市場心理 \(VIX 低下.*\)$", "VIX低下でリスク回避が和らぐ"),
             (r"^市場心理 \(VIX 上昇.*\)$", "VIX上昇でリスク回避が強まる"),
             (r"^AIモデル \((.+?)\)?$", r"AIモデル: \1")]
    for pat, rep in rules:
        if re.match(pat, x):
            return re.sub(pat, rep, x)
    return x


# 作戦ごとの利確・決済のタイミング (23年の検証で使った決済そのもの。2026-11-27 利用者の要望: チャンス通知に利確のタイミングを必ず付ける)
# 転換ラインでの早めの利確・途中で損切りを建値に動かすことは、どの作戦でも成績が下がったので勧めない
EXIT_PLAN = {
    "SF": ["利確: {target:.2f} に届いたら (損切り幅の2倍)。注文 (IFD-OCO) で置いておく",
           "届かなければ 24時間後に、損益にかかわらず決済 (通知します)",
           "途中で損切りは動かさない (建値に動かすと23年の成績が下がる)"],
    "S": ["利確の値は置かずに伸ばす",
          "1R (損切り幅と同じだけ) 進んだら損切りを建値へ、その後は最も伸びた値から2ATR後ろへ引き上げ (その都度通知)",
          "引き上げた損切りに届いたら決済 (通知します)。最長9日"],
    "TF": ["利確の値は置かずに伸ばす (数日〜数週間)",
           "最も伸びた値から 5×日足ATR 後ろへ損切りを引き上げ (10pips 以上上げたら通知)",
           "毎朝10時に流れが下向きに変わったら決済 (通知します)"],
    "TL": ["利確の値は置かずに伸ばす (最長24時間)",
           "2R (損切り幅の2倍) 進んだら損切りを建値へ、その後は最も伸びた値から4ATR (15分足) 後ろへ引き上げ (その都度通知)。1R で建値に動かすと伸びる前に建値で終わることが多く、23年の成績が下がる (+0.18R → +0.15R)",
           "引き上げた損切りか24時間で決済 (通知します)"],
    "TLB": ["利確の値は置かずに伸ばす (最長24時間)",
           "2R (損切り幅の2倍) 進んだら損切りを建値へ、その後は最も伸びた値から4ATR (15分足) 後ろへ引き上げ (その都度通知)。1R で建値に動かすと伸びる前に建値で終わることが多く、23年の成績が下がる (+0.18R → +0.15R)",
           "引き上げた損切りか24時間で決済 (通知します)"],
    "MC": ["利確の値は置かずに伸ばす (日本時間0時か24時間の早い方まで)",
           "2R (損切り幅の2倍) 進んだら損切りを建値へ、その後は最も伸びた値から4ATR (15分足) 後ろへ引き上げ (その都度通知)",
           "引き上げた損切りか、日本時間0時 (24時間より早ければ) で決済 (通知します)。夜中の薄い時間まで持たない方が23年で良い"],
    "MC4": ["利確の値は置かずに伸ばす (最長24時間)",
           "2R (損切り幅の2倍) 進んだら損切りを建値へ、その後は最も伸びた値から4ATR (15分足) 後ろへ引き上げ (その都度通知)",
           "引き上げた損切りか24時間で決済 (通知します)"],
    "D1": ["利確の値は置かずに伸ばす (最長24時間)",
           "2R (損切り幅の2倍) 進んだら損切りを建値へ、その後は最も伸びた値から4ATR (15分足) 後ろへ引き上げ (その都度通知)",
           "引き上げた損切りか24時間で決済 (通知します)"],
}


def _stats(key):
    try:
        import json, os
        return json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "strategy_stats.json")))["stats"].get(key)
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("fmt:54", _qe)
        return None


# 決済の説明の短い形 (EXIT_PLAN の要約)
EXIT_SHORT = {"SF": "利確 {target:.2f} か24時間後。途中で損切りは動かさない",
              "S": "1R進んだら建値 → 最も伸びた値から2ATR後ろで追う・最長9日 (都度通知)",
              "TF": "最も伸びた値から5×日足ATR後ろで追う。毎朝10時に流れが下向きなら決済 (都度通知)",
              "TL": "2R進んだら建値 → 最も伸びた値から4ATR後ろで追う・最長24時間 (都度通知)",
              "TLB": "2R進んだら建値 → 最も伸びた値から4ATR後ろで追う・最長24時間 (都度通知)",
              "MC": "2R進んだら建値 → 最も伸びた値から4ATR後ろで追う・日本時間0時か24時間の早い方で手じまい (都度通知)",
              "MC4": "2R進んだら建値 → 最も伸びた値から4ATR後ろで追う・最長24時間 (都度通知)",
              "D1": "2R進んだら建値 → 最も伸びた値から4ATR後ろで追う・最長24時間 (都度通知)"}
_NOISE = ("統括AI: 承認", "監査AI", "15分以内に入るのが基本")


def _noise(x: str) -> bool:
    """通知に書かなくてよい注意 (いつも同じ文・問題なしの知らせ・安い手数料)"""
    return x.startswith(_NOISE) or (x.startswith("手数料の目安") and "→" not in x)


def _short(x: str) -> str:
    """長い理由・注意を短く (括弧の中の補足を落とし、60字まで)"""
    import re as _r
    x = _r.sub(r"流れ: 大きな流れ \((\S+)\) (.) / 中くらい \((\S+)\) (.) / 15分足 (.) → .*", r"流れ \1\2・\3\4・15分\5", x)
    for pat, rep in ((r"^⚡ 合図の足の確定 \(([\d.]+)\) から有利な向きに ([\d.]+)ATR 動いた後.*", r"⚡ 合図の足 (\1) から \2ATR 動いた後 (根拠は弱め・損切り幅が広い)"),
                     (r"^🇯🇵 介入警戒中 \(段階(\d)\).*", r"🇯🇵 介入警戒 (段階\1): 急落で損切りが滑ることあり。損切り注文は必ず"),
                     (r"^同じ向きの合図をすでに (\d+)つ見張り中 \(これは(\d+)つ目\).*", r"同じ向きは\2つ目 (合わせた損失に注意)"),
                     (r"^手数料の目安 ([\d.]+)pips \(損切り幅 \d+pips の (\d+%)\) → (.*)", r"\3 (\1pips・損切り幅の\2)")):
        x = _r.sub(pat, rep, x)
    return x if len(x) <= 70 else x[:69] + "…"


def org_label(key: str | None) -> str:
    """その作戦がどの組織のものか (config/orgs.json)。両方の組織にあれば【組織A・B 共通】"""
    if not key:
        return ""
    try:
        import json, os
        o = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "orgs.json")))["orgs"]
    except Exception as _qe:
        __import__("fxpred.quiet", fromlist=["note"]).note("fmt:65", _qe)
        return ""
    names = [v.get("label", v["name"]) for v in o.values() if key in v["keys"]]   # 2026-12-08: 組織1・A部 など
    if len(names) >= 2:
        if all(n.startswith("組織1・") and n.endswith("部") for n in names):
            return "【組織1・" + "・".join(n[4:-1] for n in names) + "部 共通】"
        return "【" + "・".join([names[0]] + [n.replace("組織", "") for n in names[1:]]) + " 共通】"
    return f"【{names[0]}】" if names else ""


def signal(side: int, entry: float, stop: float, target: float | None, conf: int, reasons: list[str],
           cautions: list[str], valid: str, no_trade: list[str] | None = None, key: str | None = None,
           state: str | None = None) -> tuple[str, str]:
    # 信頼度 = その作戦の23年の勝率 (2026-11-27 K003: 以前の点数は2.8年のデータで決めた配点で、テクニカルを予想に使っていた)
    ss = _stats(key) if key else None
    conf_note = ""
    conf_word = "信頼度"
    ev_line = None
    src = None
    if ss:
        src = ((ss.get("states") or {}).get(state) if state else None) or ss
    if src and "nolose" in src:
        # 2026-12-01 利用者の指示 (1+2): 勝率は低く出るが、損切りを建値に上げるので『負けない割合』と『1回平均の期待値』で示す
        conf_word = "負けない割合"
        conf = int(round(src["nolose"] * 100))
        sp = abs(entry - stop) * 100
        conf_note = (f"（勝ち {src['win']:.0%}・建値付近で終わる {src['nolose'] - src['win']:.0%}・損切り {src['lose']:.0%}。"
                     f"{(src['label'] + 'の') if src.get('label') else '過去'}23年 {src['n']}回、作る期間 {src['nolose_build']:.0%}・確かめる期間 {src['nolose_check']:.0%}）")
        ev_line = (f"**期待値　: 1回平均 {src['R']:+.2f}R**（今回の損切り幅 {sp:.0f}pips なら 約 {src['R'] * sp:+.1f}pips。"
                   f"勝つ時は平均 {src['winR']:+.1f}R = 約 {src['winR'] * sp:+.0f}pips で、小さい損を取り返す形）")
    elif ss:
        sub = (ss.get("states") or {}).get(state) if state else None   # 状態ごとの成績がある作戦は、その状態の勝率 (K009)
        if sub:
            conf = int(round(sub["win"] * 100))
            conf_note = (f"（{sub['label']}の23年の勝率。{sub['n']}回・1回平均 {sub['R']:+.2f}R。"
                         "損切りより利益を大きく取るので5割未満でもプラス）")
        else:
            conf = int(round(ss["win"] * 100))
            conf_note = f"（23年の勝率。{ss['n']}回・1回平均 {ss['R']:+.2f}R。損切りより利益を大きく取るので5割未満でもプラス）"
    if target is None:                     # 利確を決めない作戦でも、目安は必ず出す (損切り幅の2倍)
        target = entry + side * 2 * abs(entry - stop)
    word = "買い" if side == 1 else "売り"
    mark = "🟢" if side == 1 else "🔴"
    # 2026-12-03 利用者『必要な通知を圧縮して』: 1画面に。入る値・損切り・利確・期待値を先頭に、根拠の数字は最後の1行に
    if no_trade:
        title = f"⚪ 見送り推奨 USD/JPY ({word}の条件は成立)"
    else:
        # 2026-12-03 利用者『勝利 or 期待値のような形で』: 題に 勝率 と 1回平均の期待値 (pips)
        if src and "win" in src and "R" in src:
            title = (f"{org_label(key)}{mark} {word} USD/JPY {entry:.2f}　勝率 {src['win']:.0%}・期待値 {src['R'] * abs(entry - stop) * 100:+.1f}pips")
        else:
            title = f"{org_label(key)}{mark} {word} USD/JPY {entry:.2f}　勝率 {conf}%"
    lo, hi = sorted((entry - 0.05, entry + 0.05))
    sp_ = abs(entry - stop) * 100
    trail_key = key in ("S", "TF", "TL", "TLB", "MC", "MC4", "D1")
    lines = [f"**{'見送り' if no_trade else word} {lo:.2f}〜{hi:.2f}**　{valid}",
             f"**損切り {stop:.2f}**（{pips(entry, stop, side):+d}pips）　"
             + ("利確は置かない (伸ばす)" if trail_key else f"**利確 {target:.2f}**（{pips(entry, target, side):+d}pips）")]
    if ev_line and src:
        lines.append(f"**勝率 {src['win']:.0%}**（勝てば平均 約 {src['winR'] * sp_:+.0f}pips）・**期待値 1回平均 約 {src['R'] * sp_:+.1f}pips** ({src['R']:+.2f}R)")
    lines.append("━━━━━━━━━━")
    if no_trade:
        lines.append("見送りの理由: " + " / ".join(clean(x) for x in no_trade[:2]))
    lines.append("理由: " + " / ".join(_short(clean(x)) for x in reasons[:3] if x))
    imp = [_short(clean(x)) for x in (cautions or []) if x and not _noise(x)]
    pri = lambda x: 0 if "介入" in x else 1 if x.startswith("⚡") else 2 if "手数料" in x else 3
    lines += [f"⚠️ {x}" for x in sorted(imp, key=pri)[:3]]
    if key in EXIT_PLAN:
        lines.append("決済: " + EXIT_SHORT.get(key, " / ".join(EXIT_PLAN[key])).format(target=target, stop=stop))
    if src and "nolose" in src:
        lines.append(f"📊 {(src['label'].split(' (')[0] + 'の') if src.get('label') else ''}23年 {src['n']}回: 勝ち {src['win']:.0%}・建値付近 {src['nolose'] - src['win']:.0%}・損切り {src['lose']:.0%} (負けない {src['nolose']:.0%})")
    elif conf_note:
        lines.append("📊 " + conf_note.strip("（）"))
    if not no_trade:   # 2026-12-14 利用者『やる事は書いてあったけど手順が書いてなくてリソース食った』: 入った後の手順を1行で
        lines.append("📝 入ったら: GitHub アプリ → fx- → Actions →『自分の取引を登録』→ Run workflow → 操作『登録』・約定価格 (損切りは注文の値、空ならシステムが決める)")
    lines.append("※参考情報です。利益を保証しません")
    return title, "\n".join(lines)
