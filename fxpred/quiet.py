"""黙って握りつぶしている失敗の記録 (2026-12-02 K014: 黙って止まるところに自主的に気づく)。
except で何もしない作りの場所 (120か所) は、たまの失敗なら正しい (値が無い時に飛ばす等) が、毎回失敗していれば
『機能が黙って止まっている』(Discord のボットの鍵・ユーロの取得の型)。ここで場所ごとに数え、プロセスの終わりに
journal/quiet_fail.csv へ1行ずつ残す。点検部隊『黙った失敗』が、同じ場所が長く失敗し続けていないかを見る"""
import atexit
import os
import time

_C: dict[str, list] = {}
LOG = os.path.join(os.path.dirname(__file__), "..", "journal", "quiet_fail.csv")


def note(where: str, e: BaseException | None = None) -> None:
    x = _C.setdefault(where, [0, ""])
    x[0] += 1
    if e is not None and not x[1]:
        x[1] = f"{type(e).__name__} {str(e)[:60]}".replace(",", " ").replace("\n", " ")


@atexit.register
def _flush():
    if not _C or os.getenv("FX_QUIET_NOLOG"):
        return
    try:
        new = not os.path.exists(LOG)
        with open(LOG, "a", encoding="utf-8") as f:
            if new:
                f.write("time_utc,where,count,sample\n")
            t = time.strftime("%Y-%m-%d %H:%M", time.gmtime())
            for w, (n, s) in sorted(_C.items()):
                f.write(f"{t},{w},{n},{s}\n")
    except Exception:
        pass
