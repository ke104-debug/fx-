"""記録 (journal の CSV) に行を足す共通の道具 (2026-12-01)。
以前は『全部読んで、足して、全部書き直す』作りで、書き直すたびに前の行の小数の桁が変わる (0.23529411764705882 → ...588) など、
足していない行まで書き換わっていた (点検部隊『記録の消え方』が見つけた)。ここでは前の行には触らず、最後に足すだけにする。
新しい列が増えた時だけは、全部を書き直して見出しをそろえる (古い行の新しい列は空)"""
import csv
import os

import pandas as pd


def append(path: str, rows) -> None:
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict("records")
    elif isinstance(rows, dict):
        rows = [rows]
    rows = [r for r in rows if r is not None]
    if not rows:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, encoding="utf-8", newline="") as f:
            head = next(csv.reader(f), [])
        if head and set(cols) <= set(head):
            ends_nl = open(path, "rb").read()[-1:] in (b"\n", b"")
            with open(path, "a", encoding="utf-8", newline="") as f:
                if not ends_nl:
                    f.write("\n")
                w = csv.DictWriter(f, fieldnames=head, lineterminator="\n")
                for r in rows:
                    w.writerow({k: ("" if (v is None or (isinstance(v, float) and v != v)) else v) for k, v in r.items()})
            return
        old = pd.read_csv(path)
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
        return
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
