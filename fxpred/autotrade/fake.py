"""練習用口座の偽物 (試験と --dry 用)。成行は今の値段で約定し、損切り・利確は tick() で値段を動かした時に約定する"""
import itertools


class FakeBroker:
    env = "dry"

    def __init__(self, bid=150.000, spread=0.003, slip=0.0):
        self.bid, self.spread, self.slip = bid, spread, slip
        self.pos, self.done, self.n = {}, [], itertools.count(1)
        self.calls = []
        self.reject_precheck = False

    def price(self):
        return self.bid, round(self.bid + self.spread, 3)

    def positions(self):
        return [dict(p, related=[dict(o) for o in p["related"]]) for p in self.pos.values()]

    def orders(self):
        return [o for p in self.pos.values() for o in p["related"]]

    def closed(self):
        return list(self.done)

    def precheck(self, side, amount, sl, tp, ref):
        return {"ok": not self.reject_precheck, "status": 400 if self.reject_precheck else 200, "detail": "fake"}

    def open(self, side, amount, sl, tp, ref):
        bid, ask = self.price()
        px = round((ask if side == 1 else bid) + side * self.slip, 3)
        pid = str(next(self.n))
        rel = []
        if sl is not None:
            rel.append({"order_id": f"o{next(self.n)}", "type": "StopIfTraded", "price": round(sl, 3)})
        if tp is not None:
            rel.append({"order_id": f"o{next(self.n)}", "type": "Limit", "price": round(tp, 3)})
        self.pos[pid] = {"pos_id": pid, "ref": ref, "side": side, "amount": amount, "open_price": px, "related": rel}
        self.calls.append(("open", ref, side, px, sl, tp))
        return {"order_id": f"e{pid}", "related": [o["order_id"] for o in rel]}

    def modify(self, order_id, order_type, price, amount, buysell):
        for p in self.pos.values():
            for o in p["related"]:
                if o["order_id"] == order_id:
                    o["price"] = round(price, 3)
        self.calls.append(("modify", order_id, price))

    def cancel(self, ids):
        for p in self.pos.values():
            p["related"] = [o for o in p["related"] if o["order_id"] not in ids]

    def close(self, pos, px=None):
        p = self.pos.pop(pos["pos_id"])
        bid, ask = self.price()
        px = px if px is not None else (bid if p["side"] == 1 else ask)
        self.done.append({"open_pos_id": p["pos_id"], "close_price": px, "open_price": p["open_price"], "amount": p["amount"], "time": ""})
        self.calls.append(("close", p["ref"], px))
        return {"order_id": "c" + p["pos_id"]}

    def tick(self, bid):
        """値段を動かし、届いた損切り・利確を約定させる"""
        self.bid = bid
        for pid, p in list(self.pos.items()):
            px = bid if p["side"] == 1 else round(bid + self.spread, 3)
            for o in p["related"]:
                hit = (p["side"] * (px - o["price"]) <= 0) if "Stop" in o["type"] else (p["side"] * (px - o["price"]) >= 0)
                if hit:
                    self.close(p, o["price"])
                    break
