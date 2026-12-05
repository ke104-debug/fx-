"""1分足で決済までたどる (研究用の共通部品)。2Rで建値・最も伸びた値から trail 後ろで追いかけ・最長 hold_ns"""
from numba import njit


@njit(cache=True)
def walk(O, H, L, C, TM, i0, s, e, r, trail, be, hold_ns):
    stop = e - s * r; best = e; tend = TM[i0] + hold_ns; n = len(O)
    for i in range(i0, n):
        if TM[i] >= tend:
            return i, O[i]
        if s == 1:
            if L[i] <= stop:
                return i, min(O[i], stop) if i > i0 else stop
            if H[i] > best:
                best = H[i]
            if best - e >= be * r and stop < e:
                stop = e
            if best - trail > stop:
                stop = best - trail
        else:
            if H[i] >= stop:
                return i, max(O[i], stop) if i > i0 else stop
            if L[i] < best:
                best = L[i]
            if e - best >= be * r and stop > e:
                stop = e
            if best + trail < stop:
                stop = best + trail
    return n - 1, C[n - 1]
