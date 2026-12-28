"""Cross-check the scorer against cut enumeration on small graphs."""

from pathlib import Path
import math
import sys
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from cracktwin.flow import maximum

if not __debug__:
    raise RuntimeError("Keep assertions enabled.")


def check_solver():
    assert maximum([10, 10], {(0, 1): 10}) == 10
    assert maximum([8], {(0,): 8}) == 8
    assert maximum([9, 1], {(0,): 3, (1,): 7}) == 4
    assert maximum([3, 5], {(0, 1): 4, (0,): 3, (1,): 1}) == 8
    rng = np.random.default_rng(7417)
    for size in range(1, 9):
        for _ in range(15):
            h = rng.random(size) * 9
            cc = defaultdict(float)
            for j in range(15):
                subset = tuple(np.flatnonzero(rng.random(size) > 0.55))
                if subset:
                    cc[subset] += rng.random() * 6
            check = math.inf
            for s in range(1 << size):
                S = {i for i in range(size) if s & (1 << i)}
                u = sum(x for i, x in enumerate(h) if i not in S) + sum(
                    x for k, x in cc.items() if not S.isdisjoint(k)
                )
                check = min(u, check)
            assert abs(maximum(list(h), cc) - check) < 1e-7


if __name__ == "__main__":
    check_solver()
    print("Passed 120 flow comparisons against exhaustive cuts.")
