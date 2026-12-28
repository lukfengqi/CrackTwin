"""Regression tests for score_queue. Test cases are analytic and do not add observations."""

from pathlib import Path
import json
import sys
import math
import random
import copy

here = Path(__file__).resolve().parent
if (here / "toy_queue.json").is_file():
    from score_queue import evaluate, Photo

    fixture = here / "toy_queue.json"
else:
    sys.path.insert(0, str(here.parent))
    from cracktwin.scoring import evaluate, Photo

    fixture = here.parent / "demo_data/toy_queue.json"
if not __debug__:
    raise RuntimeError("Keep Python assertions enabled.")
source = json.loads(fixture.read_text("utf8"))


def ok(a, b):
    assert abs(a - b) < 1.0e-9, (a, b)


a = evaluate(source, "short")
b = evaluate(source, "retrace", prefixes=True)
for key, y in dict(H=20.0, G=10.0, J=20.0, T=10.0, O=2 / 3, M=0.5, U=0.5, competition=10.0).items():
    ok(b["photographs"]["P"][key], y)
ok(a["mean"]["O"], 4 / 7)
ok(a["mean"]["U"], 4 / 7)
assert b["mean"]["O"] > a["mean"]["O"] and b["mean"]["U"] < a["mean"]["U"]
assert b["photographs"]["P"]["cut"]["actions"] == ["b", "c"]
for cap, count in [(0.0, 0), (1.74999, 0), (1.75, 1), (3.4999, 1), (3.5, 2)]:
    q = evaluate(source, "retrace", cap)
    assert q["accepted"] == count and q["mean"] == b["trace"][count]["mean"]
x = copy.deepcopy(source)
x["references"]["Q"] = source["references"]["P"]
x["queues"]["retrace"][-1]["photo"] = "Q"
z = evaluate(x, "retrace", prefixes=True)
ok(z["spent"], 4.2)
ok(z["mean"]["competition"], 0.0)
assert evaluate(x, "retrace", 1.75)["accepted"] == 1
ok(evaluate(x, "retrace", 1.75)["mean"]["U"], 1 / 3)
for wrong in [
    "risk",
    "negative",
    "repeated",
    "unknown",
    "point",
    "view",
    "reference",
    "empty",
    "exclusion",
    "over",
]:
    x = copy.deepcopy(source)
    seq = x["queues"]["retrace"]
    q = seq[-1]
    if wrong == "risk":
        q["risk"] = 101
    elif wrong == "negative":
        q["risk"] = -1
    elif wrong == "repeated":
        q["id"] = "b"
    elif wrong == "unknown":
        q["photo"] = "absent"
    elif wrong == "point":
        q["points"] = [[1, 3], [1, 3]]
    elif wrong == "view":
        q["window"] = 5
    elif wrong == "reference":
        x["references"]["P"].append(x["references"]["P"][1])
    elif wrong == "empty":
        x["references"]["P"] = []
    elif wrong == "exclusion":
        q["group"] = seq[0]["group"]
    elif wrong == "over":
        q["points"] = [[10, 10], [910, 10]]
    try:
        evaluate(x, "retrace", cap=0)
    except ValueError:
        pass
    else:
        raise AssertionError(wrong)
x = copy.deepcopy(source)
x["queues"]["short"][0]["points"] = [[10, 12], [18, 12]]
ok(evaluate(x, "short")["mean"]["O"], 0)
ok(evaluate(x, "short", radius=2.01)["mean"]["O"], 4 / 7)
# Brute-force directed proximity for one segment, independent of the spatial index.
rng = random.Random(889)
for i in range(72):

    def line():
        return [[rng.uniform(0, 15), rng.uniform(0, 15)] for _ in range(2)]

    def samples(p):
        a, b = p
        z = math.dist(a, b)
        n = math.ceil(z / 0.5)
        return z / n, [[u + (v - u) * (i + 0.5) / n for u, v in zip(a, b)] for i in range(n)]

    r = line()
    p = line()
    w, refs = samples(r)
    l, pred = samples(p)
    radius = (1, 2, 3)[i % 3]
    t = Photo([dict(points=r, window=0)], radius)
    t.add(dict(id="a", group="a", risk=0, points=p, window=0))
    v = t.measure()
    h = l * sum(any(math.dist(a, b) < radius - 1.0e-7 for b in refs) for a in pred)
    g = w * sum(any(math.dist(a, b) < radius - 1.0e-7 for a in pred) for b in refs)
    ok(v["H"], h)
    ok(v["G"], g)
    ok(v["T"], min(h, g))
    ok(v["J"], v["T"])
print(
    "Queue example, cost boundaries, invalid data, strict tolerance and 72 direct spatial checks passed."
)
