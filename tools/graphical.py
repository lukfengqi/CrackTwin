"""Build the vector graphical abstract directly from the measurement archive, using ReportLab.
Usage: python tools/graphical.py [data directory] [output PDF]. For matching typography install
Times New Roman and Arial, or provide an equivalent path. Liberation fonts work on Linux.
"""

import sys
import csv
import json
import os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

base = Path(__file__).resolve().parents[1]
data = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "docs" / "results" / "numbers"
dest = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else base / "outputs" / "CrackTwin_Graphical_Abstract.pdf"
)
dest.parent.mkdir(parents=True, exist_ok=True)


def register(name, windows, linux):
    for d in [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / windows,
        Path("/usr/share/fonts/truetype/liberation2") / linux,
        Path("/usr/share/fonts/truetype/liberation") / linux,
    ]:
        if d.is_file():
            pm.registerFont(TTFont(name, str(d)))
            return
    raise FileNotFoundError("Install Arial and Times New Roman, or the Liberation 2 font family.")


register("body", "arial.ttf", "LiberationSans-Regular.ttf")
register("bold", "arialbd.ttf", "LiberationSans-Bold.ttf")
register("head", "timesbd.ttf", "LiberationSerif-Bold.ttf")
example = json.loads((data / "example.json").read_text("utf-8-sig"))
a, b = example["scores"]
assert b["action"] == 80 and example["image"] == 785
dO = b["O"] - a["O"]
dU = b["U"] - a["U"]
dL = b["submitted"] - a["submitted"]
dT = b["allocated"] - a["allocated"]
assert abs(dT) < 1.0e-10 and abs(b["covered"] - a["covered"]) < 1e-10
with (data / "competition_batches.csv").open(encoding="utf-8-sig") as f:
    o = [
        x
        for x in csv.DictReader(f)
        if x["graph"] == "segment"
        and x["source"] == "masonry"
        and x["arm"] == "FieldsOnly51"
        and x["opponent"] == "Marginal"
    ]


def indicators(t):
    rows = sorted((x for x in o if x["timing"] == t), key=lambda r: int(r["batch"]))
    assert len(rows) == 42 and [int(v["batch"]) for v in rows] == list(range(42))
    return [float(x["U"]) * float(x["O"]) < 0 for x in rows]


terminal = indicators("full")
short = indicators("earlier")
assert sum(terminal) == 42 and sum(short) == 9
W, H = 704, 290
c = canvas.Canvas(
    str(dest), pagesize=(W, H), invariant=1, pageCompression=1, initialFontName="body"
)
c.setTitle("Repeated crack detections and the choice of a review queue")
c.setAuthor("Fengqi Lu")
c.setSubject(
    "Masonry. Replayed review budgets. Values from example.json and competition_batches.csv. Drawn with reproducible plotting code prepared with OpenAI Codex."
)
navy = "#152E43"
sub = "#415A6A"
quiet = "#547082"
gray = "#B6C6CF"
pale = "#E2EAF0"
blue = "#245A94"
teal = "#007C70"
which = "#AC5025"


def label(s, x, y, pt=16, font="body", color=navy, anchor="l", limit=700):
    w = pm.stringWidth(s, font, pt)
    left = x - {"c": 0.5, "r": 1.0, "l": 0}[anchor] * w
    assert w <= limit + 0.01 and left > 0 and left + w < W and y < H, (s, round(w, 1), limit, left)
    c.setFont(font, pt)
    c.setFillColor(HexColor(color))
    c.drawString(left, H - y, s)


def line(x, y, X, Y, color=gray, weight=1):
    c.setLineWidth(weight)
    c.setStrokeColor(HexColor(color))
    c.line(x, H - y, X, H - Y)


def box(x, y, w, h, fill, edge=None):
    c.setFillColor(HexColor(fill))
    if edge:
        c.setStrokeColor(HexColor(edge))
        c.setLineWidth(0.75)
    c.rect(x, H - y - h, w, h, stroke=int(edge is not None), fill=1)


label(
    "When repeated crack detections change the preferred review queue",
    W / 2,
    32,
    22.5,
    "head",
    navy,
    "c",
    680,
)
line(16, 46, 688, 46, navy, 1.25)
line(350, 63, 350, 271, gray, 0.85)
label("One more trace in a masonry image", 18, 78, 19.25, "head", navy, limit=320)
label(
    f"{dL:.2f} pixels submitted, {abs(dT):.0f} newly covered", 18, 102, 15.6, "body", sub, limit=320
)
label("Batches with opposite rankings", 375, 78, 19.25, "head", navy, limit=315)
label("Joint planner vs. greedy rule in masonry", 375, 102, 15.6, "body", sub, limit=316)
left, zero, right = 19.0, 246.0, 303.0
for y, name, dif, clr in [(136, "Conventional F1", dO, blue), (207, "Single-credit F1", dU, teal)]:
    label(name, 18, y, 16.5, "bold", clr)
    label(("+" if dif > 0 else "−") + f"{abs(dif):.2f}", 324, y, 17.2, "bold", clr, "r")
    yy = y + 17
    line(left, yy, right, yy, pale, 1.5)
    xx = zero + dif * (zero - left) / 4
    line(zero, yy, xx, yy, clr, 5.5)
    line(zero, yy - 9, zero, yy + 9, navy, 1.4)
    c.setFillColor(HexColor(clr))
    c.circle(xx, H - yy, 5.8, fill=1, stroke=0)
for val in [-4, -3, -2, -1, 0, 1]:
    xp = zero + val * (zero - left) / 4
    label(str(val).replace("-", "−"), xp, 248, 13.6, "body", sub, "c")
label("Change in F1 (percentage points)", 171, 271, 15.1, "body", navy, "c")
for y, name, flags in [
    (136, "Full simulated budget", terminal),
    (207, "Comparable expenditure", short),
]:
    label(name, 375, y, 16.15, "bold", navy, limit=214)
    label(str(sum(flags)) + " of 42", 685, y, 17.2, "bold", which, "r")
    for j, opposed in enumerate(flags):
        col = j % 21
        row = j // 21
        box(
            376 + col * 14.82,
            y + 10 + row * 14.5,
            11.95,
            11.95,
            which if opposed else "#F2F5F7",
            None if opposed else "#A8B8C3",
        )
box(375, 259, 11.95, 11.95, which)
label("Disagree", 395, 270, 15, "body", navy)
box(533, 259, 11.95, 11.95, "#F2F5F7", "#A8B8C3")
label("Agree", 553, 270, 15, "body", navy)
c.showPage()
c.save()
print(
    dest.name,
    "delta in percentage points",
    round(dO, 4),
    round(dU, 4),
    "reversals",
    sum(terminal),
    sum(short),
)
