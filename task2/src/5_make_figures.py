#!/usr/bin/env python3
"""
5_make_figures.py — Task 2 figures for the write-up, as plain SVG (no plotting library)
======================================================================================

Reads the saved predictions and training logs (nothing is re-run) and writes:

    task2/docs/figures/fig1_metrics_by_epoch.svg   validation accuracy / macro F1 per epoch
    task2/docs/figures/fig2_gained_lost.svg        stories gained / lost between stages
    task2/docs/figures/fig3_confusion_test.svg     test confusion matrix, genres involved in errors
    task2/docs/figures/fig4_training_loss.svg      training loss per logged step (run 2)
    task2/docs/figures/confusion_test_full.csv     the full 99 × 99 test confusion matrix

Colours: the validated reference palette (categorical slots 1–3; blue↔red diverging
pair; single-hue blue ramp for counts), with dark-mode steps selected by a
prefers-color-scheme rule inside each SVG. Every figure has its numbers as a table
in task2/docs/task2_report.md, which is also the relief for the two light-mode slots
below 3:1 contrast.

Usage:  python task2/src/5_make_figures.py
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

A = Path("task2/artifacts")
OUT = Path("task2/docs/figures")

STYLE = """<style>
  .bg{fill:#ffffff}.t1{fill:#191919}.t2{fill:#666666}.grid{stroke:#e6e6e6}.axis{stroke:#b3b3b3}
  .s1{stroke:#257de0;fill:#257de0}.s2{stroke:#f47230;fill:#f47230}.s3{stroke:#00b894;fill:#00b894}
  .pos{fill:#257de0}.neg{fill:#ec4647}.ring{stroke:#ffffff}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919}.t1{fill:#efefef}.t2{fill:#9c9c9c}.grid{stroke:#333333}.axis{stroke:#5c5c5c}
    .s1{stroke:#338ced;fill:#338ced}.s2{stroke:#e76624;fill:#e76624}.s3{stroke:#00a888;fill:#00a888}
    .pos{fill:#338ced}.neg{fill:#eb6263}.ring{stroke:#191919}
  }
  text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}
</style>"""
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # blue ramp, light → dark


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def acc_f1(rows: list[dict], labels: list[str]) -> tuple[float, float]:
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    for r in rows:
        if r["correct"]:
            tp[r["gold"]] += 1
        else:
            fp[r["pred"]] += 1
            fn[r["gold"]] += 1
    f1 = []
    for c in labels:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(x["correct"] for x in rows) / len(rows), sum(f1) / len(labels)


def svg(w: int, h: int, body: list[str], title: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{escape(title)}">{STYLE}<rect class="bg" width="{w}" height="{h}"/>' + "".join(body) + "</svg>")


# ---------------------------------------------------------------------------- #
def fig_epochs(labels) -> None:
    run2 = [("eval_epoch_0", A / "qlora/eval_epoch_0/predictions_val.jsonl")] + \
           [(f"e{e}", A / f"qlora_3ep/eval_epoch_{e}/predictions_val.jsonl") for e in (1, 2, 3)]
    run1 = [A / f"qlora/eval_epoch_{e}/predictions_val.jsonl" for e in (0, 1, 2)]
    acc2, f12 = zip(*[acc_f1(load(p), labels) for _, p in run2])
    acc1 = [acc_f1(load(p), labels)[0] for p in run1]
    series = [("s1", "Accuracy (run 2)", list(acc2)), ("s2", "Macro F1 (run 2)", list(f12)),
              ("s3", "Accuracy (run 1, replicate)", acc1)]
    W, H, L, R, T, B = 760, 420, 64, 250, 56, 56
    lo, hi = 0.3, 0.8
    x = lambda e: L + e * (W - L - R) / 3
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    b = [f'<text class="t1" x="{L}" y="26" font-size="16" font-weight="600">Validation accuracy and macro F1 by epoch</text>',
         f'<text class="t2" x="{L}" y="44" font-size="12">100 validation stories · epoch 0 = zero-shot (no training)</text>']
    for v in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        b.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke-width="1"/>'
                 f'<text class="t2" x="{L - 8}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end">{v:.1f}</text>')
    for e in range(4):
        b.append(f'<text class="t2" x="{x(e):.1f}" y="{H - B + 20}" font-size="11" text-anchor="middle">'
                 f'{"0 (zero-shot)" if e == 0 else e}</text>')
    b.append(f'<text class="t2" x="{(L + W - R) / 2}" y="{H - 14}" font-size="12" text-anchor="middle">Epoch</text>')
    label_y = {}
    for cls, name, vals in series:
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        dash = ' stroke-dasharray="6 4"' if "replicate" in name else ""
        b.append(f'<polyline class="{cls}" points="{pts}" style="fill:none" stroke-width="2"{dash}/>')
        for i, v in enumerate(vals):
            b.append(f'<circle class="{cls} ring" cx="{x(i):.1f}" cy="{y(v):.1f}" r="5" stroke-width="2" '
                     f'style="fill:var(--x)"/>'.replace('style="fill:var(--x)"', ""))
            b.append(f'<circle class="{cls}" cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" stroke="none"/>')
        ly = y(vals[-1])
        while any(abs(ly - o) < 18 for o in label_y.values()):
            ly += 18
        label_y[name] = ly
        gx = x(3) + 14
        b.append(f'<line class="{cls}" x1="{gx:.1f}" x2="{gx + 16:.1f}" y1="{ly:.1f}" y2="{ly:.1f}" stroke-width="2"{dash}/>'
                 f'<text class="t1" x="{gx + 22:.1f}" y="{ly + 4:.1f}" font-size="12">{escape(name)} {vals[-1]:.2f}</text>')
    (OUT / "fig1_metrics_by_epoch.svg").write_text(svg(W, H, b, "Validation accuracy and macro F1 by epoch"),
                                                   encoding="utf-8")
    return series


def fig_gained_lost() -> list[tuple[str, int, int]]:
    def m(p):
        return {r["story_id"]: r["correct"] for r in load(p)}
    st = [m(A / "qlora/eval_epoch_0/predictions_val.jsonl")] + \
         [m(A / f"qlora_3ep/eval_epoch_{e}/predictions_val.jsonl") for e in (1, 2, 3)]
    pairs = [("Val 0→1", st[0], st[1]), ("Val 1→2", st[1], st[2]), ("Val 2→3", st[2], st[3]),
             ("Test 0→3", m(A / "zero_shot/predictions_test.jsonl"), m(A / "qlora_3ep/test_epoch_3/predictions_test.jsonl"))]
    data = [(n, sum(not a[s] and b[s] for s in b), sum(a[s] and not b[s] for s in b)) for n, a, b in pairs]
    W, H, L, T, B = 640, 400, 70, 60, 50
    top, bot = 75, 15
    zero = T + top / (top + bot) * (H - T - B)
    sy = (H - T - B) / (top + bot)
    bw, gap = 64, (W - L - 30 - 4 * 64) / 4
    b = [f'<text class="t1" x="{L}" y="26" font-size="16" font-weight="600">Stories gained and lost between stages</text>',
         f'<text class="t2" x="{L}" y="44" font-size="12">Above: wrong → right · below: right → wrong · epoch 0 = zero-shot</text>']
    for v in (-10, 0, 25, 50, 75):
        yy = zero - v * sy
        b.append(f'<line class="{"axis" if v == 0 else "grid"}" x1="{L}" x2="{W - 20}" y1="{yy:.1f}" y2="{yy:.1f}" stroke-width="1"/>'
                 f'<text class="t2" x="{L - 8}" y="{yy + 4:.1f}" font-size="11" text-anchor="end">{abs(v)}</text>')
    for i, (name, gain, lost) in enumerate(data):
        x0 = L + gap / 2 + i * (bw + gap)
        hg, hl = gain * sy, lost * sy
        # 4px rounded data-ends, anchored to the baseline (square at the baseline)
        b.append(f'<path class="pos" d="M{x0:.1f},{zero:.1f} V{zero - hg + 4:.1f} q0,-4 4,-4 H{x0 + bw - 4:.1f} '
                 f'q4,0 4,4 V{zero:.1f} Z"/>')
        b.append(f'<path class="neg" d="M{x0:.1f},{zero + 2:.1f} V{zero + 2 + hl - 4:.1f} q0,4 4,4 H{x0 + bw - 4:.1f} '
                 f'q4,0 4,-4 V{zero + 2:.1f} Z"/>')
        b.append(f'<text class="t1" x="{x0 + bw / 2:.1f}" y="{zero - hg - 6:.1f}" font-size="12" text-anchor="middle">+{gain}</text>'
                 f'<text class="t1" x="{x0 + bw / 2:.1f}" y="{zero + 2 + hl + 14:.1f}" font-size="12" text-anchor="middle">−{lost}</text>'
                 f'<text class="t2" x="{x0 + bw / 2:.1f}" y="{H - 16}" font-size="12" text-anchor="middle">{name}</text>')
    b.append(f'<rect class="pos" x="{L + 10}" y="62" width="10" height="10" rx="2"/><text class="t1" x="{L + 25}" y="71" font-size="12">gained (wrong → right)</text>'
             f'<rect class="neg" x="{L + 10}" y="80" width="10" height="10" rx="2"/><text class="t1" x="{L + 25}" y="89" font-size="12">lost (right → wrong)</text>')
    (OUT / "fig2_gained_lost.svg").write_text(svg(W, H, b, "Stories gained and lost between stages"), encoding="utf-8")
    return data


def fig_confusion(labels) -> tuple[int, int]:
    rows = load(A / "qlora_3ep/test_epoch_3/predictions_test.jsonl")
    cm = collections.Counter((r["gold"], r["pred"]) for r in rows)
    with open(OUT / "confusion_test_full.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gold \\ predicted"] + labels)
        for g in labels:
            w.writerow([g] + [cm[(g, p)] for p in labels])
    involved = sorted({r["gold"] for r in rows if not r["correct"]} | {r["pred"] for r in rows if not r["correct"]})
    n = len(involved)
    cell, L, T = 13, 190, 200
    W, H = L + n * cell + 30, T + n * cell + 60
    vmax = max(cm.values())
    b = [f'<text class="t1" x="20" y="26" font-size="16" font-weight="600">Test confusion matrix — genres involved in errors ({n} of 99)</text>',
         f'<text class="t2" x="20" y="44" font-size="12">Rows: true genre · columns: predicted · darker = more stories · '
         f'diagonal = correct · final model, 200 test stories</text>']
    for i, g in enumerate(involved):
        yy = T + i * cell
        b.append(f'<text class="t1" x="{L - 6}" y="{yy + cell - 3}" font-size="9.5" text-anchor="end">{escape(g)}</text>')
        xx = L + i * cell
        b.append(f'<text class="t1" font-size="9.5" transform="translate({xx + cell - 3},{T - 6}) rotate(-60)">{escape(g)}</text>')
    for i, g in enumerate(involved):
        for j, p in enumerate(involved):
            c = cm[(g, p)]
            xx, yy = L + j * cell, T + i * cell
            if c:
                col = SEQ[min(len(SEQ) - 1, 1 + round((c / vmax) * (len(SEQ) - 2)))]
                b.append(f'<rect x="{xx + 1}" y="{yy + 1}" width="{cell - 2}" height="{cell - 2}" rx="2" fill="{col}">'
                         f'<title>{escape(g)} → {escape(p)}: {c}</title></rect>')
            elif i == j:
                b.append(f'<rect class="grid" x="{xx + 1}" y="{yy + 1}" width="{cell - 2}" height="{cell - 2}" rx="2" '
                         f'fill="none" stroke-width="1"/>')
    b.append(f'<text class="t2" x="{L}" y="{H - 24}" font-size="11">Count scale: ' +
             " ".join(f'<tspan fill="{SEQ[1 + round(k / vmax * (len(SEQ) - 2))]}">■</tspan> {k}' for k in range(1, vmax + 1)) +
             "</text>")
    (OUT / "fig3_confusion_test.svg").write_text(svg(W, H, b, "Test confusion matrix"), encoding="utf-8")
    return n, vmax


def fig_loss() -> int:
    log = load(A / "qlora_3ep/train_log.jsonl")
    pts = [(d["step"], d["loss"]) for d in log]
    W, H, L, R, T, B = 720, 360, 64, 40, 56, 56
    smax = 132
    x = lambda s: L + s / smax * (W - L - R)
    y = lambda v: T + (1.0 - v) / 1.0 * (H - T - B)
    b = [f'<text class="t1" x="{L}" y="26" font-size="16" font-weight="600">Training loss (answer tokens only), run 2</text>',
         f'<text class="t2" x="{L}" y="44" font-size="12">Mean over each 5-step window · 44 steps per epoch · 2× T4</text>']
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        b.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke-width="1"/>'
                 f'<text class="t2" x="{L - 8}" y="{y(v) + 4:.1f}" font-size="11" text-anchor="end">{v:.2f}</text>')
    for e in (1, 2):
        b.append(f'<line class="axis" x1="{x(44 * e):.1f}" x2="{x(44 * e):.1f}" y1="{T}" y2="{H - B}" stroke-width="1" stroke-dasharray="3 3"/>'
                 f'<text class="t2" x="{x(44 * e) + 4:.1f}" y="{T + 12}" font-size="11">end of epoch {e}</text>')
    for s in (0, 44, 88, 132):
        b.append(f'<text class="t2" x="{x(s):.1f}" y="{H - B + 20}" font-size="11" text-anchor="middle">{s}</text>')
    b.append(f'<text class="t2" x="{(L + W - R) / 2}" y="{H - 14}" font-size="12" text-anchor="middle">Optimizer step</text>')
    b.append(f'<polyline class="s1" points="{" ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in pts)}" style="fill:none" stroke-width="2"/>')
    (OUT / "fig4_training_loss.svg").write_text(svg(W, H, b, "Training loss"), encoding="utf-8")
    return len(pts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = json.load(open(A / "splits/labels.json", encoding="utf-8"))
    series = fig_epochs(labels)
    for _, name, vals in series:
        print(f"fig1 {name}: " + ", ".join(f"{v:.3f}" for v in vals))
    for name, g, l in fig_gained_lost():
        print(f"fig2 {name}: +{g} −{l}")
    n, vmax = fig_confusion(labels)
    print(f"fig3: {n} genres involved in test errors, max cell {vmax}")
    print(f"fig4: {fig_loss()} logged steps")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
