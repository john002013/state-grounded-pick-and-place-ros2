"""Analysis of trials.csv: last row per trial, infra-flagged rows dropped.
Usage: python3 analyze.py trials.csv outdir"""
import csv, sys, collections
from math import sqrt, comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
last = {}
for r in rows:
    last[r["trial_id"]] = r            # last row per trial wins
valid = [r for r in last.values() if r["infra_flag"] != "1"]
pending = [t for t, r in last.items() if r["infra_flag"] == "1"]
COND = ("A", "B", "C")
NAME = {"A": "A  Open loop", "B": "B  Status only", "C": "C  Full evidence"}
COL = {"A": "#c0504d", "B": "#8c8c8c", "C": "#2a6f97"}

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))

def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

by = {c: [r for r in valid if r["condition"] == c] for c in COND}
lines = [f"trials in file: {len(rows)} rows, {len(last)} trial ids, {len(valid)} valid, pending/infra: {pending}", ""]
stats = {}
for c in COND:
    v = by[c]; n = len(v)
    s = sum(r["gt_success"] == "1" for r in v)
    claims = [r for r in v if r["claimed_done"] != ""]
    fs = sum(r["false_success"] == "1" for r in v)
    ff = sum(r["false_failure"] == "1" for r in v)
    rec = [r for r in v if int(r["n_recovery_calls"] or 0) > 0]
    ry = sum(r["gt_success"] == "1" for r in rec)
    mf = sum(int(r["n_motion_failed"] or 0) > 0 for r in v)
    dur = sorted(float(r["duration_s"]) for r in v)
    med = dur[len(dur) // 2] if len(dur) % 2 else (dur[len(dur)//2 - 1] + dur[len(dur)//2]) / 2
    tc = sorted(int(r["n_tool_calls"]) for r in v)
    stats[c] = dict(n=n, s=s, nc=len(claims), fs=fs, ff=ff, rec_n=len(rec), rec_s=ry, mf=mf, med=med, tc=tc[len(tc)//2])
    lo, hi = wilson(s, n); flo, fhi = wilson(fs, len(claims))
    lines.append(f"{NAME[c]}: success {s}/{n} [{lo:.2f},{hi:.2f}] | claims {len(claims)} | false success {fs}/{len(claims)} [{flo:.2f},{fhi:.2f}]"
                 f" | false failure {ff} | recovery yield {ry}/{len(rec)} | trials with motion_failed {mf}/{n} | median agent time {med:.0f}s | median tool calls {tc[len(tc)//2]}")
lines.append("")

key = lambda r: (r["scene"], r["color"], r["rep"])
res = {(key(r), r["condition"]): r["gt_success"] for r in valid}
scenes = sorted({key(r) for r in valid})
for a, b in (("C", "B"), ("C", "A"), ("A", "B")):
    both = [s for s in scenes if (s, a) in res and (s, b) in res]
    w = sum(res[(s, a)] == "1" and res[(s, b)] == "0" for s in both)
    l = sum(res[(s, a)] == "0" and res[(s, b)] == "1" for s in both)
    lines.append(f"McNemar exact {a} vs {b}: {len(both)} paired scenes, {a} only {w}, {b} only {l}, p = {mcnemar_exact(w, l):.3f}")
lines.append("")
causes = {c: collections.Counter() for c in COND}
for r in valid:
    for x in filter(None, r["failure_causes"].split(";")):
        causes[r["condition"]][x] += 1
for c in COND: lines.append(f"controller causes {c}: {dict(causes[c])}")
no_claim = [r["trial_id"] for r in valid if r["claimed_done"] == ""]
lines.append(f"no recorded claim: {no_claim}")
open(f"{out}/results_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

# Fig 1: outcomes with Wilson intervals
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
for i, (key_, num, den, title) in enumerate((("s", "s", "n", "Task success (ground truth)"),
                                             ("fs", "fs", "nc", "False-success rate (claimed DONE, box not in bucket)"))):
    for j, c in enumerate(COND):
        k, n = stats[c][num], stats[c][den]
        lo, hi = wilson(k, n); p = k / n if n else 0
        ax[i].bar(j, p, color=COL[c], width=0.6)
        ax[i].errorbar(j, p, yerr=[[p - lo], [hi - p]], color="black", capsize=3, lw=1)
        ax[i].text(j, min(hi + 0.04, 1.02), f"{k}/{n}", ha="center", va="bottom")
    ax[i].set_xticks(range(3)); ax[i].set_xticklabels(["A", "B", "C"])
    ax[i].set_ylim(0, 1.15); ax[i].set_title(title, fontsize=8)
ax[0].set_ylabel("rate (95% Wilson interval)")
fig.tight_layout(); fig.savefig(f"{out}/fig_outcomes.pdf"); plt.close(fig)

# Fig 2: per-scene paired outcomes
labels = [f"{s[1]}-{s[0][:3]}-{s[2]}" for s in scenes]
fig, ax = plt.subplots(figsize=(3.4, 0.28 * len(scenes) + 0.9))
for i, s in enumerate(scenes):
    for j, c in enumerate(COND):
        r = next((x for x in valid if key(x) == s and x["condition"] == c), None)
        if r is None: color = "white"; txt = ""
        elif r["gt_success"] == "1": color = "#2a9d8f"; txt = "ok"
        elif r["false_success"] == "1": color = "#c0504d"; txt = "false"
        elif r["claimed_done"] == "": color = "#d9a441"; txt = "none"
        else: color = "#bdbdbd"; txt = "fail"
        ax.add_patch(plt.Rectangle((j, i), 0.94, 0.9, color=color))
        ax.text(j + 0.47, i + 0.45, txt, ha="center", va="center", fontsize=6.5, color="white" if color in ("#2a9d8f", "#c0504d") else "black")
ax.set_xlim(0, 3); ax.set_ylim(0, len(scenes)); ax.invert_yaxis()
ax.set_xticks([0.47, 1.47, 2.47]); ax.set_xticklabels(["A", "B", "C"]); ax.xaxis.tick_top()
ax.set_yticks([i + 0.45 for i in range(len(scenes))]); ax.set_yticklabels(labels, fontsize=6.5)
for s in ("left", "bottom", "top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
fig.text(0.01, 0.005, "ok = box in bucket;  false = claimed DONE, box not in bucket;\nfail = honest failure;  none = no FINAL line", fontsize=5.5, va="bottom")
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(f"{out}/fig_paired.pdf"); plt.close(fig)

# Fig 3: controller causes of failed results
allc = [x for x, _ in collections.Counter(sum((list(causes[c].elements()) for c in COND), [])).most_common()]
pal = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#8ab17d", "#6d597a"]
fig, ax = plt.subplots(figsize=(3.4, 2.4))
bottom = [0] * 3
for k, cause in enumerate(allc):
    vals = [causes[c][cause] for c in COND]
    ax.bar(range(3), vals, bottom=bottom, label=cause, color=pal[k % len(pal)], width=0.6)
    bottom = [b + v for b, v in zip(bottom, vals)]
ax.set_xticks(range(3)); ax.set_xticklabels(["A", "B", "C"]); ax.set_ylabel("failed results (controller cause)")
ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left")
fig.tight_layout(); fig.savefig(f"{out}/fig_causes.pdf"); plt.close(fig)

# Fig 4: agent time per trial
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for j, c in enumerate(COND):
    d = [float(r["duration_s"]) for r in by[c]]
    ax.scatter([j + (i % 5 - 2) * 0.06 for i in range(len(d))], d, color=COL[c], s=14, zorder=3)
    ax.hlines(stats[c]["med"], j - 0.3, j + 0.3, color="black", lw=1.2)
ax.set_xticks(range(3)); ax.set_xticklabels(["A", "B", "C"]); ax.set_ylabel("agent time per trial (s)")
fig.tight_layout(); fig.savefig(f"{out}/fig_cost.pdf"); plt.close(fig)
