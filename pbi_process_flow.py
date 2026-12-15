# Power BI Python visual: process flow (directly-follows graph)
# Drag these fields into Values: from_activity, to_activity, count, median_wait_hours
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize

try:
    df = dataset.copy()            # provided by Power BI
except NameError:                  # local test
    import pandas as pd
    df = pd.read_csv("transitions.csv")

df = df.groupby(["from_activity", "to_activity"], as_index=False).agg(
    count=("count", "sum"), median_wait_hours=("median_wait_hours", "median"))
TOP_EDGES = 13
df = df.nlargest(TOP_EDGES, "count")

POS = {
    "PR opened": (0, 0),
    "Review requested": (1.5, 1.6),
    "Marked ready for review": (1.5, -1.6),
    "Review: commented": (3.2, 0.7),
    "Review: changes requested": (3.2, -0.9),
    "Review: approved": (4.9, 1.1),
    "Merged": (6.6, 0.8),
    "Closed": (6.6, -1.2),
    "Reopened": (4.9, -2.3),
}
acts = set(df.from_activity) | set(df.to_activity)
for i, a in enumerate(sorted(acts - set(POS))):
    POS[a] = (3.2, 2.4 + i)

NAVY, GREY = "#0B3C5D", "#5B6B79"
cmap = LinearSegmentedColormap.from_list("wait", ["#A9C7DA", "#F2A541", "#C8553D"])
norm = Normalize(0, np.log1p(df.median_wait_hours.max()))
fig, ax = plt.subplots(figsize=(13, 6.2))
fig.patch.set_facecolor("white")
ax.set_xlim(-0.9, 7.6); ax.set_ylim(-3.1, 3.3); ax.axis("off")

W, H = 1.35, 0.42
cmax = df["count"].max()
loops = {}
for _, r in df.iterrows():
    a, b = POS[r.from_activity], POS[r.to_activity]
    lw = 0.8 + 4.2 * np.sqrt(r["count"] / cmax)
    col = cmap(norm(np.log1p(r.median_wait_hours)))
    if a == b:   # self loop: shown as a badge under the node
        loops[r.from_activity] = (int(r['count']), r.median_wait_hours)
        continue
    dx = b[0] - a[0]
    sa = (a[0] + np.sign(dx) * W/2 * (abs(dx) > 0.01), a[1])
    sb = (b[0] - np.sign(dx) * W/2 * (abs(dx) > 0.01), b[1])
    rad = 0.18 if (r.to_activity, r.from_activity) not in set(zip(df.from_activity, df.to_activity)) else 0.35
    arrow = FancyArrowPatch(sa, sb, connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>", mutation_scale=12, lw=lw, color=col, zorder=1, shrinkA=2, shrinkB=2)
    lx, ly = (sa[0]+sb[0])/2, (sa[1]+sb[1])/2 + rad*0.9*(sb[0]-sa[0])*0.0 + 0.12
    ax.add_patch(arrow)
    ax.text(lx, ly, f"{int(r['count']):,}", fontsize=8, color=GREY, ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=3)

tot = df.groupby("to_activity")["count"].sum()
for name, (x, y) in POS.items():
    if name not in acts: continue
    fc = NAVY if name in ("PR opened",) else ("#2E8B7A" if name == "Merged" else ("#C8553D" if name == "Closed" else "#FFFFFF"))
    tc = "white" if fc != "#FFFFFF" else NAVY
    ax.add_patch(FancyBboxPatch((x-W/2, y-H/2), W, H, boxstyle="round,pad=0.02,rounding_size=0.1",
                 fc=fc, ec=NAVY, lw=1.4, zorder=4))
    ax.text(x, y, name.replace("Review: ", "Review:\n") if len(name) > 18 else name,
            ha="center", va="center", fontsize=8.5, color=tc, fontweight="bold", zorder=5, linespacing=0.95)
    if name in loops:
        ax.text(x, y-H/2-0.12, f"\u21bb {loops[name][0]:,} repeats", ha="center", va="top", fontsize=8, color=GREY, zorder=5)

ax.text(-0.9, 3.25, "Process flow: how pandas PRs move between steps", fontsize=13,
        color=NAVY, fontweight="bold", va="top")
ax.text(-0.9, 2.9, f"Top {TOP_EDGES} transitions. Line width = number of PRs, colour = median wait (blue fast, red slow).",
        fontsize=9, color=GREY, va="top")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cb = fig.colorbar(sm, ax=ax, fraction=0.018, pad=0.01)
ticks = [0.01, 1, 24, 168]
cb.set_ticks([np.log1p(t) for t in ticks]); cb.set_ticklabels(["1 min", "1 h", "1 d", "1 wk"])
cb.ax.tick_params(labelsize=8); cb.set_label("median wait", fontsize=8, color=GREY)
cb.outline.set_visible(False)
plt.tight_layout()
try:
    plt.savefig("flow_test.png", dpi=110) if "dataset" not in globals() else plt.show()
except Exception:
    plt.show()
