"""Accuracy against cost in LLMRouterBench's performance-cost setting, from lrb_cost_compare.py's JSON.
usage: python lrb_cost_plot.py PREFIX [VIEW]      (reads PREFIX.json, writes PREFIX.png; VIEW default 'paper 5')"""
import sys, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = json.load(open(sys.argv[1] + '.json')); VIEW = sys.argv[2] if len(sys.argv) > 2 else 'paper 5'; V = D['views'][VIEW]; C = V['curves']
INK, INK2, GRID, AXIS, GRAY, LGRAY = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#8f8f8f', '#c9c9c9'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'           # categorical slots 1-3 of the reference palette (the all-pairs-safe set)
AG = sorted(n for n in C if n.startswith('r4a')); AV = sorted(n for n in C if n.startswith('avpro')); OTHER = [n for n in C if n not in AG + AV + ['logreg', 'best_single']]
bn = V['best_single']; ba, bc = V['singles'][bn]
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
for ax, (xl, yl, zoom) in zip(axs, [((0, 150), (40, 71.5), False), ((20, 142), (63.5, 70.6), True)]):
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('bottom', 'left'): ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, length=3, color=AXIS); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.axhline(ba, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1); ax.axvline(bc, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    for n in OTHER: ax.plot(C[n]['cost'], C[n]['acc'], color=LGRAY, lw=1.2, zorder=2)
    for n, ls in zip(AV, ['-', (0, (5, 2))]): ax.plot(C[n]['cost'], C[n]['acc'], color=ORANGE, lw=2, ls=ls, zorder=3)
    if 'logreg' in C: ax.plot(C['logreg']['cost'], C['logreg']['acc'], color=AQUA, lw=2, zorder=4)
    for n in AG: ax.plot(C[n]['cost'], C[n]['acc'], color=BLUE, lw=1.5, zorder=5)
    for m, (a, c) in V['singles'].items():
        ax.plot(c, a, marker='o', ls='', ms=7.5, mfc='white', mec=GRAY, mew=1.6, zorder=6)
        if m == bn: ax.annotate(f'{m}\n{a:.2f}% at ${c:.0f}', (c, a), xytext=(8, -26) if zoom else (-10, -30), textcoords='offset points', color=INK, fontsize=9, ha='left' if zoom else 'right')
    ax.set_xlabel('total cost of the routed test queries ($, mean per split)', color=INK2); ax.set_ylabel('AvgAcc (%)', color=INK2)
    ax.set_title('Zoom: the region at or above the best single model' if zoom else 'All configurations (alpha = 0 ... 1)', color=INK, fontsize=11.5, loc='left', pad=8, fontweight='bold')
    if zoom:
        ax.text(bc - 1.5, yl[0] + 0.12, 'cheaper than GPT-5 ←', color=INK2, fontsize=8.5, ha='right'); ax.text(xl[0] + 1, ba + 0.08, 'more accurate than GPT-5 ↑', color=INK2, fontsize=8.5)
        at = lambda n, x: min(zip(C[n]['cost'], C[n]['acc']), key=lambda q: abs(q[0] - x))        # direct labels with leaders, placed where no curve runs
        lead = dict(arrowstyle='-', color=INK2, lw=0.8, shrinkB=2)
        if 'logreg' in C: ax.annotate('logistic regression + knob', at('logreg', 112), xytext=(24, 70.1), color=INK, fontsize=9, va='center', arrowprops=lead)
        if AG: ax.annotate('agent-designed routers + knob (4)', at(AG[len(AG) // 2], 96), xytext=(24, 69.45), color=INK, fontsize=9, va='center', arrowprops=lead)
        for n in AV[:1]: ax.annotate('Avengers-Pro (their code)', at(n, 114), xytext=(101, 66.75), color=INK, fontsize=9, va='center', arrowprops=lead)
H = [Line2D([], [], color=BLUE, lw=1.5, label='agent-designed routers + cost knob (r4, 4 curves)'), Line2D([], [], color=AQUA, lw=2, label='logistic regression C=0.3 + the same knob')]
H += [Line2D([], [], color=ORANGE, lw=2, ls=ls, label=f"Avengers-Pro, their code (K={n[5:].split('t')[0]}, top_k {n.split('t')[1]})") for n, ls in zip(AV, ['-', (0, (5, 2))])]
H += [Line2D([], [], color=LGRAY, lw=1.2, label='other baselines + the same knob (' + ', '.join(OTHER) + ')'),
      Line2D([], [], marker='o', ls='', mfc='white', mec=GRAY, mew=1.6, ms=7.5, label='single models'), Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label='best single model (accuracy, cost)')]
fig.legend(handles=H, loc='lower center', ncol=3, frameon=False, fontsize=9, labelcolor=INK2, handletextpad=0.5, columnspacing=1.8)
fig.suptitle(f"LLMRouterBench performance-cost setting: 13 flagship models x 10 benchmarks, {VIEW} splits", x=0.012, ha='left', color=INK, fontsize=12.5, fontweight='bold')
fig.tight_layout(rect=(0, 0.11, 1, 0.96), w_pad=2); fig.savefig(sys.argv[1] + '.png', dpi=170, facecolor='white'); print('saved', sys.argv[1] + '.png')
