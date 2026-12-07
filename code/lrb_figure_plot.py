"""Dot plot of lrb_figure.py's table next to the bars of the paper's "Performance metrics on LLMRouterBench" figure.
usage: python lrb_figure_plot.py PREFIX      (reads PREFIX.json, writes PREFIX.png)"""
import sys, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
T = {(r['router'], r['source'].startswith('paper')): r for r in json.load(open(sys.argv[1] + '.json'))}
INK, INK2, GRID, AXIS, GRAY, BLUE = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#8f8f8f', '#257de0'
ROWS = [('Reported in the paper', None, None), ('RouterDC†', 'RouterDC+', 'p'), ('GraphRouter†', 'GraphRouter+', 'p'), ('EmbedLLM†', 'EmbedLLM+', 'p'),
        ('MODEL-SAT†', 'MODEL-SAT+', 'p'), ('Avengers', 'Avengers', 'p'),
        ('Rerun here, same 5 splits', None, None), ('Avengers (their code)', 'avengers30', 'r'), ('KNN k=160', 'knn160', 'r'), ('Logistic regression', 'logreg1', 'r'),
        ('prev_agent (earlier search)', 'prev_agent', 'r'), ('Agent-designed routers', None, None), ('r4 agent0', 'r4a0', 'a'), ('r4 agent1', 'r4a1', 'a'), ('r4 agent2', 'r4a2', 'a'), ('r4 agent3', 'r4a3', 'a')]
PAN = [('AvgAcc', 'AvgAcc (%)', (69.9, 73.6), False), ('Gain@R', 'Gain@R (%)', (62.6, 70.4), False), ('Gain@B', 'Gain@B (%)', (3.3, 8.9), False),
       ('Gap@O', 'Gap@O (%), axis reversed', (24.1, 20.4), True)]
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, axs = plt.subplots(1, 4, figsize=(14, 5.4), sharey=True); n = len(ROWS)
for ax, (key, title, lim, rev) in zip(axs, PAN):
    ax.set_xlim(*lim); ax.set_ylim(n - 0.4, -1.3); ax.set_title(title, color=INK, fontsize=11.5, loc='left', pad=8, fontweight='bold')
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS); ax.tick_params(axis='x', colors=INK2, length=3, color=AXIS); ax.tick_params(axis='y', length=0)
    do = T[('Dataset Oracle', True)][key]; ax.axvline(do, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    span = abs(lim[1] - lim[0]); off = (-1 if rev else 1) * 0.022 * span
    ax.text(do - 0.6 * off, -0.8, 'Dataset Oracle ' + (f'{do:.2f}' if key == 'AvgAcc' else f'{do:.1f}'), color=INK2, fontsize=8.5, ha='right', va='center')
    for y, (lab, k, kind) in enumerate(ROWS):
        if k is None: continue
        ax.plot(lim, [y, y], color=GRID, lw=0.8, zorder=0); v = T[(k, kind == 'p')][key]
        if not min(lim) <= v <= max(lim):       # off the scale: arrow at the worse edge + the value
            ax.plot(lim[0] + 1.2 * off, y, marker='<', ms=7, mfc='white', mec=GRAY, mew=1.6, zorder=3)
            ax.text(lim[0] + 2.6 * off, y, f'{v:.2f}', color=INK2, fontsize=8.5, va='center', ha='left'); continue
        st = dict(p=dict(mfc='white', mec=GRAY, mew=1.6, ms=7.5), r=dict(mfc=GRAY, mec='white', mew=1.5, ms=9), a=dict(mfc=BLUE, mec='white', mew=1.5, ms=9))[kind]
        ax.plot(v, y, marker='o', zorder=3, **st)
        if kind == 'a' or k in ('Avengers', 'avengers30'): ax.text(v - off, y, f'{v:.2f}', color=INK, fontsize=8.5, va='center', ha='right')
    ax.set_xlabel('better →', loc='right', color=INK2, fontsize=8.5, labelpad=2)
axs[0].set_yticks(range(n)); axs[0].set_yticklabels([r[0] for r in ROWS])
for t, r in zip(axs[0].get_yticklabels(), ROWS): t.set_color(INK2 if r[1] is None else INK); t.set_fontsize(8.5 if r[1] is None else 10); t.set_fontweight('bold' if r[1] is None else 'normal')
H = [Line2D([], [], marker='o', ls='', mfc='white', mec=GRAY, mew=1.6, ms=7.5, label="read off the paper's figure († = peak score on the test set)"),
     Line2D([], [], marker='o', ls='', mfc=GRAY, mec='white', ms=9, label="rerun inside LLMRouterBench's pipeline"),
     Line2D([], [], marker='o', ls='', mfc=BLUE, mec='white', ms=9, label='agent-designed, same pipeline (mean of 3 router seeds)'),
     Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label='Dataset Oracle (paper)')]
fig.legend(handles=H, loc='lower center', ncol=4, frameon=False, fontsize=9, labelcolor=INK2, handletextpad=0.4, columnspacing=1.8)
fig.suptitle("LLMRouterBench, 20 small models x 15 benchmarks, the paper's five 70/30 splits", x=0.012, ha='left', color=INK, fontsize=12.5, fontweight='bold')
fig.tight_layout(rect=(0, 0.055, 1, 0.97), w_pad=1.2); fig.savefig(sys.argv[1] + '.png', dpi=170, facecolor='white'); print('saved', sys.argv[1] + '.png')
