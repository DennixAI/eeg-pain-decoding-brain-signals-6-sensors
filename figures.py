"""Two figures for the README from results/*.json."""
import json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import model as m
HERE = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(HERE + '/results/munich.json')); V = json.load(open(HERE + '/results/development.json')); Q = json.load(open(HERE + '/results/posthoc.json'))
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False}); A, G = '#c92a14', '#8f7a75'


def rows(ax, items, xlabel):
    for i, (n, b, c) in enumerate(items[::-1]): ax.plot([b['lo'], b['hi']], [i, i], color=c, lw=3, solid_capstyle='round'); ax.plot(b['mean'], i, 'o', color=c, ms=8); ax.annotate(f"{b['mean']:.2f}", (b['hi'], i), xytext=(7, 0), textcoords='offset points', va='center')
    ax.set_yticks(range(len(items)), [n for n, _, _ in items[::-1]]); ax.axvline(0, color='k', lw=.8); ax.set_xlabel(xlabel); ax.margins(x=.12)


S = R['scores']; f, ax = plt.subplots(figsize=(8, 4.2))
rows(ax, [('Transformer, 6 sensors (main)', S['transformer'], A), ('Linear, 6 sensors', S['6 sensors'], A), ('Linear, labs not lined up in training', S['6 sensors, no timing'], A), ('Main, blinks also removed', S['beyond blinks'], A), ('Main, skin response also removed', S['beyond skin'], A), ('Skin response alone', S['skin alone'], G), ('EEG + skin (checked afterwards)', Q['EEG + skin 1-4 s'], G), ('Main, shuffled ratings', S['shuffled'], G)], 'Link with felt pain at equal laser strength')
ax.set_title(f"Munich test: {R['people']} people, {R['scored_pulses']:,} pulses", loc='left'); f.tight_layout(); f.savefig(HERE + '/results/fig1_munich.png', dpi=160)
N = json.load(open(HERE + '/results/skin.json')); f, axs = plt.subplots(1, 3, figsize=(11, 2.7), sharex=True, sharey=True)
for ax, (n, r) in zip(axs, (('Munich, 165 people\n(noticed here)', [Q['transformer, timing: own'], Q['skin 1-4 s'], Q['EEG + skin 1-4 s']]), ('New test, 48 people', [N['cue']['scores'][k] for k in ('EEG', 'skin', 'both')]), ('New back-up, 51 people', [N['alert']['scores'][k] for k in ('EEG', 'skin', 'both')]))):
    rows(ax, list(zip(('Six EEG sensors', 'Finger skin sensor', 'Both together'), r, (A, G, 'k'))), ''); ax.set_title(n, loc='left', fontsize=11); ax.set_ylim(-.6, 2.6)
axs[0].set_xlim(0, .52); f.supxlabel('Link with felt pain at equal laser strength', fontsize=11); f.tight_layout(); f.savefig(HERE + '/results/fig3_skin.png', dpi=160)
f, ax = plt.subplots(figsize=(8, 4.6)); names = list(m.SETS)
for i, n in enumerate(names[::-1]):
    a, b = V[n + ' | align']['r'], S[n]; ax.plot([a['mean'], b['mean']], [i, i], color='#ddd', lw=2, zorder=0)
    for q, c, l in ((a, G, 'training labs (unseen lab held out)'), (b, A, 'Munich')): ax.errorbar(q['mean'], i + (.14 if c == G else -.14), xerr=[[q['mean'] - q['lo']], [q['hi'] - q['mean']]], fmt='o', color=c, lw=2, label=l if i == 0 else None)
ax.set_yticks(range(len(names)), names[::-1]); ax.axvline(0, color='k', lw=.8); ax.set_xlabel('Link with felt pain at equal laser strength, linear model'); ax.set_title('Where the sensors sit matters more than how many', loc='left'); ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0, -.14), ncol=2); f.tight_layout(); f.savefig(HERE + '/results/fig2_sensors.png', dpi=160)
