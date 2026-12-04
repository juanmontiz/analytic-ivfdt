"""Supplementary Figure 7: influence and susceptibility, decoding of conditions, and perturbability.

  a    influence |P^gen| vs susceptibility |S^gen|, network medians per condition
       (HCP circles, W/N3 squares)
  b    decoding of the eight HCP conditions (held-out subjects)
  c    decoding of W vs N3 (repeated cross-validation)
  d    perturbability D_tot: analytic (generalised) vs Deco et al. (2023) / beta, HCP
  e    relative deviation between the two constructions, global D_tot and node P_j

Data (already computed):
  {HCP,WS} 08_influence_susceptibility/output/*/IVFDT_*_influence_susceptibility_report.md
  {HCP,WS} 09_classification/output/*/classification_results.npz
  HCP 11_complementary_nonequilibrium_metrics/perturbability_vs_deco/output/perturbability_vs_deco_pooled.npz
Usage: python3 make_figSM7.py [out_stem]  -> Figure_SM_7_A4.{pdf,svg,png}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm_style import (COLORS, HCP_DIR, HCP_SHORT, HCP_TASKS, WS_DIR, WS_STATES,  # noqa: E402
                      MMFigure, despine, plt)

HERE = Path(__file__).resolve().parent
NETS = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
NET_NAMES = ['Visual', 'Somatomotor', 'Dorsal attention', 'Ventral attention', 'Limbic',
             'Control', 'Default mode']
NET_COL = dict(zip(NETS, plt.get_cmap('tab10')([0, 1, 2, 3, 4, 6, 9])))
EPS = np.finfo(float).eps
C_D, C_P = COLORS['SOCIAL'], COLORS['LANGUAGE']        # dark / light red (HCP palette)
FIG_H = 124.0
X0, U, GAP = 17.0, 14.2, 13.0
XW = X0 + 8 * U + GAP
ROW1, ROW2 = 8.0, 72.0


def report_table(path, title):
    txt = path.read_text().splitlines()
    k = next(i for i, l in enumerate(txt) if title in l) + 1
    while not txt[k].startswith('|'):
        k += 1
    rows = []
    while k < len(txt) and txt[k].startswith('|'):        # this table only
        if not txt[k].startswith('|:'):
            rows.append(txt[k])
        k += 1
    hdr = [h.strip() for h in rows[0].strip('|').split('|')]
    assert hdr[1:] == NETS, hdr
    data = {r.strip('|').split('|')[0].strip(): [float(x) for x in r.strip('|').split('|')[1:]]
            for r in rows[1:]}
    return pd.DataFrame(data, index=NETS).T


def load():
    d = {}
    rep = [HCP_DIR / '08_influence_susceptibility/output/Ceff1_Tau3_subject/IVFDT_HCP_influence_susceptibility_report.md',
           WS_DIR / '08_influence_susceptibility/output/Ceff1_Tau1_subject/IVFDT_WakeSleep_influence_susceptibility_report.md']
    d['P'] = pd.concat([report_table(p, 'median |P_gen|') for p in rep])
    d['S'] = pd.concat([report_table(p, 'median |S_gen|') for p in rep])
    h = np.load(HCP_DIR / '09_classification/output/Ceff1_Tau3_subject_var/classification_results.npz')
    tasks = list(h['tasks'])
    cm = pd.crosstab(pd.Categorical(h['y_test'], tasks), pd.Categorical(h['y_pred'], tasks),
                     dropna=False).to_numpy().astype(float)
    order = [tasks.index(t) for t in HCP_TASKS]
    d['cm_hcp'] = (cm / cm.sum(1, keepdims=True))[np.ix_(order, order)]
    d['acc_hcp'] = float(h['accuracy'])
    d['n_test'] = len(h['test_subjects'])
    w = np.load(WS_DIR / '09_classification/output/Ceff1_Tau1_subject_var/classification_results.npz')
    assert list(w['tasks']) == WS_STATES
    cw = w['cm_counts'].astype(float)
    d['cm_ws'] = cw / cw.sum(1, keepdims=True)
    d['acc_ws'], d['acc_ws_sd'], d['perm_p'] = float(w['cv_acc']), float(w['cv_acc_sd']), float(w['perm_p'])
    p = np.load(HCP_DIR / '11_complementary_nonequilibrium_metrics/perturbability_vs_deco/output/'
                'perturbability_vs_deco_pooled.npz')
    for a, b, k in [('D_gen', 'D_deco_over_beta', 'D'), ('P_gen', 'P_deco_over_beta', 'P')]:
        x, y = p[a], p[b]
        ok = np.isfinite(x) & np.isfinite(y)
        d[k + '_gen'], d[k + '_deco'] = x[ok], y[ok]
        d[k + '_rel'] = np.abs(x[ok] - y[ok]) / np.abs(y[ok])
    d['D_task'] = p['task']
    return d


def conf(ax, cm, labels, fs):
    ax.imshow(cm, cmap='Blues', vmin=0, vmax=1, interpolation='none')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = 100 * cm[i, j]
            if v >= 0.5:
                ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=fs,
                        color='white' if v > 55 else 'black')
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right', rotation_mode='anchor')
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)


def main(out_stem=None):
    d = load()
    F = MMFigure(FIG_H)
    F.text(X0, 0.5, 'HCP (968 subjects)', fontsize=6.5, fontweight='bold')
    F.text(XW, 0.5, 'Wake/sleep (15 + 15)', fontsize=6.5, fontweight='bold')
    S = 42.0

    # a influence vs susceptibility
    ax = F.axes(X0, ROW1, S, S)
    lim = (0.0, 0.14)
    ax.plot(lim, lim, color='0.6', lw=0.4, zorder=0)
    for c in d['P'].index:
        ws = c in WS_STATES
        for n in NETS:
            ax.scatter(d['P'].loc[c, n], d['S'].loc[c, n], s=9 if ws else 7,
                       marker='s' if ws else 'o', color=NET_COL[n],
                       edgecolor='black' if ws else 'none', lw=0.3, zorder=3 if ws else 2)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xticks([0, 0.05, 0.1])
    ax.set_yticks([0, 0.05, 0.1])
    ax.set_xlabel('influence |P$^{gen}$|', labelpad=1)
    ax.set_ylabel('susceptibility |S$^{gen}$|', labelpad=1)
    despine(ax)
    F.letter(1.0, ROW1 - 2, 'a')
    lax = F.axes(X0 + S + 2, ROW1 + 2, 22, S - 4)
    lax.axis('off')
    h = [plt.Line2D([], [], ls='', marker='o', mfc=NET_COL[n], mec='none', ms=3) for n in NETS]
    h += [plt.Line2D([], [], ls='', marker='o', mfc='0.6', mec='none', ms=3),
          plt.Line2D([], [], ls='', marker='s', mfc='0.6', mec='black', mew=0.3, ms=3)]
    lax.legend(h, NET_NAMES + ['HCP', 'W, N3'], loc='upper left', ncol=1, handlelength=0.8,
               handletextpad=0.4, labelspacing=0.5, borderaxespad=0)

    # b decoding HCP
    xb = X0 + S + 32
    ax = F.axes(xb, ROW1, S + 4, S + 4)
    conf(ax, d['cm_hcp'], [HCP_SHORT[t] for t in HCP_TASKS], 4.5)
    ax.set_xlabel('predicted', labelpad=1)
    ax.set_ylabel('true', labelpad=1)
    ax.set_title(f'accuracy {d["acc_hcp"]:.2f} (chance 0.13)', fontsize=5.5, pad=2)
    F.letter(xb - 12, ROW1 - 2, 'b')

    # c decoding W/N3
    ww = 2 * U
    ax = F.axes(XW + 3, ROW1, ww - 3, ww - 3)
    conf(ax, d['cm_ws'], WS_STATES, 5.5)
    ax.set_xlabel('predicted', labelpad=1)
    ax.set_title(f'accuracy {d["acc_ws"]:.2f} ± {d["acc_ws_sd"]:.2f}', fontsize=5.5, pad=2)
    F.letter(XW - 9, ROW1 - 2, 'c')

    # d D_tot identity, coloured by condition
    ax = F.axes(X0, ROW2, S - 6, S - 6)
    ax.plot([0, 1.1], [0, 1.1], color='0.6', lw=0.4, zorder=0)
    col = np.array([COLORS[t] for t in d['D_task']])
    order = np.random.default_rng(0).permutation(len(col))     # no condition hidden behind another
    ax.scatter(d['D_deco'][order], d['D_gen'][order], s=2.5, c=col[order], lw=0, rasterized=True)
    ax.text(0.04, 0.96, f'{len(d["D_gen"]):,} fits\n(8 conditions)', transform=ax.transAxes,
            ha='left', va='top', fontsize=5)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('D$_{tot}$, perturbation-based (/β)', labelpad=1)
    ax.set_ylabel('D$_{tot}$, analytic', labelpad=1)
    despine(ax)
    F.letter(1.0, ROW2 - 2, 'd')
    lax = F.axes(X0, ROW2 + S - 6 + 9, S + 4, 6)
    lax.axis('off')
    lax.legend([plt.Line2D([], [], ls='', marker='o', mfc=COLORS[t], mec='none', ms=3)
                for t in HCP_TASKS], [HCP_SHORT[t] for t in HCP_TASKS], loc='upper left',
               ncol=4, handlelength=0.8, handletextpad=0.3, columnspacing=1.0, borderaxespad=0)

    # e relative deviation: exact matches as a separate bar, the rest on a log scale
    xe = X0 + S + 20
    ax = F.axes(xe, ROW2, 56, S - 6)
    bins = np.arange(-16.4, -14.59, 0.2)
    for key, lab, col, off in [('D', f'D$_{{tot}}$ (n = {len(d["D_rel"]):,})', C_D, -0.12),
                               ('P', f'P$_j$ (n = {len(d["P_rel"]):,})', C_P, 0.12)]:
        r = d[key + '_rel']
        zero = r == 0
        ax.bar(-17.2 + off, zero.mean(), width=0.22, color=col, lw=0)
        x = np.log10(r[~zero])
        ax.hist(x, bins=bins, weights=np.full(x.size, 1.0 / r.size), color=col, alpha=0.85,
                label=lab, histtype='stepfilled' if key == 'P' else 'step', lw=0.9)
    ax.axvline(np.log10(EPS), color='black', lw=0.6, ls=(0, (2, 1.2)))
    ax.text(np.log10(EPS) - 0.06, 0.97, 'machine\nprecision', transform=ax.get_xaxis_transform(),
            fontsize=5, va='top', ha='right')
    ax.axvline(-16.7, color='0.85', lw=3.0)                       # axis break
    ax.set_xticks([-17.2, -16, -15], ['identical', '10$^{-16}$', '10$^{-15}$'])
    ax.set_xlim(-17.6, -14.5)
    ax.set_xlabel('relative difference', labelpad=1)
    ax.set_ylabel('fraction', labelpad=1)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=C_D, lw=0), plt.Rectangle((0, 0), 1, 1, fc=C_P, lw=0)],
              [f'D$_{{tot}}$ (n = {len(d["D_rel"]):,})', f'P$_j$ (n = {len(d["P_rel"]):,})'],
              loc='center right', bbox_to_anchor=(1.0, 0.62), handlelength=1.2, borderaxespad=0.2)
    despine(ax)
    F.letter(xe - 11, ROW2 - 2, 'e')

    out = Path(out_stem) if out_stem else HERE / 'Figure_SM_7_A4'
    F.save(out)
    print('saved', out)
    print('corr P,S HCP %.3f; W/N3 %.3f' % (
        np.corrcoef(d['P'].loc[HCP_TASKS].to_numpy().ravel(), d['S'].loc[HCP_TASKS].to_numpy().ravel())[0, 1],
        np.corrcoef(d['P'].loc[WS_STATES].to_numpy().ravel(), d['S'].loc[WS_STATES].to_numpy().ravel())[0, 1]))
    print('acc hcp', d['acc_hcp'], 'n_test', d['n_test'], 'diag', np.round(np.diag(d['cm_hcp']), 3))
    print('acc ws', d['acc_ws'], d['acc_ws_sd'], 'perm p', d['perm_p'])
    for k in 'DP':
        print(k, 'n', len(d[k + '_rel']), 'max rel %.1e' % d[k + '_rel'].max(),
              'frac zero %.3f' % np.mean(d[k + '_rel'] == 0))


if __name__ == '__main__':
    main(*sys.argv[1:])
