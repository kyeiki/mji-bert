"""Analisis uji ketahanan batas epoch (paket R): batas 16 vs batas 8 epoch.

Membaca dua folder hasil tanpa mengubah isinya: ``--base`` (hasil utama, batas 8 epoch) dan
``--ep16`` (paket R, batas 16 epoch; 25 run: teacher, s6_kd, s6_van, lite_kd, lite_van x seed 42-46).
Catatan: jadwal laju belajar meluruh linear sampai nol di akhir batas (warm-up 10%), sehingga run
batas 16 bukan perpanjangan run batas 8, melainkan pelatihan ulang dengan anggaran dua kali lipat.

Yang dikerjakan:
1. Per run: epoch terpakai, epoch terbaik, batas tercapai atau tidak, Macro-F1 validasi/test pada
   kedua batas, dan selisihnya.
2. Per keluarga: mean +- SD kedua batas, selisih berpasangan antar seed (t, Wilcoxon, CI 95%, Holm).
3. Kontras naskah (KD vs hard labels, student vs teacher) pada batas 16 dibandingkan batas 8.
4. Figur PNG 300 dpi: garis per seed dari batas 8 ke batas 16.

Pemakaian (dari akar repo):
    python -I analysis/ep16_analysis.py --base revision_v2 --ep16 revision_v2_ep16 --out analysis/out_ep16
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CAPS = {'base': 8, 'ep16': 16}
SEEDS = [42, 43, 44, 45, 46]
# (keluarga run, label naskah, judul pendek untuk figur)
KINDS = [
    ('teacher', 'Teacher: IndoBERT-base (12 layers)', 'Teacher'),
    ('s6_kd', 'Student 6-layer, teacher init., KD', '6-layer KD'),
    ('s6_van', 'Student 6-layer, teacher init., hard labels only', '6-layer hard labels'),
    ('lite_kd', 'Student ultra-light, KD', 'Ultra-light KD'),
    ('lite_van', 'Student ultra-light, hard labels only', 'Ultra-light hard labels'),
]
CONTRASTS = [
    ('s6_kd', 's6_van', 'KD vs hard labels, 6-layer, teacher init.'),
    ('lite_kd', 'lite_van', 'KD vs hard labels, ultra-light'),
    ('s6_kd', 'teacher', '6-layer KD vs teacher'),
    ('s6_van', 'teacher', '6-layer hard labels vs teacher'),
    ('lite_kd', 'teacher', 'ultra-light KD vs teacher'),
    ('lite_van', 'teacher', 'ultra-light hard labels vs teacher'),
    ('lite_kd', 's6_kd', 'ultra-light KD vs 6-layer KD'),
]
MEASURES = ('val_macro_f1', 'test_macro_f1', 'test_macro_f1_fixed05', 'test_hamming', 'train_macro_f1')

_log = []


def say(*parts):
    line = ' '.join(str(p) for p in parts)
    print(line)
    _log.append(line)


sys.stdout.reconfigure(encoding='utf-8')   # konsol Windows memakai cp1252; log memakai '±' dan 'Δ'


def fmt(mean, sd=None, nd=3):
    if sd is None or pd.isna(sd):
        return '%.*f' % (nd, mean)
    return '%.*f ± %.*f' % (nd, mean, nd, sd)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(x, y):
    """Selisih berpasangan antar seed untuk x - y: mean, CI 95% (t), p t berpasangan, p Wilcoxon."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    n = len(d)
    sd = d.std(ddof=1)
    if sd > 0:
        t, p_t = stats.ttest_rel(x, y)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    else:
        t, p_t, half = 0.0, 1.0, 0.0
    p_w = float(stats.wilcoxon(x, y).pvalue) if (d != 0).any() else 1.0
    return {'n': n, 'diff': d.mean(), 'ci95_lo': d.mean() - half, 'ci95_hi': d.mean() + half,
            'p_ttest': float(p_t), 'p_wilcoxon': p_w,
            'wins_a': int((d > 0).sum()), 'wins_b': int((d < 0).sum()), 'ties': int((d == 0).sum())}


def facts(m, cap):
    """Ringkasan satu metrics.json; ``cap_hit`` = early stopping tidak terpicu sebelum batas."""
    h = m['history']
    v = np.array([e['val_macro_f1'] for e in h])
    return {'epochs_run': len(h), 'cap_hit': int(len(h) >= cap), 'best_epoch': int(v.argmax()) + 1,
            'val_macro_f1': m['val']['macro_f1'], 'test_macro_f1': m['test']['macro_f1'],
            'test_macro_f1_fixed05': m['test_fixed05']['macro_f1'], 'test_hamming': m['test']['hamming'],
            'train_macro_f1': m['train']['macro_f1'], 'sec_total': m['seconds_total'],
            'int8_test_macro_f1': (m.get('int8') or {}).get('test', {}).get('macro_f1', np.nan)}


def load_runs(base, ep16):
    rows, missing = [], []
    for kind, _, _ in KINDS:
        for sd in SEEDS:
            name = '%s_sd%d' % (kind, sd)
            path = {'base': os.path.join(base, 'runs', name, 'metrics.json'),
                    'ep16': os.path.join(ep16, 'runs', name, 'metrics.json')}
            if not all(os.path.exists(p) for p in path.values()):
                missing.append(name)
                continue
            m = {}
            for s in CAPS:
                with open(path[s], encoding='utf-8') as f:
                    m[s] = json.load(f)
            # kedua run harus sebanding: run penuh, split/hyperparameter sama, batas epoch sesuai
            problems = []
            for key in ('kind', 'seed', 'split_hash', 'n_train', 'distilled', 'lr', 'alpha', 'temperature'):
                if m['base'].get(key) != m['ep16'].get(key):
                    problems.append('%s: %r vs %r' % (key, m['base'].get(key), m['ep16'].get(key)))
            for s in CAPS:
                if m[s].get('smoke') or m[s].get('dev_tiny'):
                    problems.append('%s bukan run penuh' % s)
            if m['ep16'].get('max_epochs') != CAPS['ep16']:
                problems.append('max_epochs ep16 = %r' % m['ep16'].get('max_epochs'))
            if len(m['base']['history']) > CAPS['base']:
                problems.append('run basis melebihi %d epoch' % CAPS['base'])
            if problems:
                raise SystemExit('%s tidak sebanding: %s' % (name, '; '.join(problems)))
            row = {'kind': kind, 'seed': sd}
            for s in CAPS:
                for k, v in facts(m[s], CAPS[s]).items():
                    row['%s_%s' % (s, k)] = v
            for k in MEASURES + ('sec_total',):
                row['d_' + k] = row['ep16_' + k] - row['base_' + k]
            rows.append(row)
    return pd.DataFrame(rows), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='revision_v2')
    ap.add_argument('--ep16', default='revision_v2_ep16')
    ap.add_argument('--out', default='analysis/out_ep16')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    say('== Uji ketahanan batas epoch: %d (base %s) vs %d (ep16 %s)' % (CAPS['base'], args.base, CAPS['ep16'], args.ep16))
    say('Jadwal laju belajar meluruh linear sampai nol di akhir batas: run ep16 adalah pelatihan ulang '
        'dengan anggaran dua kali lipat, bukan perpanjangan run base.')

    R, missing = load_runs(args.base, args.ep16)
    if missing:
        say('TIDAK ADA / tidak lengkap (%d run): %s' % (len(missing), ', '.join(missing)))
    if R.empty:
        raise SystemExit('tidak ada pasangan run yang lengkap')
    R.round(6).to_csv(os.path.join(args.out, 'ep16_runs.csv'), index=False)
    say('Pasangan run lengkap: %d dari %d' % (len(R), len(KINDS) * len(SEEDS)))

    # ---------- 1. Per keluarga ----------
    say('')
    say('== 1. Per keluarga run (n = jumlah seed berpasangan)')
    S = []
    for kind, label, _ in KINDS:
        g = R[R['kind'] == kind]
        if g.empty:
            continue
        row = {'kind': kind, 'label': label, 'n_seeds': len(g)}
        for k in ('test_macro_f1', 'val_macro_f1'):
            p = paired(g['ep16_' + k].to_numpy(), g['base_' + k].to_numpy())
            row.update({'base_%s_mean' % k: g['base_' + k].mean(), 'base_%s_sd' % k: g['base_' + k].std(ddof=1),
                        'ep16_%s_mean' % k: g['ep16_' + k].mean(), 'ep16_%s_sd' % k: g['ep16_' + k].std(ddof=1)})
            row.update({'d_%s_%s' % (k, key): val for key, val in p.items() if key != 'n'})
        row.update({
            'base_cap_hit': int(g['base_cap_hit'].sum()), 'ep16_cap_hit': int(g['ep16_cap_hit'].sum()),
            'ep16_best_after_8': int((g['ep16_best_epoch'] > CAPS['base']).sum()),
            'ep16_epochs_median': g['ep16_epochs_run'].median(), 'ep16_epochs_min': g['ep16_epochs_run'].min(),
            'ep16_epochs_max': g['ep16_epochs_run'].max(),
            'base_sec_mean': g['base_sec_total'].mean(), 'ep16_sec_mean': g['ep16_sec_total'].mean(),
            'ep16_int8_test_mean': g['ep16_int8_test_macro_f1'].mean(),
        })
        S.append(row)
    S = pd.DataFrame(S)
    S['d_test_macro_f1_p_holm'] = holm(S['d_test_macro_f1_p_ttest'])
    S.round(6).to_csv(os.path.join(args.out, 'ep16_summary.csv'), index=False)

    say('%-28s %2s %15s %15s %22s %7s %5s %5s %6s %s' % (
        'keluarga', 'n', 'batas 8', 'batas 16', 'Δ test [CI 95%]', 'p', 'cap8', 'cap16', '>8', 'epoch 16'))
    for _, r in S.iterrows():
        say('%-28s %2d %15s %15s %+7.4f [%+.4f,%+.4f] %7.3f %5d %5d %6d %d (%d-%d)' % (
            r['kind'], r['n_seeds'], fmt(r['base_test_macro_f1_mean'], r['base_test_macro_f1_sd']),
            fmt(r['ep16_test_macro_f1_mean'], r['ep16_test_macro_f1_sd']),
            r['d_test_macro_f1_diff'], r['d_test_macro_f1_ci95_lo'], r['d_test_macro_f1_ci95_hi'],
            r['d_test_macro_f1_p_ttest'], r['base_cap_hit'], r['ep16_cap_hit'], r['ep16_best_after_8'],
            r['ep16_epochs_median'], r['ep16_epochs_min'], r['ep16_epochs_max']))
        say('%-28s    val: %s -> %s (Δ %+.4f, p = %.3f); seed lebih baik/lebih buruk/sama: %d/%d/%d; '
            'Holm p = %.3f; INT8 test %s; detik/run %.0f -> %.0f' % (
                '', fmt(r['base_val_macro_f1_mean'], r['base_val_macro_f1_sd']),
                fmt(r['ep16_val_macro_f1_mean'], r['ep16_val_macro_f1_sd']), r['d_val_macro_f1_diff'],
                r['d_val_macro_f1_p_ttest'], r['d_test_macro_f1_wins_a'], r['d_test_macro_f1_wins_b'],
                r['d_test_macro_f1_ties'], r['d_test_macro_f1_p_holm'],
                fmt(r['ep16_int8_test_mean']) if pd.notna(r['ep16_int8_test_mean']) else 'tidak ada',
                r['base_sec_mean'], r['ep16_sec_mean']))
    say('Kolom: cap8/cap16 = jumlah run yang mencapai batas (early stopping tidak terpicu); '
        '>8 = jumlah run ep16 yang checkpoint terbaiknya di atas epoch 8.')

    # ---------- 2. Kontras naskah ----------
    say('')
    say('== 2. Kontras pada test Macro-F1, berpasangan antar seed')
    C = []
    for a, b, label in CONTRASTS:
        ga = R[R['kind'] == a].set_index('seed').sort_index()
        gb = R[R['kind'] == b].set_index('seed').sort_index()
        seeds = ga.index.intersection(gb.index)
        x = {s: ga.loc[seeds, s + '_test_macro_f1'].to_numpy() for s in CAPS}
        y = {s: gb.loc[seeds, s + '_test_macro_f1'].to_numpy() for s in CAPS}
        p8, p16 = paired(x['base'], y['base']), paired(x['ep16'], y['ep16'])
        dd = (x['ep16'] - y['ep16']) - (x['base'] - y['base'])   # perubahan selisih (16 - 8), berpasangan antar seed
        sd_dd = dd.std(ddof=1)
        half = stats.t.ppf(0.975, len(dd) - 1) * sd_dd / np.sqrt(len(dd)) if sd_dd > 0 else 0.0
        C.append({
            'a': a, 'b': b, 'label': label, 'n_seeds': len(seeds),
            'base_diff': p8['diff'], 'base_ci95_lo': p8['ci95_lo'], 'base_ci95_hi': p8['ci95_hi'],
            'base_p_ttest': p8['p_ttest'], 'base_p_wilcoxon': p8['p_wilcoxon'],
            'ep16_diff': p16['diff'], 'ep16_ci95_lo': p16['ci95_lo'], 'ep16_ci95_hi': p16['ci95_hi'],
            'ep16_p_ttest': p16['p_ttest'], 'ep16_p_wilcoxon': p16['p_wilcoxon'],
            'ep16_wins_a': p16['wins_a'], 'ep16_wins_b': p16['wins_b'],
            'inter_diff': dd.mean(), 'inter_ci95_lo': dd.mean() - half, 'inter_ci95_hi': dd.mean() + half,
            'inter_p_ttest': float(stats.ttest_1samp(dd, 0).pvalue) if sd_dd > 0 else 1.0,
        })
    C = pd.DataFrame(C)
    C['ep16_p_holm'] = holm(C['ep16_p_ttest'])
    C.round(6).to_csv(os.path.join(args.out, 'ep16_contrasts.csv'), index=False)
    say('%-52s %20s %18s %20s %8s %7s' % ('kontras (a - b)', 'batas 8 [CI 95%]', 'p', 'batas 16 [CI 95%]', 'p', 'Holm'))
    for _, r in C.iterrows():
        say('%-52s %+7.4f [%+.4f,%+.4f] %8.3f %+7.4f [%+.4f,%+.4f] %8.3f %7.3f' % (
            r['label'], r['base_diff'], r['base_ci95_lo'], r['base_ci95_hi'], r['base_p_ttest'],
            r['ep16_diff'], r['ep16_ci95_lo'], r['ep16_ci95_hi'], r['ep16_p_ttest'], r['ep16_p_holm']))
        say('%-52s perubahan selisih (16 - 8): %+.4f [%+.4f,%+.4f], p = %.3f' % (
            '', r['inter_diff'], r['inter_ci95_lo'], r['inter_ci95_hi'], r['inter_p_ttest']))

    # ---------- 3. Figur ----------
    used = [k for k in KINDS if (R['kind'] == k[0]).any()]
    fig, axes = plt.subplots(1, len(used), figsize=(2.7 * len(used), 3.0))
    axes = np.atleast_1d(axes)
    for ax, (kind, _, short) in zip(axes, used):
        g = R[R['kind'] == kind].sort_values('seed')
        for _, r in g.iterrows():
            ax.plot([CAPS['base'], CAPS['ep16']], [r['base_test_macro_f1'], r['ep16_test_macro_f1']],
                    color='0.6', lw=1.0, marker='o', ms=3)
        ax.plot([CAPS['base'], CAPS['ep16']], [g['base_test_macro_f1'].mean(), g['ep16_test_macro_f1'].mean()],
                color='C3', lw=2.2, marker='o', ms=5, label='mean')
        lo = min(g['base_test_macro_f1'].min(), g['ep16_test_macro_f1'].min())
        hi = max(g['base_test_macro_f1'].max(), g['ep16_test_macro_f1'].max())
        pad = 0.02 * (hi - lo + 1e-9)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks([CAPS['base'], CAPS['ep16']])
        ax.set_xlim(CAPS['base'] - 2.5, CAPS['ep16'] + 2.5)
        ax.set_xlabel('Batas epoch (epoch)')
        ax.set_title(short, fontsize=9)
    axes[0].set_ylabel('Macro-F1 test')
    axes[0].legend(frameon=False, fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'fig_ep16.png'), dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    say('')
    say('Figur: %s' % os.path.join(args.out, 'fig_ep16.png'))

    with open(os.path.join(args.out, 'analysis_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(_log) + '\n')


if __name__ == '__main__':
    main()
