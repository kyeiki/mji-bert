"""Analisis hasil eksperimen protokol v2 (tabel, uji statistik, dan figur naskah).

Membaca folder hasil (``revision_v2``) tanpa mengubah isinya. Yang dikerjakan:

1. Menghitung ulang seluruh metrik dari data mentah + probabilitas tersimpan (``probs_*.npy``)
   dan membandingkannya dengan angka di ``metrics.json``.
2. Tabel utama per keluarga run (mean +- SD antar seed).
3. Uji berpasangan antar seed (t, Wilcoxon, Cohen's dz, CI, Holm) dan ANOVA dua arah 2x2.
4. Paired bootstrap pada tingkat prediksi (contoh test di-resample) untuk selisih Macro-F1,
   termasuk terhadap baseline TF-IDF.
5. Diagnosis epoch, sensitivitas, data-efficiency, F1/AUC per label, FP32 vs INT8.
6. Figur PNG 300 dpi.

Pemakaian (dari akar repo):
    python -I analysis/revision_v2_analysis.py --results revision_v2 --out analysis/out [--data re_dataset.csv]
"""
import argparse
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, roc_auc_score

DATA_URL = ('https://raw.githubusercontent.com/okkyibrohim/'
            'id-multi-label-hate-speech-and-abusive-language-detection/master/re_dataset.csv')
THRESH_GRID = np.array([round(0.05 * k, 2) for k in range(1, 20)])
N_BOOT = 10000
BOOT_SEED = 2026
TEACHER_PARAMS = 124450572

# (keluarga run, label inggris untuk naskah) berurutan seperti di naskah
FAMILIES = [
    ('tfidf_logreg', 'TF-IDF + logistic regression'),
    ('tfidf_svc', 'TF-IDF + linear SVM'),
    ('teacher', 'Teacher: IndoBERT-base (12 layers)'),
    ('s6_kd', 'Student 6-layer, teacher init., KD'),
    ('s6_van', 'Student 6-layer, teacher init., hard labels only'),
    ('s6g_kd', 'Student 6-layer, generic init., KD'),
    ('s6g_van', 'Student 6-layer, generic init., hard labels only'),
    ('lite_kd', 'Student ultra-light, KD'),
    ('lite_van', 'Student ultra-light, hard labels only'),
    ('de25_s6_kd', '6-layer KD, 25% training data'),
    ('de25_s6_van', '6-layer hard labels only, 25% training data'),
    ('de50_s6_kd', '6-layer KD, 50% training data'),
    ('de50_s6_van', '6-layer hard labels only, 50% training data'),
]
LABELS = dict(FAMILIES)
MAIN_FAMS = ('teacher', 's6_kd', 's6_van', 's6g_kd', 's6g_van', 'lite_kd', 'lite_van')

# Delapan pasangan yang direncanakan sebelum run + dua pasangan tambahan (pasca-hoc).
CONTRASTS = [
    ('s6_kd', 's6_van', 'KD vs hard labels, 6-layer, teacher init.', True),
    ('s6g_kd', 's6g_van', 'KD vs hard labels, 6-layer, generic init.', True),
    ('s6_kd', 's6g_kd', 'teacher init. vs generic init., 6-layer KD', True),
    ('s6_van', 's6g_van', 'teacher init. vs generic init., 6-layer hard labels', True),
    ('s6_kd', 'teacher', '6-layer KD vs teacher', True),
    ('s6_van', 'teacher', '6-layer hard labels vs teacher', True),
    ('lite_kd', 'lite_van', 'KD vs hard labels, ultra-light', True),
    ('lite_kd', 's6_kd', 'ultra-light KD vs 6-layer KD', True),
    ('lite_kd', 'teacher', 'ultra-light KD vs teacher', False),
    ('lite_van', 'teacher', 'ultra-light hard labels vs teacher', False),
]

_log = []


def say(*parts):
    line = ' '.join(str(p) for p in parts)
    print(line)
    _log.append(line)


sys.stdout.reconfigure(encoding='utf-8')   # konsol Windows memakai cp1252; log memuat '±' dan 'Δ'


def family(name):
    return name.rsplit('_sd', 1)[0]


def fmt(mean, sd=None, nd=3):
    if mean is None or pd.isna(mean):
        return ''
    if sd is None or pd.isna(sd):
        return '%.*f' % (nd, mean)
    return '%.*f ± %.*f' % (nd, mean, nd, sd)


def load_data(src):
    """Sama seperti CELL 4 notebook: UTF-8 dengan byte rusak diganti, baris tanpa tweet dibuang."""
    df = pd.read_csv(src, encoding='utf-8', encoding_errors='replace')
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=['Tweet']).reset_index(drop=True)
    return df, [c for c in df.columns if c != 'Tweet']


def metrics_of(y_true, y_prob, ths=None):
    th = 0.5 if ths is None else np.asarray(ths, dtype=float)[None, :]
    yp = (y_prob >= th).astype(int)
    return {'macro_f1': float(f1_score(y_true, yp, average='macro', zero_division=0)),
            'micro_f1': float(f1_score(y_true, yp, average='micro', zero_division=0)),
            'hamming': float(hamming_loss(y_true, yp)),
            'subset_acc': float(accuracy_score(y_true, yp))}


def tune_thresholds(y_true, y_prob):
    """Sama seperti CELL 5 notebook: per label, threshold grid dengan F1 validasi tertinggi."""
    ths = []
    for j in range(y_true.shape[1]):
        best_t, best_f = 0.5, -1.0
        for t in THRESH_GRID:
            f = f1_score(y_true[:, j], (y_prob[:, j] >= t).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_t = f, t
        ths.append(float(best_t))
    return np.array(ths)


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
    """Uji berpasangan antar seed untuk x - y."""
    d = x - y
    n = len(d)
    sd = d.std(ddof=1)
    if sd > 0:
        t, p_t = stats.ttest_rel(x, y)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    else:
        t, p_t, half = 0.0, 1.0, 0.0
    p_w = float(stats.wilcoxon(x, y).pvalue) if (d != 0).any() else 1.0
    idx = np.random.default_rng(0).integers(0, n, (N_BOOT, n))
    boots = d[idx].mean(axis=1)
    return {'n': n, 'mean_a': x.mean(), 'mean_b': y.mean(), 'diff': d.mean(),
            'ci95_lo': d.mean() - half, 'ci95_hi': d.mean() + half,
            'seedboot_ci95_lo': float(np.percentile(boots, 2.5)),
            'seedboot_ci95_hi': float(np.percentile(boots, 97.5)),
            't': float(t), 'p_ttest': float(p_t), 'p_wilcoxon': p_w,
            'dz': float(d.mean() / sd) if sd > 0 else 0.0,
            'wins_a': int((d > 0).sum()), 'wins_b': int((d < 0).sum()), 'ties': int((d == 0).sum())}


def anova2(cells, name_a, name_b):
    """ANOVA dua arah pada rancangan seimbang. cells: {(level A, level B): array nilai}."""
    la = sorted({a for a, _ in cells})
    lb = sorted({b for _, b in cells})
    n = len(next(iter(cells.values())))
    assert len({len(v) for v in cells.values()}) == 1, 'ANOVA ini hanya berlaku untuk rancangan seimbang'
    total = sum(len(v) for v in cells.values())
    grand = np.concatenate(list(cells.values())).mean()
    mean = {k: v.mean() for k, v in cells.items()}
    ma = {a: np.mean([mean[(a, b)] for b in lb]) for a in la}
    mb = {b: np.mean([mean[(a, b)] for a in la]) for b in lb}
    ss_err = sum(((v - mean[k]) ** 2).sum() for k, v in cells.items())
    df_err = total - len(cells)
    terms = [
        (name_a, len(lb) * n * sum((ma[a] - grand) ** 2 for a in la), len(la) - 1),
        (name_b, len(la) * n * sum((mb[b] - grand) ** 2 for b in lb), len(lb) - 1),
        ('%s x %s' % (name_a, name_b),
         n * sum((mean[(a, b)] - ma[a] - mb[b] + grand) ** 2 for a in la for b in lb), (len(la) - 1) * (len(lb) - 1)),
    ]
    rows = []
    for label, ss, df in terms:
        f = (ss / df) / (ss_err / df_err)
        rows.append({'dv': None, 'effect': label, 'df': df, 'ss': ss, 'F': f,
                     'p': float(stats.f.sf(f, df, df_err)), 'partial_eta2': ss / (ss + ss_err),
                     'df_err': df_err, 'ss_err': ss_err})
    resid = np.concatenate([v - mean[k] for k, v in cells.items()])
    diag = {'shapiro_W': float(stats.shapiro(resid).statistic), 'shapiro_p': float(stats.shapiro(resid).pvalue),
            'levene_p': float(stats.levene(*cells.values()).pvalue)}
    return rows, diag


def save_fig(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='revision_v2')
    ap.add_argument('--out', default='analysis/out')
    ap.add_argument('--data', default=DATA_URL, help='salinan lokal re_dataset.csv (default: URL GitHub)')
    args = ap.parse_args()
    res, out = args.results, args.out
    os.makedirs(out, exist_ok=True)
    runs_dir = os.path.join(res, 'runs')

    def save(table, name):
        table.round(5).to_csv(os.path.join(out, name), index=False)

    # ---------- 1. Data dan split ----------
    say('== 1. Data dan split')
    df, labels = load_data(args.data)
    with open(os.path.join(res, 'split_indices.json'), encoding='utf-8') as f:
        sp = json.load(f)
    idx = {k: np.asarray(sp[k], dtype=np.int64) for k in ('train', 'val', 'test')}
    h = hashlib.sha256()
    for k in ('train', 'val', 'test'):
        h.update(idx[k].tobytes())
    same = h.hexdigest()[:16] == sp['hash']
    say('   %d baris, %d label | hash split dihitung ulang %s, tersimpan %s -> %s'
        % (len(df), len(labels), h.hexdigest()[:16], sp['hash'], 'SAMA' if same else 'BEDA'))
    y = {k: df.iloc[idx[k]][labels].astype(int).values for k in idx}
    with open(os.path.join(res, 'dataset_stats.json'), encoding='utf-8') as f:
        dstats = json.load(f)
    prev = pd.DataFrame({**{k: df.iloc[idx[k]][labels].mean() for k in idx}, 'all': df[labels].mean()}).round(4)
    prev_dev = max(abs(prev.loc[lab, k] - dstats['prevalence'][k][lab]) for k in idx for lab in labels)
    say('   ukuran split %s | prevalensi label paling jauh menyimpang %.1e dari dataset_stats.json'
        % ({k: len(v) for k, v in y.items()}, prev_dev))
    prev_tab = pd.DataFrame({'label': labels, 'positives_all': df[labels].sum().values, 'prevalence_all': prev['all'].values})
    for k in idx:
        prev_tab['positives_' + k] = y[k].sum(axis=0)
        prev_tab['prevalence_' + k] = prev[k].values
    save(prev_tab, 'table_prevalence_split.csv')
    say('   tweet tanpa label (netral): %s' % {k: int((v.sum(axis=1) == 0).sum()) for k, v in y.items()})

    # ---------- 2. Muat hasil ----------
    names = sorted(os.listdir(runs_dir))
    M, P = {}, {}
    for name in names:
        with open(os.path.join(runs_dir, name, 'metrics.json'), encoding='utf-8') as f:
            M[name] = json.load(f)
        P[name] = {}
        for part in ('test', 'val', 'train'):
            p = os.path.join(runs_dir, name, 'probs_%s.npy' % part)
            if os.path.exists(p):
                P[name][part] = np.load(p, allow_pickle=False)
    trained = [n for n in names if M[n].get('seed') is not None]
    say('== 2. %d hasil dimuat: %d run latih + %d baseline; total waktu pelatihan+evaluasi %.1f jam'
        % (len(names), len(trained), len(names) - len(trained), sum(M[n].get('seconds_total') or 0 for n in names) / 3600))
    bad_lab = [n for n in names if M[n].get('label_cols') != labels]
    say('   urutan label sama dengan dataset di semua hasil: %s' % ('ya' if not bad_lab else 'TIDAK: %s' % bad_lab))

    def seed_values(fam, col='test', metric='macro_f1'):
        """Nilai per seed untuk satu keluarga run (col: test / val / train / int8)."""
        vals = {}
        for name in names:
            m = M[name]
            if family(name) != fam or m.get('seed') is None:
                continue
            block = (m.get('int8') or {}).get('test') if col == 'int8' else m.get(col)
            if block and block.get(metric) is not None:
                vals[int(m['seed'])] = float(block[metric])
        return vals

    def members(fam):
        return [n for n in names if family(n) == fam]

    # Run data-efficiency melatih pada subsample train (train_df.sample(frac, random_state=seed) di notebook).
    def truth_for(name, part):
        fam = family(name)
        if part == 'train' and fam.startswith('de'):
            frac = 0.25 if fam.startswith('de25') else 0.5
            pos = pd.DataFrame(index=range(len(y['train']))).sample(frac=frac, random_state=int(M[name]['seed'])).index
            return y['train'][np.asarray(pos)]
        return y[part]

    # ---------- 3. Hitung ulang metrik ----------
    say('== 3. Hitung ulang metrik dari data mentah + probabilitas tersimpan')
    maxdiff, worst, n_cmp = {k: 0.0 for k in ('macro_f1', 'micro_f1', 'hamming', 'subset_acc')}, None, 0
    for name in names:
        for part, prob in P[name].items():
            got = metrics_of(truth_for(name, part), prob, M[name]['thresholds'])
            for k in maxdiff:
                d = abs(got[k] - M[name][part][k])
                n_cmp += 1
                if d > maxdiff[k]:
                    maxdiff[k], worst = d, (name, part, k)
    say('   %d perbandingan; selisih terbesar dari metrics.json %s (contoh kasus terburuk: %s)'
        % (n_cmp, {k: '%.1e' % v for k, v in maxdiff.items()}, worst))
    n_ok = sum(abs(metrics_of(truth_for(name, part), P[name][part])['macro_f1'] - M[name][part + '_fixed05']['macro_f1']) < 1e-12
               for name in names for part in ('test', 'val') if part in P[name])
    say('   Macro-F1 dengan threshold tetap 0,5 cocok di %d dari %d perbandingan'
        % (n_ok, sum(part in P[name] for name in names for part in ('test', 'val'))))
    same_th, n_th, th_ex = 0, 0, []
    for name in trained:
        if 'val' in P[name]:
            n_th += 1
            th = tune_thresholds(y['val'], P[name]['val'])
            if np.array_equal(th, np.asarray(M[name]['thresholds'], dtype=float)):
                same_th += 1
            else:
                th_ex.append((name, th.tolist(), M[name]['thresholds']))
    say('   threshold yang dituning ulang dari probs_val sama dengan yang tersimpan: %d dari %d run%s'
        % (same_th, n_th, '' if same_th == n_th else ' | berbeda: %s' % th_ex[:3]))
    pl_max = 0.0
    for name in names:
        yp = (P[name]['test'] >= np.asarray(M[name]['thresholds'], dtype=float)[None, :]).astype(int)
        pl_max = max(pl_max, float(np.abs(f1_score(y['test'], yp, average=None, zero_division=0) - M[name]['per_label_f1_test']).max()))
        if M[name].get('per_label_auc_test'):
            aucs = [roc_auc_score(y['test'][:, j], P[name]['test'][:, j]) for j in range(len(labels))]
            pl_max = max(pl_max, float(np.abs(np.asarray(aucs) - M[name]['per_label_auc_test']).max()))
    say('   F1 dan AUC per label dihitung ulang untuk %d hasil; selisih terbesar %.1e' % (len(names), pl_max))

    # ---------- Bootstrap tingkat prediksi (dipakai tabel 4 dan 7) ----------
    rng = np.random.default_rng(BOOT_SEED)
    n_test = len(y['test'])
    counts = rng.multinomial(n_test, np.full(n_test, 1.0 / n_test), size=N_BOOT).astype(np.float32)
    boot_f1, yy = {}, y['test'].astype(np.float32)
    for name in names:
        yp = (P[name]['test'] >= np.asarray(M[name]['thresholds'], dtype=float)[None, :]).astype(np.float32)
        tp, fp, fn = counts @ (yy * yp), counts @ ((1 - yy) * yp), counts @ (yy * (1 - yp))
        den = 2 * tp + fp + fn
        boot_f1[name] = np.where(den > 0, 2 * tp / np.maximum(den, 1e-9), 0.0).mean(axis=1)

    def boot_mean(fam, seeds):
        if fam.startswith('tfidf'):
            return boot_f1[fam]
        return np.mean([boot_f1['%s_sd%d' % (fam, s)] for s in seeds], axis=0)

    # ---------- 4. Tabel utama ----------
    rows = []
    for fam, lab in FAMILIES:
        mem = members(fam)
        if not mem:
            continue
        m0, i8 = M[mem[0]], M[mem[0]].get('int8') or {}
        seeds = [n for n in mem if M[n].get('seed') is not None]
        row = {'family': fam, 'label': lab, 'n_runs': len(mem), 'n_seeds': len(seeds),
               'params_M': m0['params'] / 1e6 if m0.get('params') else np.nan,
               'params_vs_teacher_pct': 100.0 * m0['params'] / TEACHER_PARAMS if m0.get('params') else np.nan,
               'fp32_MB': i8.get('size_fp32_mb', np.nan), 'int8_MB': i8.get('size_int8_mb', np.nan),
               'epochs_mean': np.mean([M[n]['epochs_run'] for n in seeds]) if seeds else np.nan}
        if i8:
            row['int8_size_reduction_pct'] = 100.0 * (1 - i8['size_int8_mb'] / i8['size_fp32_mb'])
        for part in ('val', 'test', 'train'):
            for k in ('macro_f1', 'micro_f1', 'hamming', 'subset_acc'):
                v = np.array([M[n][part][k] for n in mem])
                row['%s_%s_mean' % (part, k)] = v.mean()
                row['%s_%s_sd' % (part, k)] = v.std(ddof=1) if len(v) > 1 else np.nan
        if i8:
            for k in ('macro_f1', 'hamming'):
                v = np.array([M[n]['int8']['test'][k] for n in mem])
                row['int8_%s_mean' % k] = v.mean()
                row['int8_%s_sd' % k] = v.std(ddof=1) if len(v) > 1 else np.nan
        if m0.get('mean_auc_test'):
            v = np.array([M[n]['mean_auc_test'] for n in mem])
            row['mean_auc_test_mean'], row['mean_auc_test_sd'] = v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan
        b = np.mean([boot_f1[n] for n in mem], axis=0)
        row['test_macro_f1_predboot_ci_lo'], row['test_macro_f1_predboot_ci_hi'] = np.percentile(b, 2.5), np.percentile(b, 97.5)
        rows.append(row)
    T = pd.DataFrame(rows)
    tmain = T.set_index('family')
    save(T, 'table_main.csv')
    say('== 4. Tabel utama (mean ± SD antar seed)')
    say('   %-18s %3s %8s %7s %7s  %-15s %-15s %-15s %-15s %s'
        % ('keluarga', 'n', 'param(M)', 'FP32', 'INT8', 'val Macro-F1', 'test Macro-F1', 'CI pred.', 'INT8 Macro-F1', 'Micro-F1 / Hamming / subset'))
    for _, r in T.iterrows():
        say('   %-18s %3d %8s %7s %7s  %-15s %-15s [%+.3f, %+.3f]  %-15s %.3f / %.4f / %.3f' % (
            r['family'], r['n_seeds'],
            '%.1f' % r['params_M'] if pd.notna(r['params_M']) else '-',
            '%.1f' % r['fp32_MB'] if pd.notna(r['fp32_MB']) else '-',
            '%.1f' % r['int8_MB'] if pd.notna(r['int8_MB']) else '-',
            fmt(r['val_macro_f1_mean'], r['val_macro_f1_sd']), fmt(r['test_macro_f1_mean'], r['test_macro_f1_sd']),
            r['test_macro_f1_predboot_ci_lo'], r['test_macro_f1_predboot_ci_hi'],
            fmt(r['int8_macro_f1_mean'], r['int8_macro_f1_sd']),
            r['test_micro_f1_mean'], r['test_hamming_mean'], r['test_subset_acc_mean']))
    F = pd.DataFrame({
        'Model': T['label'], 'Seeds': T['n_seeds'], 'Params (M)': T['params_M'].map(lambda v: '' if pd.isna(v) else '%.2f' % v),
        'Params vs teacher (%)': T['params_vs_teacher_pct'].map(lambda v: '' if pd.isna(v) else '%.1f' % v),
        'FP32 size (MB)': T['fp32_MB'].map(lambda v: '' if pd.isna(v) else '%.1f' % v),
        'INT8 size (MB)': T['int8_MB'].map(lambda v: '' if pd.isna(v) else '%.1f' % v),
        'Val Macro-F1': [fmt(a, b) for a, b in zip(T['val_macro_f1_mean'], T['val_macro_f1_sd'])],
        'Test Macro-F1': [fmt(a, b) for a, b in zip(T['test_macro_f1_mean'], T['test_macro_f1_sd'])],
        'Test Macro-F1 95% CI (prediction bootstrap)': ['[%.3f, %.3f]' % (a, b) for a, b in zip(T['test_macro_f1_predboot_ci_lo'], T['test_macro_f1_predboot_ci_hi'])],
        'Micro-F1': [fmt(a, b) for a, b in zip(T['test_micro_f1_mean'], T['test_micro_f1_sd'])],
        'Hamming loss': [fmt(a, b, 4) for a, b in zip(T['test_hamming_mean'], T['test_hamming_sd'])],
        'Subset accuracy': [fmt(a, b) for a, b in zip(T['test_subset_acc_mean'], T['test_subset_acc_sd'])],
        'INT8 Macro-F1': [fmt(a, b) for a, b in zip(T['int8_macro_f1_mean'], T['int8_macro_f1_sd'])],
        'Mean AUC': [fmt(a, b) for a, b in zip(T['mean_auc_test_mean'], T['mean_auc_test_sd'])],
    })
    F.to_csv(os.path.join(out, 'table_main_formatted.csv'), index=False, encoding='utf-8-sig')

    # ---------- 5. Uji antar seed ----------
    rows = []
    for fa, fb, lab, planned in CONTRASTS:
        for col in ('test', 'int8'):
            a, b = seed_values(fa, col), seed_values(fb, col)
            seeds = sorted(set(a) & set(b))
            rows.append({'contrast': lab, 'planned': planned, 'a': fa, 'b': fb, 'metric': col,
                         'seeds': '%d-%d' % (seeds[0], seeds[-1]),
                         **paired(np.array([a[s] for s in seeds]), np.array([b[s] for s in seeds]))})
    S = pd.DataFrame(rows)
    S['p_holm'] = np.nan
    for planned in (True, False):
        for col in ('test', 'int8'):
            sel = (S['planned'] == planned) & (S['metric'] == col)
            S.loc[sel, 'p_holm'] = holm(S.loc[sel, 'p_ttest'].values)
    save(S, 'table_paired_seed.csv')
    say('== 5. Uji berpasangan antar seed (Holm di dalam kelompok: 8 pasangan rencana, 2 pasangan tambahan)')
    for col in ('test', 'int8'):
        say('   metrik: %s Macro-F1' % col)
        for _, r in S[S['metric'] == col].iterrows():
            say('   %-48s n=%2d  beda %+.4f  CI95 [%+.4f, %+.4f]  t p=%.4f  Holm p=%.4f  Wilcoxon p=%.4f  dz=%+.2f  menang %d-%d%s'
                % (r['contrast'], r['n'], r['diff'], r['ci95_lo'], r['ci95_hi'], r['p_ttest'], r['p_holm'],
                   r['p_wilcoxon'], r['dz'], r['wins_a'], r['wins_b'], '' if r['planned'] else '  (tambahan)'))
    ref = pd.read_csv(os.path.join(res, 'summary', 'paired_tests.csv'))
    ref['metric'] = ref['metric'].str.replace('_macro_f1', '', regex=False)
    mg = S.merge(ref, on=['a', 'b', 'metric'], suffixes=('', '_nb'))
    say('   dibanding paired_tests.csv dari notebook: %d baris berpasangan; selisih terbesar beda mean %.1e, p %.1e'
        % (len(mg), float((mg['diff'] - mg['diff_nb']).abs().max()), float((mg['p_ttest'] - mg['p_ttest_nb']).abs().max())))

    rows = []
    for base in ('tfidf_logreg', 'tfidf_svc'):
        for fam in MAIN_FAMS:
            a = seed_values(fam)
            d = np.array([a[s] for s in sorted(a)]) - M[base]['test']['macro_f1']
            n = len(d)
            t, p = stats.ttest_1samp(d, 0.0)
            half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
            rows.append({'baseline': base, 'family': fam, 'n': n, 'diff': d.mean(), 'ci95_lo': d.mean() - half,
                         'ci95_hi': d.mean() + half, 'min_over_seeds': d.min(), 'p_ttest': float(p)})
    B = pd.DataFrame(rows)
    B['p_holm'] = holm(B['p_ttest'].values)
    save(B, 'table_vs_baseline_seed.csv')
    say('== 5b. Terhadap baseline TF-IDF (antar seed, Holm atas 14 uji)')
    for _, r in B.iterrows():
        say('   %-8s %-11s n=%2d  beda %+.4f  CI95 [%+.4f, %+.4f]  terkecil antar seed %+.4f  Holm p=%.1e'
            % (r['family'], r['baseline'], r['n'], r['diff'], r['ci95_lo'], r['ci95_hi'], r['min_over_seeds'], r['p_holm']))

    # ---------- 6. ANOVA dua arah ----------
    # Hanya seed yang ada di keempat sel (42-46, paket A); run paket B tidak punya pasangan generik.
    rows, diags, fams4 = [], {}, ('s6_kd', 's6_van', 's6g_kd', 's6g_van')

    def cell_key(fam):
        return ('teacher init.' if fam.startswith('s6_') else 'generic init.', 'KD' if fam.endswith('_kd') else 'hard labels')

    for col, metrics in (('test', ('macro_f1', 'micro_f1', 'hamming', 'subset_acc')), ('val', ('macro_f1',)),
                         ('int8', ('macro_f1',))):
        for metric in metrics:
            vals = {f: seed_values(f, col, metric) for f in fams4}
            common = sorted(set.intersection(*(set(v) for v in vals.values())))
            cells = {cell_key(f): np.array([vals[f][s] for s in common]) for f in fams4}
            r, diag = anova2(cells, 'initialisation', 'objective')
            for x in r:
                x['dv'] = '%s %s' % (col, metric)
            rows += r
            diags['%s %s' % (col, metric)] = diag
    A = pd.DataFrame(rows)
    save(A, 'table_anova_2x2.csv')
    say('== 6. ANOVA dua arah 2x2 (inisialisasi x objektif; seed %s, n=%d per sel)'
        % ('-'.join((str(common[0]), str(common[-1]))), len(common)))
    for _, r in A.iterrows():
        say('   %-18s %-36s F(%d,%d)=%6.3f  p=%.4f  eta_p2=%.3f' % (r['dv'], r['effect'], r['df'], r['df_err'], r['F'], r['p'], r['partial_eta2']))
    for k, d in diags.items():
        say('   asumsi %-18s Shapiro-Wilk W=%.3f p=%.3f | Levene p=%.3f' % (k, d['shapiro_W'], d['shapiro_p'], d['levene_p']))
    m4 = {f: np.mean([seed_values(f)[s] for s in common]) for f in fams4}
    say('   rata-rata marginal test Macro-F1 (seed yang sama): KD %.4f vs hard labels %.4f | teacher init. %.4f vs generic init. %.4f'
        % ((m4['s6_kd'] + m4['s6g_kd']) / 2, (m4['s6_van'] + m4['s6g_van']) / 2,
           (m4['s6_kd'] + m4['s6_van']) / 2, (m4['s6g_kd'] + m4['s6g_van']) / 2))
    say('   rata-rata per sel: %s' % {k: '%.4f' % v.mean() for k, v in cells.items()})

    # ---------- 7. Bootstrap tingkat prediksi ----------
    def point_diff(fa, fb, seeds):
        pa = np.mean([M['%s_sd%d' % (fa, s)]['test']['macro_f1'] for s in seeds])
        pb = M[fb]['test']['macro_f1'] if fb.startswith('tfidf') else np.mean([M['%s_sd%d' % (fb, s)]['test']['macro_f1'] for s in seeds])
        return pa - pb

    rows = []
    for fa, fb, lab, planned in CONTRASTS:
        seeds = sorted(set(seed_values(fa)) & set(seed_values(fb)))
        d = boot_mean(fa, seeds) - boot_mean(fb, seeds)
        rows.append({'contrast': lab, 'planned': planned, 'a': fa, 'b': fb, 'n_seeds': len(seeds),
                     'diff_point': point_diff(fa, fb, seeds),
                     'ci95_lo': float(np.percentile(d, 2.5)), 'ci95_hi': float(np.percentile(d, 97.5)),
                     'p_boot': float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
    for base in ('tfidf_logreg', 'tfidf_svc'):
        for fam in MAIN_FAMS:
            seeds = sorted(seed_values(fam))
            d = boot_mean(fam, seeds) - boot_mean(base, seeds)
            rows.append({'contrast': '%s vs %s' % (LABELS[fam], LABELS[base]), 'planned': None, 'a': fam, 'b': base,
                         'n_seeds': len(seeds), 'diff_point': point_diff(fam, base, seeds),
                         'ci95_lo': float(np.percentile(d, 2.5)), 'ci95_hi': float(np.percentile(d, 97.5)),
                         'p_boot': float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))})
    PB = pd.DataFrame(rows)
    save(PB, 'table_bootstrap_prediction.csv')
    say('== 7. Paired bootstrap tingkat prediksi (%d resample contoh test; dirata-ratakan antar seed yang berpasangan)' % N_BOOT)
    for _, r in PB.iterrows():
        say('   %-92s n=%2d  beda %+.4f  CI95 [%+.4f, %+.4f]  p=%.4f'
            % (r['contrast'], r['n_seeds'], r['diff_point'], r['ci95_lo'], r['ci95_hi'], r['p_boot']))

    # ---------- 8. Diagnosis epoch ----------
    rows, curve_rows = [], []
    for fam, _ in FAMILIES:
        mem = [n for n in trained if family(n) == fam]
        if not mem:
            continue
        curves = [[x['val_macro_f1'] for x in M[n]['history']] for n in mem]
        gains = [c[-1] - c[-2] for c in curves if len(c) >= 2]
        rows.append({'family': fam, 'n': len(mem), 'epochs_mean': np.mean([len(c) for c in curves]),
                     'runs_at_cap': sum(len(c) >= 8 for c in curves),
                     'runs_best_at_last_epoch': sum(int(np.argmax(c)) + 1 == len(c) for c in curves),
                     'last_epoch_gain_mean': np.mean(gains), 'last_epoch_gain_min': np.min(gains),
                     'last_epoch_gain_max': np.max(gains)})
        for ep in range(1, 9):
            v = np.array([c[ep - 1] for c in curves if len(c) >= ep])
            if len(v):
                curve_rows.append({'family': fam, 'epoch': ep, 'n': len(v), 'val_macro_f1_mean': v.mean(),
                                   'val_macro_f1_sd': v.std(ddof=1) if len(v) > 1 else np.nan})
    E, CV = pd.DataFrame(rows), pd.DataFrame(curve_rows)
    save(E, 'table_epochs.csv')
    save(CV, 'table_learning_curves.csv')
    say('== 8. Diagnosis epoch (batas atas 8 epoch, patience 2)')
    say('   %-22s %3s %7s %10s %12s %16s %14s' % ('keluarga', 'n', 'epoch', 'di batas', 'terbaik di', 'kenaikan epoch', 'kenaikan epoch'))
    say('   %-22s %3s %7s %10s %12s %16s %14s' % ('', '', 'rata-rata', '8 epoch', 'epoch akhir', 'akhir (rata-rata)', 'akhir (maks)'))
    for _, r in E.iterrows():
        say('   %-22s %3d %7.1f %10d %12d %16.4f %14.4f'
            % (r['family'], r['n'], r['epochs_mean'], r['runs_at_cap'], r['runs_best_at_last_epoch'], r['last_epoch_gain_mean'], r['last_epoch_gain_max']))

    # ---------- 9. Sensitivitas ----------
    rows = []

    def sens_row(model, factor, value, name, main):
        m = M[name]
        rows.append({'model': model, 'factor': factor, 'value': value,
                     'val_macro_f1': m['best_val_macro_f1'], 'test_macro_f1': m['test']['macro_f1'],
                     'int8_macro_f1': (m.get('int8') or {}).get('test', {}).get('macro_f1'),
                     'delta_val_vs_main': m['best_val_macro_f1'] - main['best_val_macro_f1'],
                     'delta_test_vs_main': m['test']['macro_f1'] - main['test']['macro_f1'], 'epochs_run': m['epochs_run']})

    main_s6, main_lite = M['s6_kd_sd42'], M['lite_kd_sd42']
    for a in ('0.25', '0.5', '0.75'):
        for t in ('1', '2', '4'):
            name = 's6_kd_sd42' if (a, t) == ('0.5', '2') else 'sens_s6kd_a%s_T%s_sd42' % (a, t)
            sens_row('6-layer KD', 'alpha x T', 'a=%s, T=%s' % (a, t), name, main_s6)
    for layers, name in ((2, 'sens_s6kd_L2_sd42'), (4, 'sens_s6kd_L4_sd42'), (6, 's6_kd_sd42')):
        sens_row('6-layer KD', 'layers', layers, name, main_s6)
    for lr, name in (('1e-5', 'sens_s6kd_lr1e-05_sd42'), ('2e-5', 's6_kd_sd42'), ('5e-5', 'sens_s6kd_lr5e-05_sd42')):
        sens_row('6-layer KD', 'learning rate', lr, name, main_s6)
    for a, t, name in (('0.25', '3', 'sens_litekd_a0.25_T3_sd42'), ('0.5', '2', 'sens_litekd_a0.5_T2_sd42'),
                       ('0.5', '3', 'lite_kd_sd42'), ('0.5', '4', 'sens_litekd_a0.5_T4_sd42'),
                       ('0.75', '3', 'sens_litekd_a0.75_T3_sd42')):
        sens_row('ultra-light KD', 'alpha x T', 'a=%s, T=%s' % (a, t), name, main_lite)
    for lr, name in (('2e-5', 'sens_litekd_lr2e-05_sd42'), ('5e-5', 'sens_litekd_lr5e-05_sd42'),
                     ('1e-4', 'lite_kd_sd42'), ('2e-4', 'sens_litekd_lr2e-04_sd42')):
        sens_row('ultra-light KD', 'learning rate', lr, name, main_lite)
    SE = pd.DataFrame(rows)
    save(SE, 'table_sensitivity.csv')
    say('== 9. Sensitivitas (seed 42)')
    for _, r in SE.iterrows():
        say('   %-14s %-13s %-16s val %.4f (%+.4f)  test %.4f (%+.4f)  %d epoch'
            % (r['model'], r['factor'], r['value'], r['val_macro_f1'], r['delta_val_vs_main'],
               r['test_macro_f1'], r['delta_test_vs_main'], r['epochs_run']))

    # ---------- 10. Data efficiency ----------
    rows = []
    for frac, fam_kd, fam_van in ((100, 's6_kd', 's6_van'), (50, 'de50_s6_kd', 'de50_s6_van'), (25, 'de25_s6_kd', 'de25_s6_van')):
        kd = np.array([M['%s_sd%d' % (fam_kd, s)]['test']['macro_f1'] for s in (42, 43, 44)])
        van = np.array([M['%s_sd%d' % (fam_van, s)]['test']['macro_f1'] for s in (42, 43, 44)])
        d = kd - van
        rows.append({'fraction_pct': frac, 'train_rows': M['%s_sd42' % fam_kd]['n_train'], 'n_seeds': 3,
                     'kd_mean': kd.mean(), 'kd_sd': kd.std(ddof=1), 'hard_mean': van.mean(), 'hard_sd': van.std(ddof=1),
                     'diff_mean': d.mean(), 'diff_sd': d.std(ddof=1),
                     'diff_per_seed': ' '.join('%+.4f' % x for x in d),
                     'p_ttest': float(stats.ttest_1samp(d, 0).pvalue) if d.std(ddof=1) > 0 else 1.0})
    DE = pd.DataFrame(rows)
    save(DE, 'table_data_efficiency.csv')
    say('== 10. Data efficiency (6-layer, seed 42-44, pasangan seed sama)')
    for _, r in DE.iterrows():
        say('   %3d%% (%5d baris): KD %s  hard labels %s  beda %+.4f per seed [%s]  p=%.3f'
            % (r['fraction_pct'], r['train_rows'], fmt(r['kd_mean'], r['kd_sd']), fmt(r['hard_mean'], r['hard_sd']),
               r['diff_mean'], r['diff_per_seed'], r['p_ttest']))

    # ---------- 11. Per label ----------
    rows = []
    for fam in ('tfidf_logreg', 'teacher', 's6_kd', 's6_van', 'lite_kd', 'lite_van'):
        mem = members(fam)
        for j, lab in enumerate(labels):
            f1s = np.array([M[n]['per_label_f1_test'][j] for n in mem])
            has_auc = bool(M[mem[0]].get('per_label_auc_test'))
            aucs = np.array([M[n]['per_label_auc_test'][j] for n in mem]) if has_auc else np.array([np.nan])
            rows.append({'family': fam, 'label': lab, 'test_positives': int(y['test'][:, j].sum()),
                         'f1_mean': f1s.mean(), 'f1_sd': f1s.std(ddof=1) if len(f1s) > 1 else np.nan,
                         'f1_min': f1s.min(), 'f1_max': f1s.max(), 'auc_mean': aucs.mean(),
                         'auc_sd': aucs.std(ddof=1) if len(aucs) > 1 else np.nan})
    PL = pd.DataFrame(rows)
    save(PL, 'table_per_label.csv')
    say('== 11. F1 per label di test (mean ± SD antar seed)')
    say('   %-14s %8s | %-22s | %-22s | %-22s | %-22s | %s' % ('label', 'positif', 'TF-IDF LogReg', 'teacher', '6-layer KD', 'ultra-light KD', 'AUC teacher / 6L KD / lite KD'))
    for lab in labels:
        g = {fam: PL[(PL['family'] == fam) & (PL['label'] == lab)].iloc[0] for fam in ('tfidf_logreg', 'teacher', 's6_kd', 'lite_kd')}
        say('   %-14s %8d | %-22s | %-22s | %-22s | %-22s | %.3f / %.3f / %.3f'
            % (lab, g['teacher']['test_positives'], '%.3f' % g['tfidf_logreg']['f1_mean'],
               fmt(g['teacher']['f1_mean'], g['teacher']['f1_sd']), fmt(g['s6_kd']['f1_mean'], g['s6_kd']['f1_sd']),
               fmt(g['lite_kd']['f1_mean'], g['lite_kd']['f1_sd']),
               g['teacher']['auc_mean'], g['s6_kd']['auc_mean'], g['lite_kd']['auc_mean']))

    # ---------- 12. FP32 vs INT8 ----------
    rows = []
    for fam, _ in FAMILIES:
        mem = [n for n in trained if family(n) == fam]
        if not mem:
            continue
        fp = np.array([M[n]['test']['macro_f1'] for n in mem])
        q = np.array([M[n]['int8']['test']['macro_f1'] for n in mem])
        i8 = M[mem[0]]['int8']
        d = fp - q
        rows.append({'family': fam, 'n': len(mem), 'params_M': M[mem[0]]['params'] / 1e6, 'fp32_MB': i8['size_fp32_mb'],
                     'int8_MB': i8['size_int8_mb'], 'size_reduction_pct': 100 * (1 - i8['size_int8_mb'] / i8['size_fp32_mb']),
                     'fp32_macro_f1_mean': fp.mean(), 'int8_macro_f1_mean': q.mean(), 'fp32_minus_int8_mean': d.mean(),
                     'fp32_minus_int8_sd': d.std(ddof=1) if len(d) > 1 else np.nan,
                     'max_abs_change_any_seed': float(np.abs(d).max()),
                     'p_ttest': float(stats.ttest_rel(fp, q).pvalue) if d.std(ddof=1) > 0 else 1.0,
                     'mean_abs_prob_diff_vs_fp32': float(np.mean([M[n]['int8']['mean_abs_prob_diff_vs_fp32'] for n in mem])),
                     'int8_weight_matmul': int(i8['int8_weight_matmul']),
                     'int8_unquantized_weight_matmul': int(i8['int8_unquantized_weight_matmul'])})
    Q = pd.DataFrame(rows)
    save(Q, 'table_int8.csv')
    say('== 12. FP32 vs INT8 (kuantisasi dinamis; semua MatMul berbobot terkuantisasi)')
    for _, r in Q.iterrows():
        say('   %-22s n=%2d  %6.1f -> %5.1f MB (-%4.1f%%)  Macro-F1 %.4f -> %.4f  FP32-INT8 %+.4f  perubahan terbesar satu seed %.4f  p=%.3f  |Δprob| %.4f'
            % (r['family'], r['n'], r['fp32_MB'], r['int8_MB'], r['size_reduction_pct'], r['fp32_macro_f1_mean'],
               r['int8_macro_f1_mean'], r['fp32_minus_int8_mean'], r['max_abs_change_any_seed'], r['p_ttest'],
               r['mean_abs_prob_diff_vs_fp32']))

    # ---------- 13. Figur ----------
    plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    c_teacher, c_s6, c_lite, gray = '#000000', '#0072B2', '#D55E00', '#7F7F7F'

    # Gambar: akurasi vs ukuran model
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for fam, color in (('teacher', c_teacher), ('s6_kd', c_s6), ('lite_kd', c_lite)):
        r = tmain.loc[fam]
        ax.plot([r['int8_MB'], r['fp32_MB']], [r['int8_macro_f1_mean'], r['test_macro_f1_mean']], color=color, linewidth=0.9, zorder=1)
        ax.errorbar([r['fp32_MB']], [r['test_macro_f1_mean']], yerr=[r['test_macro_f1_sd']], fmt='o', mfc='white', mec=color,
                    ecolor=color, capsize=3, markersize=8, zorder=3)
        ax.errorbar([r['int8_MB']], [r['int8_macro_f1_mean']], yerr=[r['int8_macro_f1_sd']], fmt='o', mfc=color, mec=color,
                    ecolor=color, capsize=3, markersize=8, zorder=3)
    for base, style in (('tfidf_logreg', '--'), ('tfidf_svc', ':')):
        v = tmain.loc[base, 'test_macro_f1_mean']
        ax.axhline(v, color=gray, linestyle=style, linewidth=1.0)
        ax.text(9.6, v + 0.0012, 'TF-IDF + ' + ('logistic regression' if base.endswith('logreg') else 'linear SVM'),
                ha='left', va='bottom', fontsize=8.5, color=gray)
    ax.text(250, 0.7525, 'Teacher', ha='center', fontsize=9.5)
    ax.text(300, 0.7275, '6-layer student', ha='center', fontsize=9.5, color=c_s6)
    ax.text(27, 0.7292, 'Ultra-light student', ha='center', fontsize=9.5, color=c_lite)
    ax.plot([], [], 'o', mfc='white', mec=gray, markersize=7, label='FP32')
    ax.plot([], [], 'o', mfc=gray, mec=gray, markersize=7, label='INT8')
    ax.set_xscale('log')
    ax.set_xlim(9, 700)
    ax.set_xticks([10, 20, 50, 100, 200, 500])
    ax.set_xticklabels(['10', '20', '50', '100', '200', '500'])
    ax.set_ylim(0.66, 0.758)
    ax.set_xlabel('Model size (MB)')
    ax.set_ylabel('Test Macro-F1 (mean ± SD)')
    ax.legend(frameon=False, loc='center', bbox_to_anchor=(0.33, 0.30), fontsize=9.5)
    fig.tight_layout()
    save_fig(fig, out, 'fig_size_accuracy.png')

    # Gambar: perbandingan berpasangan antar seed
    panels = [('s6_kd', 's6_van', '6-layer, teacher init. (n = 10)', 'KD', 'hard labels'),
              ('s6g_kd', 's6g_van', '6-layer, generic init. (n = 5)', 'KD', 'hard labels'),
              ('lite_kd', 'lite_van', 'Ultra-light (n = 5)', 'KD', 'hard labels'),
              ('lite_kd', 's6_kd', 'Ultra-light vs 6-layer, both KD (n = 5)', 'ultra-light', '6-layer')]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.8))
    for ax, (fa, fb, title, la, lb) in zip(axes.ravel(), panels):
        a, b = seed_values(fa), seed_values(fb)
        seeds = sorted(set(a) & set(b))
        for s in seeds:
            ax.plot([0, 1], [a[s], b[s]], color='#9A9A9A', linewidth=0.8, marker='o', markersize=3.5, zorder=2)
        r = S[(S['a'] == fa) & (S['b'] == fb) & (S['metric'] == 'test')].iloc[0]
        ax.set_xticks([0, 1])
        ax.set_xticklabels([la, lb])
        ax.set_xlim(-0.35, 1.35)
        lo = min(min(a.values()), min(b.values()))
        hi = max(max(a.values()), max(b.values()))
        ax.set_ylim(lo - 0.004, hi + 0.012)
        ax.set_ylabel('Test Macro-F1')
        ax.set_title('%s\nΔ = %+.4f, 95%% CI [%+.4f, %+.4f]' % (title, r['diff'], r['ci95_lo'], r['ci95_hi']), fontsize=9.5)
    fig.tight_layout()
    save_fig(fig, out, 'fig_paired_seeds.png')

    # Gambar: kurva validasi rata-rata per epoch
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for fam, color, style, lab in (('teacher', c_teacher, '-', 'Teacher'), ('s6_kd', c_s6, '-', '6-layer, KD'),
                                   ('s6_van', c_s6, '--', '6-layer, hard labels'), ('lite_kd', c_lite, '-', 'Ultra-light, KD'),
                                   ('lite_van', c_lite, '--', 'Ultra-light, hard labels')):
        c = CV[CV['family'] == fam]
        ax.plot(c['epoch'], c['val_macro_f1_mean'], style, color=color, marker='o', markersize=3.5, linewidth=1.1, label=lab)
        ax.fill_between(c['epoch'], c['val_macro_f1_mean'] - c['val_macro_f1_sd'], c['val_macro_f1_mean'] + c['val_macro_f1_sd'],
                        color=color, alpha=0.12, linewidth=0)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Validation Macro-F1 (mean ± SD)')
    ax.legend(frameon=False, fontsize=9, loc='lower right')
    fig.tight_layout()
    save_fig(fig, out, 'fig_learning_curves.png')

    # Gambar: heatmap alpha x T (6-layer KD, validasi)
    grid = np.array([[SE[(SE['model'] == '6-layer KD') & (SE['factor'] == 'alpha x T') & (SE['value'] == 'a=%s, T=%s' % (a, t))]['val_macro_f1'].iloc[0]
                      for t in ('1', '2', '4')] for a in ('0.25', '0.5', '0.75')])
    fig, ax = plt.subplots(figsize=(3.9, 3.2))
    im = ax.imshow(grid, cmap='viridis', vmin=grid.min() - 0.004, vmax=grid.max() + 0.004)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, '%.4f' % grid[i, j], ha='center', va='center', color='white' if grid[i, j] < grid.mean() else 'black', fontsize=9.5)
    ax.add_patch(plt.Rectangle((1 - 0.5, 1 - 0.5), 1, 1, fill=False, edgecolor='#E69F00', linewidth=2.2))
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['1', '2', '4'])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['0.25', '0.5', '0.75'])
    ax.set_xlabel('Temperature T')
    ax.set_ylabel('Distillation weight α')
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('Validation Macro-F1')
    fig.tight_layout()
    save_fig(fig, out, 'fig_sensitivity_alpha_T.png')

    # Gambar: data efficiency
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    xs = DE['train_rows'].values
    ax.errorbar(xs, DE['kd_mean'], yerr=DE['kd_sd'], fmt='o-', color=c_s6, capsize=3, markersize=5, label='KD')
    ax.errorbar(xs, DE['hard_mean'], yerr=DE['hard_sd'], fmt='s--', color=gray, capsize=3, markersize=5, label='Hard labels only')
    for i, (fam_kd, fam_van) in enumerate((('de25_s6_kd', 'de25_s6_van'), ('de50_s6_kd', 'de50_s6_van'), ('s6_kd', 's6_van'))):
        for s in (42, 43, 44):
            ax.plot([xs[i]] * 2, [M['%s_sd%d' % (fam_kd, s)]['test']['macro_f1'], M['%s_sd%d' % (fam_van, s)]['test']['macro_f1']],
                    color='#BBBBBB', linewidth=0.7, zorder=1)
    ax.set_xscale('log')
    ax.set_xticks(sorted(xs))
    ax.set_xticklabels(['%d\n(%d%%)' % (n, f) for n, f in sorted(zip(xs, DE['fraction_pct']))])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(2000, 14000)
    ax.set_ylim(0.695, 0.735)
    ax.set_xlabel('Training tweets')
    ax.set_ylabel('Test Macro-F1 (mean ± SD, 3 seeds)')
    ax.legend(frameon=False, fontsize=9.5, loc='upper left')
    fig.tight_layout()
    save_fig(fig, out, 'fig_data_efficiency.png')

    # Gambar: F1 per label
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(labels))
    width = 0.2
    for k, (fam, color, hatch) in enumerate((('tfidf_logreg', '#BBBBBB', ''), ('teacher', c_teacher, ''), ('s6_kd', c_s6, ''), ('lite_kd', c_lite, ''))):
        v = PL[PL['family'] == fam].set_index('label').loc[labels]
        ax.bar(x + (k - 1.5) * width, v['f1_mean'], width, color=color, label=LABELS[fam].split(',')[0].replace('Teacher: ', '').replace('Student ', ''),
               yerr=v['f1_sd'].fillna(0), capsize=1.5, error_kw={'linewidth': 0.7})
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('Test F1 per label (mean ± SD)')
    ax.legend(frameon=False, fontsize=9, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save_fig(fig, out, 'fig_per_label_f1.png')

    with open(os.path.join(out, 'analysis_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(_log) + '\n')
    say('== selesai: tabel dan figur ditulis ke %s' % out)


if __name__ == '__main__':
    main()
