"""Ringkas hasil benchmark Android (results_v2/<profil>_run<N>.txt) menjadi CSV.

Berkas mentah ditarik dari perangkat: tiap peluncuran aplikasi menulis ulang results.txt
dengan satu baris RESULT|... per model. Nama berkas lokal: <profil>_run<N>.txt, logcat
kekannya <profil>_run<N>_logcat.txt.

Bila ada host_load.txt (beban CPU host tiap 10 detik; opsi --host-load), tiap baris hasil
diberi rata-rata beban host selama model itu diukur. Latensi emulator dipengaruhi beban host,
jadi ringkasan sebaiknya hanya memakai run dengan host tenang (--select).

Berkas exclusions.csv (profil,run,model,alasan) mengeluarkan baris tertentu dari ringkasan beserta
alasannya, mis. pengukuran yang terganggu pembatasan termal. Model '*' berarti semua model run itu.

Pemakaian (dari akar repo):
    python -I android_benchmark/parse_results.py --in android_benchmark/results_v2 --select low=4-8
"""
import argparse
import csv
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RESULT = re.compile(
    r'^RESULT\|(?P<model>[^|]+)\|(?P<size_mb>[\d.]+)\|(?P<mean_ms>[\d.]+)\|'
    r'(?P<median_ms>[\d.]+)\|(?P<min_ms>[\d.]+)\|(?P<max_ms>[\d.]+)\|'
    r'(?P<pss_mb>[\d.]+)\|(?P<java_mb>[\d.]+)$'
)
HEADER = re.compile(r'^---- (?P<model>\S+) \((?P<size>[\d.]+) MB\) ----$')
LOAD = re.compile(r'^load_ms=(?P<ms>\d+)$')
NAME = re.compile(r'^(?P<profil>[a-z0-9]+)_run(?P<run>\d+)\.txt$')
LOG_LINE = re.compile(r'^\d\d-\d\d (?P<h>\d\d):(?P<m>\d\d):(?P<s>\d\d)\.\d+\s+\d+\s+\d+\s+\w\s+MJI_BENCH: (?P<msg>.*)$')
HOST_SAMPLE = re.compile(r'^(?P<h>\d\d):(?P<m>\d\d):(?P<s>\d\d) (?P<val>[\d.]+)$')
NUMS = ('size_mb', 'mean_ms', 'median_ms', 'min_ms', 'max_ms', 'pss_mb', 'java_mb')

FIELDS = ['profil', 'run', 'model'] + list(NUMS) + ['load_ms', 'host_cpu_pct_mean']


def parse_file(path):
    """Kembalikan (profil, baris hasil) dari satu berkas; gagal kalau formatnya tidak utuh."""
    m = NAME.match(path.name)
    profil, run = m.group('profil'), int(m.group('run'))
    rows, cur = [], None
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        h = HEADER.match(line)
        if h:
            cur = {'profil': profil, 'run': run, 'model': h.group('model'), 'size_mb': float(h.group('size'))}
            continue
        if cur is None:
            continue
        l = LOAD.match(line)
        if l:
            cur['load_ms'] = int(l.group('ms'))
        r = RESULT.match(line)
        if r:
            vals = {k: float(r.group(k)) for k in NUMS}
            if r.group('model') != cur['model'] or abs(vals['size_mb'] - cur['size_mb']) > 0.05:
                raise SystemExit('baris RESULT tidak cocok dengan kepala model di %s: %s' % (path.name, line))
            cur.update(vals)
            rows.append(cur)
            cur = None
    if cur is not None:
        raise SystemExit('model %s di %s tidak punya baris RESULT' % (cur['model'], path.name))
    return profil, rows


def windows(path):
    """Interval pengukuran tiap model (detik sejak tengah malam): dari kepala model sampai baris RESULT."""
    out, cur, t0 = {}, None, None
    if not path.exists():
        return out
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        m = LOG_LINE.match(line.strip())
        if not m:
            continue
        t = int(m.group('h')) * 3600 + int(m.group('m')) * 60 + int(m.group('s'))
        msg = m.group('msg').strip()
        h = HEADER.match(msg)
        if h:
            cur, t0 = h.group('model'), t
        r = RESULT.match(msg)
        if r and cur == r.group('model'):
            out[cur] = (t0, t)
    return out


def load_host(path):
    """Daftar (detik, beban CPU host %) dari pencatat beban; kosong bila tidak ada."""
    if path is None or not path.exists():
        return []
    out = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        m = HOST_SAMPLE.match(line.strip())
        if m:
            out.append((int(m.group('h')) * 3600 + int(m.group('m')) * 60 + int(m.group('s')), float(m.group('val'))))
    return out


def host_mean(host, window):
    if not window:
        return float('nan')
    vals = [v for t, v in host if window[0] <= t <= window[1]]
    return statistics.mean(vals) if vals else float('nan')


def parse_select(texts):
    """'low=4-8' -> {'low': {4, ..., 8}}; rentang dan daftar koma diperbolehkan."""
    sel = defaultdict(set)
    for t in texts:
        profil, _, spec = t.partition('=')
        for part in spec.split(','):
            a, _, b = part.partition('-')
            sel[profil].update(range(int(a), int(b or a) + 1))
    return sel


def load_exclusions(path):
    """{(profil, run, model atau '*'): alasan} dari exclusions.csv; kosong bila berkasnya tidak ada."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            out[(row['profil'].strip(), int(row['run']), row['model'].strip())] = row['alasan'].strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', default='android_benchmark/results_v2')
    ap.add_argument('--out', dest='out', default=None)
    ap.add_argument('--host-load', dest='host', default=None,
                    help='berkas pencatat beban host (default: <in>/host_load.txt bila ada)')
    ap.add_argument('--select', action='append', default=[],
                    help='run yang dipakai di ringkasan, mis. low=4-8 (boleh diulang; default: semua)')
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out or a.src)
    host = load_host(Path(a.host) if a.host else src / 'host_load.txt')
    excl = load_exclusions(src / 'exclusions.csv')

    files = sorted((p for p in src.iterdir() if NAME.match(p.name)),
                   key=lambda p: (p.name.split('_run')[0], int(p.name.split('_run')[1][:-4])))
    rows, win = [], {}
    for p in files:
        profil, r = parse_file(p)
        w = windows(p.with_name(p.stem + '_logcat.txt'))
        win.update({(profil, x['run'], x['model']): w.get(x['model']) for x in r})
        for x in r:
            x['host_cpu_pct_mean'] = host_mean(host, win[(profil, x['run'], x['model'])])
        rows += r
    if not rows:
        raise SystemExit('tidak ada berkas <profil>_run<N>.txt di %s' % src)

    # run yang tidak memuat semua model dianggap gagal dan tidak dipakai
    by_run = defaultdict(list)
    for r in rows:
        by_run[(r['profil'], r['run'])].append(r)
    models = sorted({r['model'] for r in rows})
    bad = {k for k, v in by_run.items() if sorted(x['model'] for x in v) != models}
    if bad:
        print('dilewati (tidak semua model selesai): %s' % sorted(bad), file=sys.stderr)
    rows = [r for r in rows if (r['profil'], r['run']) not in bad]
    by_run = {k: v for k, v in by_run.items() if k not in bad}

    for r in rows:
        r['alasan'] = excl.get((r['profil'], r['run'], r['model']), excl.get((r['profil'], r['run'], '*'), ''))

    use = parse_select(a.select)

    def used(r):
        return (not use or r['run'] in use.get(r['profil'], set())) and not r['alasan']

    for r in rows:
        r['dipakai'] = int(used(r))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'benchmark_v2_runs.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + ['dipakai', 'alasan'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in FIELDS + ['dipakai', 'alasan']})

    print('%-6s %3s %9s %13s %8s' % ('profil', 'run', 'lama (s)', 'beban host %', 'dipakai'))
    for (profil, run), g in sorted(by_run.items()):
        ws = [win[(profil, run, x['model'])] for x in g if win.get((profil, run, x['model']))]
        lama = max(e for _, e in ws) - min(s for s, _ in ws) if ws else float('nan')
        load = statistics.mean(x['host_cpu_pct_mean'] for x in g) if ws else float('nan')
        print('%-6s %3d %9.0f %13s %8s' % (
            profil, run, lama, '%.0f' % load if load == load else 'tidak ada', 'ya' if used(g[0]) else 'tidak'))
    for r in rows:
        if r['alasan']:
            print('dikeluarkan: %s run %d %-24s median %6.0f ms  %s' % (
                r['profil'], r['run'], r['model'], r['median_ms'], r['alasan']))

    groups = defaultdict(list)
    for r in rows:
        if used(r):
            groups[(r['profil'], r['model'])].append(r)
    agg = []
    for (profil, model), g in sorted(groups.items()):
        med = [x['median_ms'] for x in g]
        load = [x['load_ms'] for x in g if 'load_ms' in x]
        hm = [x['host_cpu_pct_mean'] for x in g if x['host_cpu_pct_mean'] == x['host_cpu_pct_mean']]
        agg.append({
            'profil': profil, 'model': model, 'n_runs': len(g), 'runs': ';'.join(str(x['run']) for x in g),
            'size_mb': g[0]['size_mb'],
            'load_ms_med': statistics.median(load) if load else '',
            'mean_ms_med': statistics.median(x['mean_ms'] for x in g),
            'median_ms_med': statistics.median(med),
            'median_ms_min': min(med), 'median_ms_max': max(med),
            'min_ms': min(x['min_ms'] for x in g), 'max_ms': max(x['max_ms'] for x in g),
            'pss_mb_med': statistics.median(x['pss_mb'] for x in g),
            'java_mb_med': statistics.median(x['java_mb'] for x in g),
            'host_cpu_pct_med': round(statistics.median(hm), 1) if hm else '',
        })
    cols = list(agg[0].keys())
    with open(out / 'benchmark_v2_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(agg)

    print()
    print('%-5s %-24s %3s %7s %8s %20s %6s %6s %7s' % (
        'profil', 'model', 'n', 'MB', 'load', 'median ms [rentang]', 'min', 'max', 'PSS'))
    for x in agg:
        print('%-5s %-24s %3d %7.1f %8.0f %13.1f [%4.0f-%4.0f] %6.0f %6.0f %7.1f' % (
            x['profil'], x['model'], x['n_runs'], x['size_mb'], x['load_ms_med'], x['median_ms_med'],
            x['median_ms_min'], x['median_ms_max'], x['min_ms'], x['max_ms'], x['pss_mb_med']))
    print('tulis: %s' % (out / 'benchmark_v2_summary.csv'))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
