#!/usr/bin/env python3
"""Versi skrip dari MJI_Revision_Experiments.ipynb (dibangun otomatis dari notebook; jangan diedit manual).
Menjalankan semua cell kode notebook secara berurutan tanpa Jupyter. Hasil tiap run tersimpan ke folder
hasil, dan run yang sudah selesai dilewati, jadi skrip ini aman dijalankan ulang setelah gangguan.

Pemakaian (lihat README.md):
    python run_experiments.py
Pengaturan memakai nilai di bagian KONFIGURASI di bawah, kecuali ditimpa variabel lingkungan:
    MJI_SMOKE=1|0         uji cepat atau run sesungguhnya
    MJI_PACKAGES=A,B,C,D  paket yang dijalankan
    MJI_OUT=<folder>      folder hasil (bawaan ./revision_v2; uji cepat ./revision_v2_smoke)
    MJI_NO_PIP=1          lewati pemasangan paket di awal
    MJI_SCRIPT=1          tanpa progress bar (untuk log)

Cara pakai termudah: ./run_wsl.sh smoke  lalu  ./run_wsl.sh run
"""


# >>>>>>>> CELL 1 dari 11 <<<<<<<<

# ============================================================
# CELL 1: Lingkungan, dependensi, Google Drive, folder hasil
# ============================================================
import os, sys, subprocess, platform

# Hanya memasang paket yang belum ada (tanpa -U, supaya versi yang terpasang tidak berubah).
if os.environ.get('MJI_NO_PIP', '0') != '1':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                    'transformers', 'scikit-learn', 'onnx', 'onnxruntime', 'onnxscript', 'accelerate',
                    'kagglehub', 'pandas', 'scipy'], check=False)

import torch
print('Python  :', platform.python_version())
print('PyTorch :', torch.__version__, '| CUDA:', torch.version.cuda)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    _p = torch.cuda.get_device_properties(0)
    print('GPU     : %s | VRAM %.1f GB' % (_p.name, _p.total_memory / 1024**3))
else:
    print('>>> PERINGATAN: GPU tidak terdeteksi; pelatihan akan berjalan di CPU (sangat lambat, berminggu-minggu).')
    print('>>> Di Colab: Runtime > Change runtime type > GPU (L4 atau T4).')
    print('>>> Di komputer sendiri (WSL/Linux): pastikan nvidia-smi berjalan di terminal yang sama,')
    print('>>>     lalu jalankan check_env.py; bila CUDA tersedia di nvidia-smi tetapi tidak di sini,')
    print('>>>     pasang ulang torch sesuai kartu grafis (lihat README bagian "GPU tidak terdeteksi").')

GDRIVE_DIR = None
try:
    from google.colab import drive
    drive.mount('/content/drive')
    GDRIVE_DIR = '/content/drive/MyDrive/MJI2627'
    os.makedirs(GDRIVE_DIR, exist_ok=True)
    print('Google Drive ter-mount:', GDRIVE_DIR)
except ImportError:
    print('Bukan Colab: hasil disimpan di folder lokal (lihat CELL 2).')
except Exception as e:
    print('>>> PERINGATAN: Google Drive gagal di-mount (%s).' % str(e)[:120])
    print('>>> Hasil akan disimpan LOKAL dan hilang saat sesi berakhir.')


# >>>>>>>> CELL 2 dari 11 <<<<<<<<

# ============================================================
# CELL 2: KONFIGURASI - satu-satunya cell yang perlu Anda ubah
# ============================================================
import os

# ---------------- pengaturan Anda ----------------
# True  = uji cepat: data kecil, 1 epoch, hanya seed 42, model asli (sekitar 5-10 menit).
#         Tujuannya memastikan seluruh jalur kode berjalan dan mengukur kecepatan pelatihan.
# False = run sesungguhnya.
SMOKE_TEST = True
# Paket yang dijalankan:
#   A = inti (5 seed x 7 model)        B = 5 seed tambahan untuk KD vs vanilla (total n = 10)
#   C = sensitivitas alpha/T/lr/layer  D = opsional (data-efficiency, alpha/T ultra-light)
#   R = uji ketahanan batas epoch: 5 model utama x 5 seed dengan MAX_EPOCHS lain. Hanya untuk
#       `run_wsl.sh smoke16` / `run16`, karena harus memakai folder hasil sendiri (nama run-nya
#       sama dengan paket A).
PACKAGES = ['A', 'B', 'C']
# Perkiraan tarif compute unit Colab per jam (L4 menurut tabel pihak ketiga). Ganti sesuai tarif
# yang tampil di menu Runtime Colab. Hanya dipakai untuk proyeksi biaya.
CU_PER_HOUR = 1.71

# ---------------- jangan ubah bagian di bawah ini ----------------
# Tiga baris berikut hanya dipakai oleh pengujian otomatis notebook ini; abaikan.
SMOKE_TEST = bool(int(os.environ.get('MJI_SMOKE', '1' if SMOKE_TEST else '0')))
PACKAGES = [p.strip().upper() for p in os.environ.get('MJI_PACKAGES', ','.join(PACKAGES)).split(',') if p.strip()]
CU_PER_HOUR = float(os.environ.get('MJI_CU', str(CU_PER_HOUR)))
assert set(PACKAGES) <= {'A', 'B', 'C', 'D', 'R'}, 'PACKAGES hanya boleh berisi A, B, C, D, R'
DEV_TINY = bool(int(os.environ.get('MJI_TINY', '0')))          # khusus pengembangan: model mini acak
SMOKE_SEEDS = [int(s) for s in os.environ.get('MJI_SMOKE_SEEDS', '42').split(',') if s.strip()]
DEV_SEEDS = [int(s) for s in os.environ.get('MJI_SEEDS', '').split(',') if s.strip()]   # khusus pengembangan

SEEDS_MAIN  = [42, 43, 44, 45, 46]   # paket A
SEEDS_EXTRA = [47, 48, 49, 50, 51]   # paket B
SENS_SEED   = 42                    # paket C dan D

# ---- data dan pelatihan ----
MAX_LEN, BATCH_SIZE, VAL_BATCH = 128, 32, 64
MAX_EPOCHS, PATIENCE = 8, 2
# Batas epoch boleh diubah hanya lewat MJI_MAX_EPOCHS (dipakai paket R), agar protokol utama tidak
# berubah tanpa sengaja. Nilai tersimpan di metrics.json tiap run.
MAX_EPOCHS = int(os.environ.get('MJI_MAX_EPOCHS', MAX_EPOCHS))
assert MAX_EPOCHS >= 2, 'MAX_EPOCHS terlalu kecil'
if 'R' in PACKAGES:
    assert set(PACKAGES) == {'R'}, 'Paket R hanya boleh dijalankan sendiri: nama run-nya sama dengan paket A.'
    assert MAX_EPOCHS != 8, 'Paket R hanya berguna dengan batas epoch lain: set MJI_MAX_EPOCHS, misalnya 16.'
    assert os.environ.get('MJI_OUT', '').strip(), (
        'Paket R wajib memakai folder hasil sendiri: set MJI_OUT, misalnya ./revision_v2_ep16. '
        'Jalankan lewat run_wsl.sh smoke16 / run16.')
LR_TEACHER = 2e-5     # teacher dan student 6-layer
LR_LITE    = 1e-4     # student ultra-light
ALPHA, T_S6, T_LITE = 0.5, 2.0, 3.0
DISTILL_LAYERS = [0, 2, 4, 6, 8, 10]
THRESH_GRID = [round(0.05 * k, 2) for k in range(1, 20)]
SPLIT_SEED  = 42      # split data tetap untuk semua run
BASELINE_SEED = 42   # LinearSVC (liblinear) memakai RNG; dibuat tetap agar baseline dapat direproduksi

# ---- paket C: sensitivitas (seed 42; keputusan diambil dari METRIK VALIDASI) ----
# Semua dijalankan pada konfigurasi utama model yang bersangkutan (KD), karena itulah yang dilaporkan.
SENS_ALPHA    = [0.25, 0.5, 0.75]
SENS_T        = [1.0, 2.0, 4.0]
SENS_LAYERS   = [2, 4]
SENS_LR_LITE  = [2e-5, 5e-5, 2e-4]   # 2e-4: sisi atas dari lr utama 1e-4
SENS_LR_S6    = [1e-5, 5e-5]

# ---- paket D: opsional ----
DE_FRACTIONS, DE_SEEDS = [0.25, 0.5], [42, 43, 44]
# (alpha, T) untuk student ultra-light: satu faktor diubah, faktor lain tetap pada nilai utama
SENS_LITE_GRID = [(0.25, T_LITE), (0.75, T_LITE)] + [(ALPHA, 2.0), (ALPHA, 4.0)]

# ---- model dan data ----
TEACHER_NAME = 'indobenchmark/indobert-base-p1'
LITE_NAME    = 'indobenchmark/indobert-lite-base-p1'
DATA_URL = ('https://raw.githubusercontent.com/okkyibrohim/'
            'id-multi-label-hate-speech-and-abusive-language-detection/'
            'master/re_dataset.csv')

# ---- output ----
_out = os.environ.get('MJI_OUT', '')
BASE_OUT_DIR = _out if _out else ((GDRIVE_DIR + '/revision_v2') if GDRIVE_DIR else './revision_v2')
OUT_DIR = BASE_OUT_DIR + '_smoke' if SMOKE_TEST else BASE_OUT_DIR
# Run yang file ONNX-nya disimpan untuk benchmark HP (seed 42).
EXPORT_RUNS = set() if SMOKE_TEST else {'teacher_sd42', 's6_kd_sd42', 'lite_kd_sd42'}
# Bobot teacher yang tetap disimpan di Drive (500 MB per seed). Yang lain dihapus setelah
# seluruh student-nya selesai.
KEEP_TEACHER_WEIGHTS = [42]
HF_TOKEN = ''   # opsional: token huggingface.co bila unduhan model ditolak (HTTP 429)

RUNS_DIR    = os.path.join(OUT_DIR, 'runs')
TEACHER_DIR = os.path.join(OUT_DIR, 'teachers')
EXPORT_DIR  = os.path.join(OUT_DIR, 'export')
SUMMARY_DIR = os.path.join(OUT_DIR, 'summary')
for _d in (OUT_DIR, RUNS_DIR, TEACHER_DIR, EXPORT_DIR, SUMMARY_DIR):
    os.makedirs(_d, exist_ok=True)
if HF_TOKEN:
    os.environ['HF_TOKEN'] = HF_TOKEN

print('Output   :', OUT_DIR)
print('Paket    :', PACKAGES, '| SMOKE_TEST =', SMOKE_TEST, '| DEV_TINY =', DEV_TINY, '| batas epoch =', MAX_EPOCHS)
print('GPU      :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')


# >>>>>>>> CELL 3 dari 11 <<<<<<<<

# ============================================================
# CELL 3: Reproduksibilitas, logging, pemuatan model yang tahan gangguan
# ============================================================
import re, json, time, random, shutil, glob, platform, traceback
from datetime import datetime
import numpy as np
import pandas as pd
import scipy
import sklearn
import transformers

try:
    import tokenizers as _tokenizers
    _TOK_VER = _tokenizers.__version__
except Exception:
    _TOK_VER = 'n/a'
try:
    import onnx
    import onnxruntime as _ort
    _ORT_VER = _ort.__version__
    _ONNX_VER = getattr(onnx, '__version__', 'n/a')
except Exception:
    _ORT_VER = 'n/a'
    _ONNX_VER = 'n/a'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


VERSIONS = {
    'python': platform.python_version(),
    'platform': platform.platform(),
    'torch': torch.__version__,
    'cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    'transformers': transformers.__version__,
    'tokenizers': _TOK_VER,
    'scikit_learn': sklearn.__version__,
    'numpy': np.__version__,
    'pandas': pd.__version__,
    'scipy': scipy.__version__,
    'onnxruntime': _ORT_VER,
    'onnx': _ONNX_VER,
}
# VERSIONS ikut disimpan di setiap run (CELL 5 dan 7), sehingga hasil yang digabung dari beberapa
# mesin atau beberapa sesi tetap bisa ditelusuri asal lingkungannya.
print(json.dumps(VERSIONS, indent=1))
with open(os.path.join(OUT_DIR, 'versions.json'), 'w', encoding='utf-8') as _f:
    json.dump(VERSIONS, _f, indent=1)
# Daftar lengkap paket terpasang, untuk tabel versi pustaka di naskah dan requirements.txt.
import importlib.metadata as _md
with open(os.path.join(OUT_DIR, 'packages.txt'), 'w', encoding='utf-8') as _f:
    _f.write('\n'.join(sorted({'%s==%s' % (d.metadata['Name'], d.version)
                               for d in _md.distributions() if d.metadata['Name']})) + '\n')

LOG_PATH = os.path.join(OUT_DIR, 'runs.log')


def log(msg):
    """Cetak ke layar dan catat ke runs.log (bertahan antar sesi)."""
    line = '[%s] %s' % (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_hf(fn, *args, **kwargs):
    """Pemuatan dari Hugging Face dengan 3 percobaan (unduhan bisa gagal atau dibatasi)."""
    last = None
    for attempt in range(1, 4):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last = e
            log('  pemuatan gagal (percobaan %d/3): %s' % (attempt, str(e)[:160]))
            time.sleep(10 * attempt)
    raise last


log('Notebook dimulai | output: %s' % OUT_DIR)


# >>>>>>>> CELL 4 dari 11 <<<<<<<<

# ============================================================
# CELL 4: Data - pemuatan, preprocessing, duplikat, split, tokenizer
# ============================================================
import hashlib
from torch.utils.data import Dataset, DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, BertTokenizer
transformers.logging.set_verbosity_error()


# ---------- 1) Muat dataset ----------
def load_dataset_df():
    try:
        # CSV tidak valid UTF-8 di beberapa baris: byte rusak diganti U+FFFD, sedangkan
        # karakter non-ASCII yang sah (emoji dsb.) tetap terbaca benar.
        return pd.read_csv(DATA_URL, encoding='utf-8', encoding_errors='replace')
    except Exception as e:
        log('Unduhan GitHub gagal (%s) -> fallback kagglehub' % str(e)[:120])
        import kagglehub
        path = kagglehub.dataset_download(
            'ilhamfp31/indonesian-abusive-and-hate-speech-twitter-text')
        csvs = sorted(glob.glob(os.path.join(path, '**', '*.csv'), recursive=True))
        return pd.read_csv(csvs[0], encoding='ISO-8859-1')


df = load_dataset_df()
df.columns = [c.strip() for c in df.columns]
df = df.dropna(subset=['Tweet']).reset_index(drop=True)
LABEL_COLS = [c for c in df.columns if c != 'Tweet']
NUM_LABELS = len(LABEL_COLS)
df[LABEL_COLS] = df[LABEL_COLS].astype(int)
log('dataset: %d baris, %d label' % (len(df), NUM_LABELS))


# ---------- 2) Pembersihan teks ----------
_RE_ESC = re.compile(r'\\[nrt]')            # escape literal \n \r \t
_RE_HEX = re.compile(r'\\x[0-9a-fA-F]{2}')  # escape literal \xHH
_RE_RT  = re.compile(r'(^|\s)RT(\s|$)')     # penanda retweet


def clean_text(t):
    t = str(t).strip('"\'')
    t = _RE_ESC.sub(' ', t)
    t = _RE_HEX.sub(' ', t)
    t = _RE_RT.sub(' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def norm_key(t):
    """Kunci duplikat: huruf kecil, kata 'user' dibuang, semua bukan-alfanumerik dibuang."""
    t = re.sub(r'\buser\b', ' ', clean_text(t).lower())
    t = re.sub(r'[^a-z0-9]+', ' ', t)
    return t.strip()


df['clean'] = df['Tweet'].apply(clean_text)
_nk = df['Tweet'].apply(norm_key).tolist()
# Teks yang kosong setelah normalisasi bukan duplikat satu sama lain, jadi diberi kunci unik.
df['gkey'] = [k if k else '__row_%d__' % i for i, k in enumerate(_nk)]


# ---------- 3) Statistik duplikat ----------
_gsize = df.groupby('gkey', sort=False).size()
_dup = _gsize[_gsize >= 2]
_conflict = 0
for _k in _dup.index:
    _sub = df.loc[df['gkey'] == _k, LABEL_COLS].values
    _conflict += int(not (_sub == _sub[0]).all())
DUP_STATS = {
    'rows': int(len(df)),
    'unique_groups': int(len(_gsize)),
    'duplicate_groups': int(len(_dup)),
    'rows_in_duplicate_groups': int(_dup.sum()),
    'redundant_rows': int(_dup.sum() - len(_dup)),
    'largest_group': int(_gsize.max()),
    'groups_with_conflicting_labels': int(_conflict),
    'exact_duplicate_rows_after_cleaning': int(df.duplicated('clean').sum()),
}
log('duplikat: %s' % DUP_STATS)


# ---------- 4) Split 80/10/10 ----------
def iterative_stratification(Y, props, seed):
    """Iterative stratification untuk data multi-label (Sechidis, Tsoumakas & Vlahavas, 2011),
    dengan dua perubahan agar ukuran split tetap 80/10/10 pada data ini:
      (1) contoh tanpa label dibagi ke fold menurut sisa kapasitas RELATIF (bukan absolut);
      (2) contoh berlabel hanya boleh masuk ke fold yang ukuran targetnya belum tercapai.
    Tanpa (1), seluruh tweet netral (5.856 baris) masuk ke fold terbesar (train) karena sisa
    kapasitas absolut train selalu paling besar, sehingga validasi/test hanya berisi tweet positif
    (prevalensi HS 1.8x lipat) dan hanya 5.6% data. Hasilnya diperiksa MAX_PREV_DEV di bawah.
    Y: matriks biner (jumlah contoh, jumlah label). Mengembalikan daftar indeks per fold."""
    rng = np.random.RandomState(seed)
    Y = np.asarray(Y, dtype=int)
    n, L = Y.shape
    F = len(props)
    folds = [[] for _ in range(F)]
    left = Y.astype(bool).copy()
    target = np.array(props, dtype=float) * n                      # target contoh per fold
    target_lbl = np.array(props, dtype=float)[:, None] * Y.sum(0)[None, :]
    assigned = np.zeros(F)
    assigned_lbl = np.zeros((F, L))

    def rel_cap():
        return (target - assigned) / target                       # sisa kapasitas relatif tiap fold

    # Langkah 1: contoh tanpa label positif -> fold dengan sisa kapasitas relatif terbesar.
    for i in rng.permutation(np.where(~left.any(1))[0]):
        f = int(np.argmax(rel_cap()))
        folds[f].append(int(i))
        assigned[f] += 1
    # Langkah 2: label diproses dari yang terjarang; contoh ditempatkan di fold yang paling
    # kekurangan label tersebut (seri: sisa kapasitas relatif terbesar).
    for c in np.argsort(Y.sum(0), kind='stable'):
        rows = np.where(left[:, c])[0]
        rows = rows[rng.permutation(len(rows))]
        for i in rows:
            if not left[i, c]:
                continue   # sudah ditempatkan lewat label lain yang lebih jarang
            open_f = np.flatnonzero(rel_cap() > 0)
            if len(open_f) == 0:
                open_f = np.arange(F)
            want = (target_lbl[:, c] - assigned_lbl[:, c])[open_f]
            cands = open_f[want == want.max()]
            f = int(cands[np.argmax(rel_cap()[cands])]) if len(cands) > 1 else int(cands[0])
            folds[f].append(int(i))
            assigned[f] += 1
            assigned_lbl[f] += left[i]
            left[i] = False
    # Langkah 3: sisa contoh (pada data ini tidak ada, tetap dijaga).
    for i in rng.permutation(np.where(left.any(1))[0]):
        f = int(np.argmax(rel_cap()))
        folds[f].append(int(i))
        assigned[f] += 1
    return [np.array(sorted(x), dtype=int) for x in folds]


# Split dilakukan pada TINGKAT KELOMPOK: seluruh anggota kelompok duplikat masuk split yang sama.
_keys = df['gkey'].values
_u, _first, _inv = np.unique(_keys, return_index=True, return_inverse=True)
NG = len(_u)
Yg = np.zeros((NG, NUM_LABELS), dtype=int)
np.maximum.at(Yg, _inv, df[LABEL_COLS].values)
_rows_by_group = np.split(np.argsort(_inv, kind='stable'), np.cumsum(np.bincount(_inv))[:-1])
_folds_g = iterative_stratification(Yg, [0.8, 0.1, 0.1], SPLIT_SEED)


def _rows_of(gidx):
    if len(gidx) == 0:
        return np.array([], dtype=int)
    return np.sort(np.concatenate([_rows_by_group[g] for g in gidx]))


train_idx, val_idx, test_idx = (_rows_of(f) for f in _folds_g)

# Pemeriksaan kebocoran: tidak ada kelompok yang terpecah antar-split.
_kt, _kv, _ks = set(_keys[train_idx]), set(_keys[val_idx]), set(_keys[test_idx])
assert not (_kt & _kv) and not (_kt & _ks) and not (_kv & _ks), 'KEBOCORAN: kelompok duplikat terpecah antar-split'
assert len(train_idx) + len(val_idx) + len(test_idx) == len(df), 'Ada baris yang hilang saat split'

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)
y_train, y_val, y_test = (f[LABEL_COLS].values for f in (train_df, val_df, test_df))

# Pemeriksaan kualitas split: prevalensi tiap label di tiap split tidak boleh jauh menyimpang dari
# prevalensi keseluruhan, dan tweet tanpa label (netral) harus ikut di validasi dan test.
PREV = pd.DataFrame({'all': df[LABEL_COLS].mean(), 'train': train_df[LABEL_COLS].mean(),
                     'val': val_df[LABEL_COLS].mean(), 'test': test_df[LABEL_COLS].mean()})
PREV_DEV = (PREV[['train', 'val', 'test']].div(PREV['all'], axis=0) - 1).abs().max()
MAX_PREV_DEV = float(PREV_DEV.max())
NEUTRAL = {'all': int((df[LABEL_COLS].sum(axis=1) == 0).sum()),
           'train': int((y_train.sum(1) == 0).sum()), 'val': int((y_val.sum(1) == 0).sum()),
           'test': int((y_test.sum(1) == 0).sum())}
PREVALENCE = PREV.round(4)
SPLIT_INFO = {'rows': {'train': len(train_df), 'val': len(val_df), 'test': len(test_df)},
              'groups': {'train': len(_folds_g[0]), 'val': len(_folds_g[1]), 'test': len(_folds_g[2])},
              'neutral_rows': NEUTRAL, 'max_prevalence_dev': round(MAX_PREV_DEV, 4),
              'prevalence_dev_worst_label': str(PREV_DEV.idxmax())}
log('split (baris): train %d / val %d / test %d | (kelompok): %d / %d / %d | tanpa kebocoran kelompok'
    % (len(train_df), len(val_df), len(test_df), len(_folds_g[0]), len(_folds_g[1]), len(_folds_g[2])))
log('prevalensi label: simpangan relatif terbesar antar split %.1f%% (label %s) | tweet tanpa label: %s'
    % (100 * MAX_PREV_DEV, PREV_DEV.idxmax(), NEUTRAL))
print(PREVALENCE.to_string())
if not SMOKE_TEST:
    assert MAX_PREV_DEV < 0.15, ('SPLIT BURUK: prevalensi label %s menyimpang %.0f%% dari prevalensi keseluruhan. '
                                 'Berhenti dan periksa iterative_stratification.' % (PREV_DEV.idxmax(), 100 * MAX_PREV_DEV))
    assert min(NEUTRAL['val'], NEUTRAL['test']) > 0, 'SPLIT BURUK: tidak ada tweet netral di validasi/test'

_h = hashlib.sha256()
for _a in (train_idx, val_idx, test_idx):
    _h.update(_a.astype(np.int64).tobytes())
SPLIT_HASH = _h.hexdigest()[:16]
_sp = os.path.join(OUT_DIR, 'split_indices.json')
if os.path.exists(_sp):
    if json.load(open(_sp)).get('hash') != SPLIT_HASH:
        raise RuntimeError('Split berbeda dari sesi sebelumnya (%s vs %s). Jangan campur hasil dari '
                           'split berbeda: gunakan folder output baru.' %
                           (json.load(open(_sp)).get('hash'), SPLIT_HASH))
else:
    with open(_sp, 'w') as f:
        json.dump({'hash': SPLIT_HASH, 'split_seed': SPLIT_SEED, 'train': train_idx.tolist(),
                   'val': val_idx.tolist(), 'test': test_idx.tolist()}, f)
with open(os.path.join(OUT_DIR, 'dataset_stats.json'), 'w') as f:
    json.dump({'split_hash': SPLIT_HASH, 'split_seed': SPLIT_SEED, **SPLIT_INFO,
               'duplicates': DUP_STATS,
               'prevalence': {k: dict(v) for k, v in PREVALENCE.to_dict().items()}}, f, indent=1)
log('hash split: %s' % SPLIT_HASH)

if SMOKE_TEST:
    _r = np.random.RandomState(0)
    train_df = train_df.iloc[np.sort(_r.choice(len(train_df), min(1600, len(train_df)), replace=False))].reset_index(drop=True)
    val_df, test_df = val_df.iloc[:320].reset_index(drop=True), test_df.iloc[:320].reset_index(drop=True)
    y_train, y_val, y_test = (f[LABEL_COLS].values for f in (train_df, val_df, test_df))
    log('SMOKE: data dipotong -> train %d / val %d / test %d' % (len(train_df), len(val_df), len(test_df)))


# ---------- 5) Tokenizer + pemeriksaan wajib ----------
# Kedua model memakai tokenizer WordPiece (vocab.txt), jadi kelasnya disebutkan secara eksplisit.
# AutoTokenizer untuk model lite secara diam-diam mengembalikan tokenizer 5 token (repositorinya
# tidak punya file sentencepiece). Pemeriksaan di bawah mencegahnya.
TEACHER_REPO, LITE_REPO = TEACHER_NAME, LITE_NAME
tok_teacher = load_hf(BertTokenizer.from_pretrained, TEACHER_REPO)   # teacher dan student 6-layer
tok_lite = load_hf(BertTokenizer.from_pretrained, LITE_REPO)         # student ultra-light
CFG_TEACHER = load_hf(AutoConfig.from_pretrained, TEACHER_REPO)
CFG_LITE = load_hf(AutoConfig.from_pretrained, LITE_REPO)

if DEV_TINY:
    from transformers import BertConfig, AlbertConfig
    _tiny = os.path.join(OUT_DIR, '_tiny_models')
    os.makedirs(_tiny, exist_ok=True)

    def _mk_tiny(name, cfg, tok):
        d = os.path.join(_tiny, name)
        if not os.path.exists(os.path.join(d, 'config.json')):
            AutoModelForSequenceClassification.from_config(cfg).save_pretrained(d)
            try:
                tok.save_pretrained(d)
            except Exception:
                pass
        return d

    _common = dict(hidden_size=32, num_hidden_layers=12, num_attention_heads=2, intermediate_size=64,
                   max_position_embeddings=512, num_labels=NUM_LABELS,
                   problem_type='multi_label_classification')
    TEACHER_NAME = _mk_tiny('tiny_bert', BertConfig(vocab_size=len(tok_teacher), **_common), tok_teacher)
    LITE_NAME = _mk_tiny('tiny_albert', AlbertConfig(vocab_size=len(tok_lite), embedding_size=16, **_common), tok_lite)
    CFG_TEACHER = load_hf(AutoConfig.from_pretrained, TEACHER_NAME)
    CFG_LITE = load_hf(AutoConfig.from_pretrained, LITE_NAME)
    log('DEV_TINY: memakai model mini acak (hanya untuk menguji kode)')


def vocab_file_lines(repo_id):
    """Jumlah baris vocab.txt di repositori: pembanding yang tidak bergantung pada kelas tokenizer."""
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download(repo_id, 'vocab.txt'), encoding='utf-8') as f:
        return sum(1 for line in f if line.strip())


def check_tokenizer(tok, label, repo_id, n=1000):
    """Pemeriksaan wajib: isi tokenizer harus sama dengan vocab.txt dan hampir tidak ada [UNK].
    (Tokenizer yang tidak cocok tidak menimbulkan error: semua token hanya menjadi [UNK].)"""
    ids = tok(train_df['clean'].head(n).tolist(), max_length=MAX_LEN, truncation=True)['input_ids']
    flat = [t for s in ids for t in s]
    unk = sum(t == tok.unk_token_id for t in flat) / max(1, len(flat))
    n_file = vocab_file_lines(repo_id)
    assert abs(len(tok) - n_file) <= 1, (
        'TOKENIZER RUSAK: tokenizer %s berisi %d token tetapi vocab.txt-nya %d baris. Berhenti, periksa CELL 4.'
        % (label, len(tok), n_file))
    assert unk < 0.02, 'TOKENIZER RUSAK: laju [UNK] tokenizer %s = %.3f (batas 0.02).' % (label, unk)
    st = {'vocab_tokens': len(tok), 'vocab_file_lines': n_file, 'unk_rate': unk,
          'truncated_frac': float(np.mean([len(s) >= MAX_LEN for s in ids])),
          'mean_len': float(np.mean([len(s) for s in ids]))}
    log('tokenizer %-7s: %d token (vocab.txt %d baris) | laju [UNK] %.4f | terpotong di %d token: %.1f%% | OK'
        % (label, len(tok), n_file, unk, MAX_LEN, 100 * st['truncated_frac']))
    return st


TOKEN_STATS = {'teacher': check_tokenizer(tok_teacher, 'teacher', TEACHER_REPO),
               'lite': check_tokenizer(tok_lite, 'lite', LITE_REPO)}
with open(os.path.join(OUT_DIR, 'token_stats.json'), 'w') as f:
    json.dump(TOKEN_STATS, f, indent=1)


# ---------- 6) Dataset dan DataLoader ----------
class HateSpeechDataset(Dataset):
    """Jika tok_t diberikan, tiap contoh juga membawa tokenisasi untuk teacher
    (dipakai student ultra-light yang kosakatanya berbeda dari teacher)."""

    def __init__(self, frame, tok_s, tok_t=None):
        self.texts = frame['clean'].tolist()
        self.labels = frame[LABEL_COLS].values.astype('float32')
        self.tok_s, self.tok_t = tok_s, tok_t

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        e = self.tok_s(self.texts[i], max_length=MAX_LEN, padding='max_length', truncation=True,
                       return_tensors='pt')
        item = {'input_ids': e['input_ids'].squeeze(0),
                'attention_mask': e['attention_mask'].squeeze(0),
                'labels': torch.from_numpy(self.labels[i])}
        if self.tok_t is not None:
            et = self.tok_t(self.texts[i], max_length=MAX_LEN, padding='max_length', truncation=True,
                            return_tensors='pt')
            item['t_input_ids'] = et['input_ids'].squeeze(0)
            item['t_attention_mask'] = et['attention_mask'].squeeze(0)
        return item


def make_loaders(tok_s, tok_t=None, seed=0, train_frame=None):
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    tf = train_df if train_frame is None else train_frame
    return (DataLoader(HateSpeechDataset(tf, tok_s, tok_t), batch_size=BATCH_SIZE, shuffle=True, generator=gen),
            DataLoader(HateSpeechDataset(val_df, tok_s, tok_t), batch_size=VAL_BATCH),
            DataLoader(HateSpeechDataset(test_df, tok_s, tok_t), batch_size=VAL_BATCH))


pos = torch.tensor(y_train.sum(0), dtype=torch.float)
neg = torch.tensor(len(y_train) - y_train.sum(0), dtype=torch.float)
POS_W = torch.clamp(neg / pos, max=20.0).to(DEVICE)   # dihitung dari data train saja
print('pos_weight per label:', POS_W.cpu().numpy().round(1).tolist())
log('CELL 4 selesai')


# >>>>>>>> CELL 5 dari 11 <<<<<<<<

# ============================================================
# CELL 5: Metrik, pelatihan, evaluasi, INT8, dan pembungkus run
# ============================================================
import inspect, tempfile
import torch.nn.functional as F
from sklearn.metrics import f1_score, hamming_loss, accuracy_score, roc_auc_score
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None
try:
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    HAS_ORT = True
except Exception as _e:
    HAS_ORT = False
    _ORT_ERR = str(_e)[:150]

if not HAS_ORT:
    # Uji cepat (SMOKE) dengan model asli juga harus berhenti: memastikan jalur INT8 ikut teruji.
    _msg = ('onnxruntime tidak tersedia (%s). Jalankan di sel baru:  !pip install -q onnxruntime  '
            'lalu Run all lagi.' % _ORT_ERR)
    if DEV_TINY:
        print(_msg + ' (Mode uji kode: evaluasi INT8 dilewati.)')
    else:
        raise RuntimeError(_msg + ' Evaluasi INT8 adalah bagian inti eksperimen, jadi run dihentikan.')

SHOW_BARS = (tqdm is not None) and (os.environ.get('MJI_SCRIPT', '0') != '1')
GRID = np.array(THRESH_GRID, dtype=float)


# ---------- metrik dan threshold ----------
def metrics_of(y_true, y_prob, ths=None):
    th = 0.5 if ths is None else np.asarray(ths, dtype=float)[None, :]
    yp = (y_prob >= th).astype(int)
    return {'macro_f1': float(f1_score(y_true, yp, average='macro', zero_division=0)),
            'micro_f1': float(f1_score(y_true, yp, average='micro', zero_division=0)),
            'hamming': float(hamming_loss(y_true, yp)),
            'subset_acc': float(accuracy_score(y_true, yp))}


def tune_thresholds(y_true, y_prob):
    """Threshold per label yang memaksimalkan F1 pada data validasi (grid 0.05..0.95)."""
    ths = []
    for j in range(y_true.shape[1]):
        best_t, best_f = 0.5, -1.0
        for t in GRID:
            f = f1_score(y_true[:, j], (y_prob[:, j] >= t).astype(int), zero_division=0)
            if f > best_f:
                best_f, best_t = f, t
        ths.append(float(best_t))
    return np.array(ths)


@torch.no_grad()
def predict_probs(model, loader):
    was_training = model.training
    model.eval()
    out = []
    for b in loader:
        logits = model(b['input_ids'].to(DEVICE), attention_mask=b['attention_mask'].to(DEVICE)).logits
        out.append(torch.sigmoid(logits).float().cpu())
    model.train(was_training)
    return torch.cat(out).numpy()


# ---------- pelatihan ----------
def train_model(model, train_loader, val_loader, epochs, *, lr, alpha=ALPHA, temperature=1.0,
                distill_from=None, patience=PATIENCE, tag=''):
    """Protokol pelatihan: AdamW, jadwal linear dengan warm-up 10%, clipping 1.0,
    BCE ber-pos_weight, early stopping (patience) pada Macro-F1 validasi ber-threshold.
    KD: loss = alpha * BCE(label) + (1-alpha) * T^2 * BCE(sigmoid(logit_s/T), sigmoid(logit_t/T))."""
    model.to(DEVICE).train()
    if distill_from is not None:
        distill_from.to(DEVICE).eval()
    opt = AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    best_f1, best_state, stale, history = -1.0, None, 0, []
    for ep in range(epochs):
        t0 = time.time()
        running, n_batch = 0.0, 0
        it = tqdm(train_loader, desc='%s epoch %d/%d' % (tag, ep + 1, epochs), leave=False) if SHOW_BARS else train_loader
        for b in it:
            ids = b['input_ids'].to(DEVICE)
            msk = b['attention_mask'].to(DEVICE)
            y = b['labels'].to(DEVICE)
            opt.zero_grad()
            s_logits = model(ids, attention_mask=msk).logits
            hard = F.binary_cross_entropy_with_logits(s_logits, y, pos_weight=POS_W)
            if distill_from is None:
                loss = hard
            else:
                t_ids = b['t_input_ids'].to(DEVICE) if 't_input_ids' in b else ids
                t_msk = b['t_attention_mask'].to(DEVICE) if 't_attention_mask' in b else msk
                with torch.no_grad():
                    t_logits = distill_from(t_ids, attention_mask=t_msk).logits
                t_prob = torch.sigmoid(t_logits / temperature)
                soft = F.binary_cross_entropy_with_logits(s_logits / temperature, t_prob) * temperature ** 2
                loss = alpha * hard + (1 - alpha) * soft
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
            n_batch += 1
        p_val = predict_probs(model, val_loader)
        ths = tune_thresholds(y_val, p_val)
        m_tuned = metrics_of(y_val, p_val, ths)
        row = {'epoch': ep + 1, 'train_loss': running / max(1, n_batch), 'steps': n_batch,
               'val_macro_f1': m_tuned['macro_f1'], 'val_hamming': m_tuned['hamming'],
               'val_macro_f1_fixed05': metrics_of(y_val, p_val)['macro_f1'],
               'sec': round(time.time() - t0, 1), 'thresholds': ths.tolist()}
        history.append(row)
        log('  %s epoch %d: loss %.4f | val Macro-F1 %.4f (fix 0.5: %.4f) | %.0f s'
            % (tag, ep + 1, row['train_loss'], row['val_macro_f1'], row['val_macro_f1_fixed05'], row['sec']))
        if row['val_macro_f1'] > best_f1:
            best_f1 = row['val_macro_f1']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                log('  %s early stopping di epoch %d' % (tag, ep + 1))
                break
    model.load_state_dict(best_state)
    return model, history, best_f1


# ---------- ekspor ONNX dan kuantisasi INT8 ----------
class LogitsOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


_DYN = {'input_ids': {0: 'batch'}, 'attention_mask': {0: 'batch'}, 'logits': {0: 'batch'}}
ONNX_OPSET = 14   # didukung ONNX Runtime 1.17 (aplikasi benchmark Android)
_HAS_DYNAMO = 'dynamo' in inspect.signature(torch.onnx.export).parameters   # torch >= 2.6


def _base(op):
    return dict(input_names=['input_ids', 'attention_mask'], output_names=['logits'], opset_version=op)


def _dshape():
    """Bentuk dinamis untuk pengekspor dynamo (cadangan): dimensi batch kedua input dinamis."""
    try:
        from torch.export import Dim       # torch >= 2.6
    except Exception:
        from torch.dynamo import Dim       # torch 2.4-2.5
    b = Dim('batch', min=1, max=VAL_BATCH)
    return {'input_ids': {0: b}, 'attention_mask': {0: b}}


try:
    _DSHAPE = _dshape()
except Exception:
    _DSHAPE = None


def _exp_torchscript(w, dummy, path, op, dynamic):
    kw = dict(dynamo=False) if _HAS_DYNAMO else {}
    return torch.onnx.export(w, dummy, path, dynamic_axes=_DYN if dynamic else None, **kw, **_base(op))


def export_onnx(model, path):
    """Ekspor ke ONNX dengan dimensi batch dinamis. Versi torch berbeda punya pengekspor berbeda,
    jadi beberapa varian dicoba berurutan. Mengembalikan nama varian yang berhasil.
    Input: input_ids, attention_mask [batch, MAX_LEN] int64. Output: logits [batch, 12]."""
    model.eval().cpu()
    w = LogitsOnly(model)
    dummy = (torch.ones(1, MAX_LEN, dtype=torch.long), torch.ones(1, MAX_LEN, dtype=torch.long))
    attempts = [('torchscript-dynamic', lambda op: _exp_torchscript(w, dummy, path, op, True))]
    if _HAS_DYNAMO and _DSHAPE is not None:
        attempts += [
            ('dynamo-dynamic', lambda op: torch.onnx.export(w, dummy, path, dynamo=True, dynamic_shapes=_DSHAPE, **_base(op))),
            ('dynamo-dynamic-opset18', lambda op: torch.onnx.export(w, dummy, path, dynamo=True, dynamic_shapes=_DSHAPE, **_base(18))),
        ]
    attempts += [
        ('torchscript-static', lambda op: _exp_torchscript(w, dummy, path, op, False)),
        ('default-static', lambda op: torch.onnx.export(w, dummy, path, **_base(op))),
    ]
    last = None
    for name, fn in attempts:
        try:
            fn(ONNX_OPSET)
            return name
        except Exception as e:
            last = e
            log('  ekspor ONNX (%s) gagal: %s' % (name, ' '.join(str(e).split())[:150]))
    raise last


def ort_probs(path, loader):
    """Probabilitas dari model ONNX. Jika batch dinamis tidak didukung, jatuh ke per-contoh."""
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    per_sample = False
    out = []
    for b in loader:
        ids = b['input_ids'].numpy().astype(np.int64)
        msk = b['attention_mask'].numpy().astype(np.int64)
        try:
            if per_sample:
                raise ValueError('per-sample')
            logits = sess.run(None, {'input_ids': ids, 'attention_mask': msk})[0]
        except Exception:
            per_sample = True
            logits = np.vstack([sess.run(None, {'input_ids': ids[i:i + 1], 'attention_mask': msk[i:i + 1]})[0]
                                for i in range(len(ids))])
        out.append(1.0 / (1.0 + np.exp(-logits)))
    return np.vstack(out)


def strip_identity_nodes(path):
    """Membuang node Identity yang bukan output grafik (pemakainya langsung memakai sumbernya).
    Wajib sebelum kuantisasi dinamis: pengekspor ONNX membungkus bobot ALBERT yang dipakai bersama
    12 layer dengan node Identity, dan onnxruntime hanya mengkuantisasi MatMul yang membaca bobot
    secara langsung. Tanpa langkah ini 11 dari 12 pemakaian tiap bobot student ultra-light tetap FP32
    (file hanya mengecil 14%); dengan langkah ini seluruh 75 MatMul berbobot ikut terkuantisasi.
    Pada model BERT biasa tidak ada bobot yang dipakai bersama, jadi hasil kuantisasinya tidak berubah.
    Mengembalikan jumlah node yang dibuang."""
    import onnx
    model = onnx.load(path)
    g = model.graph
    removed = 0
    while True:
        outputs = {o.name for o in g.output}
        consumers = {}
        for n in g.node:
            for i in n.input:
                consumers.setdefault(i, []).append(n)
        keep, gone = [], set()
        for n in g.node:
            if n.op_type == 'Identity' and n.output[0] not in outputs:
                for c in consumers.get(n.output[0], []):
                    for k, i in enumerate(c.input):
                        if i == n.output[0]:
                            c.input[k] = n.input[0]
                gone.add(n.output[0])
            else:
                keep.append(n)
        if not gone:
            break
        vi = [v for v in g.value_info if v.name not in gone]
        del g.node[:]
        g.node.extend(keep)
        del g.value_info[:]
        g.value_info.extend(vi)
        removed += len(gone)
    if removed:
        onnx.save(model, path)
    return removed


def int8_coverage(path):
    """Pemeriksaan mandiri hasil kuantisasi: (jumlah MatMulInteger, jumlah MatMul berbobot yang MASIH
    FP32). Nilai kedua harus 0; bila tidak, kuantisasi hanya sebagian dan hasilnya menyesatkan."""
    import onnx
    g = onnx.load(path).graph
    inits = {i.name for i in g.initializer}
    done = sum(1 for n in g.node if n.op_type == 'MatMulInteger')
    left = sum(1 for n in g.node if n.op_type == 'MatMul' and n.input[1] in inits)
    return done, left


def int8_eval(model, test_loader, ths, p_test_fp32, keep_stem=None):
    """Kuantisasi dinamis INT8 (onnxruntime) lalu evaluasi pada test set dengan threshold yang sama.
    Jika keep_stem diisi, file ONNX FP32 dan INT8 yang berhasil disalin ke folder ekspor (benchmark HP)."""
    if not HAS_ORT:
        return None
    tmp = tempfile.mkdtemp(prefix='mji_onnx_')
    f32, f8 = os.path.join(tmp, 'm_fp32.onnx'), os.path.join(tmp, 'm_int8.onnx')
    try:
        variant = export_onnx(model, f32)
        n_identity = strip_identity_nodes(f32)
        quantize_dynamic(f32, f8, weight_type=QuantType.QInt8)
        n_q, n_left = int8_coverage(f8)
        if n_left:
            log('  PERINGATAN: %d MatMul berbobot belum terkuantisasi pada model INT8 ini.' % n_left)
        p8 = ort_probs(f8, test_loader)
        res = {'test': metrics_of(y_test, p8, ths),
               'test_fixed05': metrics_of(y_test, p8),
               'size_fp32_mb': os.path.getsize(f32) / 1e6, 'size_int8_mb': os.path.getsize(f8) / 1e6,
               'mean_abs_prob_diff_vs_fp32': float(np.mean(np.abs(p8 - p_test_fp32))),
               'export_variant': variant, 'identity_nodes_removed': n_identity,
               'int8_weight_matmul': n_q, 'int8_unquantized_weight_matmul': n_left}
        if keep_stem:
            # file lama dibuang dulu supaya folder ekspor tidak berisi pasangan campuran
            for ext in ('_fp32.onnx', '_int8.onnx'):
                if os.path.exists(os.path.join(EXPORT_DIR, keep_stem + ext)):
                    os.remove(os.path.join(EXPORT_DIR, keep_stem + ext))
            shutil.copy2(f32, os.path.join(EXPORT_DIR, keep_stem + '_fp32.onnx'))
            shutil.copy2(f8, os.path.join(EXPORT_DIR, keep_stem + '_int8.onnx'))
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------- pembungkus satu run ----------
EXPORT_STEM = {'teacher_sd42': 'teacher', 's6_kd_sd42': 'student6', 'lite_kd_sd42': 'student_lite'}


def run_dir(name):
    return os.path.join(RUNS_DIR, name)


def metrics_path(name):
    return os.path.join(run_dir(name), 'metrics.json')


def weights_dir(name):
    return os.path.join(run_dir(name), 'weights_for_int8')


def export_files(name):
    stem = EXPORT_STEM.get(name) if name in EXPORT_RUNS else None
    return [stem + '_fp32.onnx', stem + '_int8.onnx'] if stem else []


def read_metrics(name):
    try:
        with open(metrics_path(name), encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def is_done(name):
    """Run dianggap selesai bila metrics.json-nya sudah ada (hasil pelatihan tidak pernah ditimpa)."""
    return read_metrics(name) is not None


def int8_pending(name):
    """True bila run sudah dilatih tetapi evaluasi INT8 / file ekspornya belum lengkap."""
    m = read_metrics(name)
    if m is None:
        return False
    if not m.get('int8') or m['int8'].get('error'):
        return True
    return not all(os.path.exists(os.path.join(EXPORT_DIR, f)) for f in export_files(name))


def save_json_atomic(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def int8_safe(model, name, loaders, ths, p_test, keep_stem):
    """Kegagalan INT8 tidak boleh membuat hasil pelatihan hilang. Bila ekspor/kuantisasi gagal,
    bobot model disimpan supaya INT8 bisa diulang (retry_int8, CELL 10) tanpa melatih ulang."""
    try:
        return int8_eval(model, loaders[2], ths, p_test, keep_stem)
    except Exception as e:
        log('  PERINGATAN: evaluasi INT8 gagal (%s: %s). Hasil FP32 tetap disimpan.' % (type(e).__name__, str(e)[:200]))
        log(traceback.format_exc()[-1200:])
        try:
            model.save_pretrained(weights_dir(name))
        except Exception as e2:
            log('  bobot untuk mengulang INT8 gagal disimpan: %s' % str(e2)[:200])
        return {'error': '%s: %s' % (type(e).__name__, str(e)[:300])}


def run_experiment(name, kind, build_fn, tok_s, tok_t=None, *, seed, lr, alpha=ALPHA, temperature=1.0,
                   distill=None, epochs=None, patience=None, train_frame=None, save_weights_dir=None,
                   return_model=False):
    """Latih satu model, evaluasi, simpan semua hasil ke runs/<name>/. Run yang sudah selesai dilewati.
    return_model=True: hasilnya (dict metrik, model terlatih) - dipakai agar teacher tidak dilatih dua kali."""
    if is_done(name):
        log('LEWATI (sudah ada hasil): %s' % name)
        return (read_metrics(name), None) if return_model else read_metrics(name)
    t_start = time.time()
    distilling = distill is not None
    log('MULAI %s | seed %d | lr %g | alpha %s | T %s'
        % (name, seed, lr, alpha if distilling else '-', temperature if distilling else '-'))
    try:
        set_seed(seed)
        model = build_fn().to(DEVICE)
        n_params = sum(p.numel() for p in model.parameters())
        n_vocab = model.get_input_embeddings().weight.shape[0]
        assert n_vocab >= len(tok_s), ('KETIDAKCOCOKAN KOSAKATA: model %s punya %d baris embedding tetapi '
                                       'tokenizer-nya %d token.' % (name, n_vocab, len(tok_s)))
        loaders = make_loaders(tok_s, tok_t, seed, train_frame)
        y_tr = (train_df if train_frame is None else train_frame)[LABEL_COLS].values
        ep = epochs if epochs is not None else (1 if SMOKE_TEST else MAX_EPOCHS)
        pt = patience if patience is not None else (1 if SMOKE_TEST else PATIENCE)
        model, history, best_val = train_model(model, loaders[0], loaders[1], ep, lr=lr, alpha=alpha,
                                               temperature=temperature, distill_from=distill,
                                               patience=pt, tag=name)
        p_val = predict_probs(model, loaders[1])
        ths = tune_thresholds(y_val, p_val)
        p_test = predict_probs(model, loaders[2])
        p_train = predict_probs(model, DataLoader(loaders[0].dataset, batch_size=VAL_BATCH))
        res = {
            'name': name, 'kind': kind, 'seed': seed, 'lr': lr,
            'alpha': alpha if distilling else None,
            'temperature': temperature if distilling else None,
            'distilled': distilling, 'params': n_params, 'smoke': SMOKE_TEST, 'dev_tiny': DEV_TINY,
            'model_type': getattr(model.config, 'model_type', None),
            'n_layers': getattr(model.config, 'num_hidden_layers', None),
            'n_train': int(len(y_tr)), 'max_len': MAX_LEN, 'batch_size': BATCH_SIZE,
            'max_epochs': ep, 'patience': pt,
            'env': VERSIONS, 'split_hash': SPLIT_HASH, 'best_val_macro_f1': best_val, 'epochs_run': len(history),
            'history': history, 'thresholds': ths.tolist(),
            'val': metrics_of(y_val, p_val, ths), 'test': metrics_of(y_test, p_test, ths),
            'train': metrics_of(y_tr, p_train, ths),
            'val_fixed05': metrics_of(y_val, p_val), 'test_fixed05': metrics_of(y_test, p_test),
            'per_label_f1_test': [float(v) for v in f1_score(y_test, (p_test >= ths[None, :]).astype(int),
                                                           average=None, zero_division=0)],
            'per_label_auc_test': [], 'mean_auc_test': None,
            'label_cols': LABEL_COLS,
        }
        aucs = []
        for j in range(NUM_LABELS):
            try:
                aucs.append(float(roc_auc_score(y_test[:, j], p_test[:, j])))
            except Exception:
                aucs.append(None)
        res['per_label_auc_test'] = aucs
        _ok = [a for a in aucs if a is not None]
        res['mean_auc_test'] = float(np.mean(_ok)) if _ok else None
        # evaluasi INT8; untuk run tertentu file ONNX-nya sekaligus disimpan untuk benchmark HP
        files = export_files(name)
        res['int8'] = int8_safe(model, name, loaders, ths, p_test, files[0].replace('_fp32.onnx', '') if files else None)
        if files and not (res['int8'] or {}).get('test'):
            # onnxruntime tidak ada: simpan minimal model FP32 agar folder ekspor tetap terisi
            try:
                export_onnx(model, os.path.join(EXPORT_DIR, files[0]))
                log('  file FP32 untuk benchmark HP disimpan (%s); file INT8 belum ada.' % files[0])
            except Exception as e:
                log('  PERINGATAN: file ekspor %s gagal dibuat (%s)' % (files[0], str(e)[:150]))
        if save_weights_dir:
            model.save_pretrained(save_weights_dir)
        trained = model
        d = run_dir(name)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, 'probs_test.npy'), p_test.astype(np.float32))
        np.save(os.path.join(d, 'probs_val.npy'), p_val.astype(np.float32))
        np.save(os.path.join(d, 'probs_train.npy'), p_train.astype(np.float32))
        res['seconds_total'] = round(time.time() - t_start, 1)
        save_json_atomic(res, metrics_path(name))
        _i8 = (res['int8'] or {}).get('test', {}).get('macro_f1')
        log('SELESAI %s | val %.4f | test Macro-F1 %.4f | Hamming %.4f | INT8 %s | %d epoch | %.0f s'
            % (name, res['val']['macro_f1'], res['test']['macro_f1'], res['test']['hamming'],
               ('%.4f' % _i8) if _i8 is not None else 'n/a', len(history), res['seconds_total']))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (res, trained) if return_model else res
    except Exception as e:
        log('GAGAL %s: %s: %s' % (name, type(e).__name__, str(e)[:300]))
        log(traceback.format_exc()[-1500:])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return (None, None) if return_model else None


log('CELL 5 siap')


# >>>>>>>> CELL 6 dari 11 <<<<<<<<

# ============================================================
# CELL 6: Pembangun model
# ============================================================
from transformers import AutoModelForSequenceClassification, BertConfig, BertForSequenceClassification


def load_seq_cls(path):
    return AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=NUM_LABELS, problem_type='multi_label_classification')


def load_teacher():
    """IndoBERT-base pretrained; head klasifikasi baru (ditentukan RNG global, lihat set_seed)."""
    return load_hf(load_seq_cls, TEACHER_NAME)


def load_lite():
    """IndoBERT-lite-base (ALBERT, berbagi parameter antar-layer, 11,7 juta parameter)."""
    return load_hf(load_seq_cls, LITE_NAME)


def load_generic_base(seed):
    """IndoBERT-base pretrained yang BELUM di-fine-tune: sumber inisialisasi 'generik'.
    Head klasifikasinya acak dan ditentukan seed, sehingga arm KD dan arm vanilla
    mulai dari bobot yang identik."""
    set_seed(seed)
    return load_teacher()


LAYER_SETS = {6: DISTILL_LAYERS, 4: [0, 3, 6, 9], 2: [0, 6]}


def build_student(src_model, n_layers=6):
    """Student BERT dengan sebagian layer yang disalin dari src_model (embedding, pooler,
    classifier, dan layer terpilih). 6 layer memakai layer [0,2,4,6,8,10] seperti DistilBERT."""
    layers = LAYER_SETS[n_layers]
    cfg = src_model.config.to_dict()
    cfg['num_hidden_layers'] = len(layers)
    s = BertForSequenceClassification(BertConfig.from_dict(cfg))
    s.bert.embeddings.load_state_dict(src_model.bert.embeddings.state_dict())
    s.bert.pooler.load_state_dict(src_model.bert.pooler.state_dict())
    for i, t in enumerate(layers):
        s.bert.encoder.layer[i].load_state_dict(src_model.bert.encoder.layer[t].state_dict())
    s.classifier.load_state_dict(src_model.classifier.state_dict())
    return s


log('CELL 6 siap')


# >>>>>>>> CELL 7 dari 11 <<<<<<<<

# ============================================================
# CELL 7: Baseline klasik (TF-IDF + logistic regression / linear SVM)
# ============================================================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


def scores_of(clf, X):
    if hasattr(clf, 'predict_proba'):
        return clf.predict_proba(X)
    return 1.0 / (1.0 + np.exp(-clf.decision_function(X)))


def run_baselines():
    names = ['tfidf_logreg', 'tfidf_svc']
    if all(is_done(n) for n in names):
        log('LEWATI baseline (sudah ada hasil)')
        return
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    Xtr = tfidf.fit_transform(train_df['clean'])
    Xva = tfidf.transform(val_df['clean'])
    Xte = tfidf.transform(test_df['clean'])
    # Berurutan (tanpa n_jobs) dan dengan seed tetap: LinearSVC memakai RNG, tanpa seed tetap hasilnya
    # berubah antar run. Paralel per proses juga menimbulkan pesan error palsu dari resource tracker.
    models = [('tfidf_logreg', OneVsRestClassifier(LogisticRegression(max_iter=2000, random_state=BASELINE_SEED))),
              ('tfidf_svc', OneVsRestClassifier(LinearSVC(random_state=BASELINE_SEED)))]
    for name, clf in models:
        if is_done(name):
            continue
        t0 = time.time()
        clf.fit(Xtr, y_train)
        ths = tune_thresholds(y_val, scores_of(clf, Xva))
        p_te = scores_of(clf, Xte)
        res = {'name': name, 'kind': 'baseline', 'seed': None, 'lr': None, 'alpha': None, 'temperature': None,
               'distilled': False, 'params': None, 'smoke': SMOKE_TEST, 'dev_tiny': DEV_TINY, 'env': VERSIONS,
               'split_hash': SPLIT_HASH,
               'best_val_macro_f1': metrics_of(y_val, scores_of(clf, Xva), ths)['macro_f1'],
               'epochs_run': 0, 'history': [], 'thresholds': ths.tolist(),
               'val': metrics_of(y_val, scores_of(clf, Xva), ths), 'test': metrics_of(y_test, p_te, ths),
               'train': metrics_of(y_train, scores_of(clf, Xtr), ths),
               'val_fixed05': metrics_of(y_val, scores_of(clf, Xva)), 'test_fixed05': metrics_of(y_test, p_te),
               'per_label_f1_test': [float(v) for v in f1_score(y_test, (p_te >= ths[None, :]).astype(int),
                                                              average=None, zero_division=0)],
               'label_cols': LABEL_COLS, 'int8': None, 'seconds_total': round(time.time() - t0, 1)}
        d = run_dir(name)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, 'probs_test.npy'), np.asarray(p_te, dtype=np.float32))
        save_json_atomic(res, metrics_path(name))
        log('SELESAI %s | test Macro-F1 %.4f | Micro-F1 %.4f | Hamming %.4f'
            % (name, res['test']['macro_f1'], res['test']['micro_f1'], res['test']['hamming']))


log('CELL 7 siap')


# >>>>>>>> CELL 8 dari 11 <<<<<<<<

# ============================================================
# CELL 8: Rencana run (paket A-D) dan proyeksi waktu
# ============================================================
def _fmt(x):
    return '%g' % x


def _flr(lr):
    return '%.0e' % lr   # 2e-05, 5e-05, 2e-04: bentuk konsisten untuk nama run


def plan_runs():
    R = []

    def add(pkg, name, seed, kind, **kw):
        R.append(dict(package=pkg, name=name, seed=seed, kind=kind, **kw))

    # Paket A: inti. Satu teacher per seed; student KD dan student vanilla berpasangan per seed.
    for sd in SEEDS_MAIN:
        add('A', 'teacher_sd%d' % sd, sd, 'teacher')
        for k in ('s6_kd', 's6_van', 's6g_kd', 's6g_van', 'lite_kd', 'lite_van'):
            add('A', '%s_sd%d' % (k, sd), sd, k)
    # Paket B: 5 seed tambahan untuk perbandingan KD vs vanilla (n = 10).
    for sd in SEEDS_EXTRA:
        add('B', 'teacher_sd%d' % sd, sd, 'teacher')
        for k in ('s6_kd', 's6_van'):
            add('B', '%s_sd%d' % (k, sd), sd, k)
    # Paket C: sensitivitas (seed 42, keputusan dari metrik VALIDASI).
    s = SENS_SEED
    for a in SENS_ALPHA:
        for T in SENS_T:
            if (a, T) == (ALPHA, T_S6):
                continue   # sudah ada di paket A
            add('C', 'sens_s6kd_a%s_T%s_sd%d' % (_fmt(a), _fmt(T), s), s, 's6_kd', alpha=a, temperature=T)
    for n in SENS_LAYERS:
        add('C', 'sens_s6kd_L%d_sd%d' % (n, s), s, 's6_kd', n_layers=n)
    for lr in SENS_LR_S6:
        add('C', 'sens_s6kd_lr%s_sd%d' % (_flr(lr), s), s, 's6_kd', lr=lr)
    for lr in SENS_LR_LITE:
        add('C', 'sens_litekd_lr%s_sd%d' % (_flr(lr), s), s, 'lite_kd', lr=lr)
    # Paket D: opsional.
    for frac in DE_FRACTIONS:
        for arm in ('kd', 'van'):
            for sd in DE_SEEDS:
                add('D', 'de%d_s6_%s_sd%d' % (int(round(frac * 100)), arm, sd), sd, 's6_' + arm, fraction=frac)
    for a, T in SENS_LITE_GRID:
        add('D', 'sens_litekd_a%s_T%s_sd%d' % (_fmt(a), _fmt(T), s), s, 'lite_kd', alpha=a, temperature=T)
    # Paket R: uji ketahanan terhadap batas epoch. Lima model utama dilatih ulang dengan MAX_EPOCHS
    # yang lebih tinggi (teacher dilatih ulang juga, lalu menjadi sumber KD). Nama run-nya sama dengan
    # paket A, jadi paket ini wajib dijalankan sendiri di folder hasil lain (lihat CELL 2).
    for sd in SEEDS_MAIN:
        add('R', 'teacher_sd%d' % sd, sd, 'teacher')
        for k in ('s6_kd', 's6_van', 'lite_kd', 'lite_van'):
            add('R', '%s_sd%d' % (k, sd), sd, k)
    return R


PLAN = plan_runs()


def selected_runs():
    sel = [r for r in PLAN if r['package'] in PACKAGES]
    if SMOKE_TEST:
        sel = [r for r in sel if r['seed'] in SMOKE_SEEDS]
    elif DEV_SEEDS:
        sel = [r for r in sel if r['seed'] in DEV_SEEDS]
    return sel


SEL = selected_runs()
_pkg = pd.Series([r['package'] for r in SEL]).value_counts().sort_index().to_dict()
log('rencana: %d run terpilih (per paket %s) | sudah selesai %d | belum %d'
    % (len(SEL), _pkg, sum(is_done(r['name']) for r in SEL), sum(not is_done(r['name']) for r in SEL)))
if not SMOKE_TEST:
    _todo = [r['name'] for r in SEL if not is_done(r['name'])]
    if _todo:
        print('Belum selesai (%d):' % len(_todo))
        print(', '.join(_todo))


def _measure(runs_dir):
    """Kecepatan per langkah dan waktu evaluasi per jenis run, dari metrics.json yang sudah ada.
    Hasil dari model mini (uji kode) tidak dipakai: kecepatannya tidak mewakili."""
    acc = {}
    for r in PLAN:
        try:
            with open(os.path.join(runs_dir, r['name'], 'metrics.json'), encoding='utf-8') as f:
                m = json.load(f)
        except Exception:
            continue
        if not m.get('history') or m.get('dev_tiny'):
            continue
        sps = [h['sec'] / max(1, h.get('steps', 1)) for h in m['history']]
        acc.setdefault((r['kind'], bool(m.get('smoke'))), [[], []])
        acc[(r['kind'], bool(m.get('smoke')))][0].append(float(np.median(sps)))
        acc[(r['kind'], bool(m.get('smoke')))][1].append(float(m['seconds_total'] - sum(h['sec'] for h in m['history'])))
    return {k: (float(np.median(v[0])), float(np.median(v[1]))) for k, v in acc.items()}


N_TRAIN_FULL = len(train_df)
try:
    with open(os.path.join(OUT_DIR, 'dataset_stats.json')) as f:
        N_TRAIN_FULL = json.load(f)['rows']['train']   # jumlah baris train pada split penuh
except Exception:
    pass


def project_hours():
    """Proyeksi KASAR waktu untuk paket yang dipilih pada data penuh, kasus terburuk 8 epoch per run
    (early stopping biasanya memotong). Memakai hasil run sesungguhnya bila sudah ada; jika belum,
    hasil SMOKE (waktu evaluasi diskalakan karena data smoke sekitar 1/6 data penuh)."""
    meas = _measure(RUNS_DIR)
    if not SMOKE_TEST:
        for k, v in _measure(os.path.join(BASE_OUT_DIR + '_smoke', 'runs')).items():
            meas.setdefault(k, v)
    if not meas:
        return None
    real = {k[0]: v for k, v in meas.items() if not k[1]}
    smoke = {k[0]: v for k, v in meas.items() if k[1]}
    fallback = smoke or real
    steps_full = -(-N_TRAIN_FULL // BATCH_SIZE)
    total = 0.0
    for r in PLAN:
        if r['package'] not in PACKAGES or (not SMOKE_TEST and is_done(r['name'])):
            continue
        from_smoke = r['kind'] not in real
        sec_step, overhead = real.get(r['kind']) or smoke.get(r['kind']) or (
            float(np.mean([v[0] for v in fallback.values()])), float(np.mean([v[1] for v in fallback.values()])))
        if from_smoke:
            overhead *= 6
        total += steps_full * r.get('fraction', 1.0) * MAX_EPOCHS * sec_step + overhead
    return total / 3600.0


def print_projection(prefix='', warn=False):
    """Proyeksi kasar sisa waktu. Biaya dalam compute unit hanya ditampilkan di Colab (GDRIVE_DIR terisi)."""
    est = project_hours()
    if est is None:
        return None
    cu = est * CU_PER_HOUR
    log('%sproyeksi kasar%s: %.1f jam%s (kasus terburuk %d epoch/run; early stopping biasanya memotong sebagian)'
        % (prefix, ' dari hasil SMOKE' if SMOKE_TEST else '', est,
           ' = %.0f CU (tarif %.2f CU/jam)' % (cu, CU_PER_HOUR) if GDRIVE_DIR else '', MAX_EPOCHS))
    if warn and GDRIVE_DIR and cu > 80:
        log('PERINGATAN: proyeksi %.0f CU melebihi 80 CU (batas aman di bawah anggaran 200 CU). '
            'Pertimbangkan mengurangi PACKAGES, misalnya hanya A,B,C atau A,B.' % cu)
    return est


_est = print_projection()
if _est is None:
    print('Proyeksi waktu akan muncul setelah ada run yang selesai (hasil SMOKE dipakai bila tersedia).')


# >>>>>>>> CELL 9 dari 11 <<<<<<<<

# ============================================================
# CELL 9: Eksekusi semua run yang dipilih
# ============================================================
def teacher_dir(sd):
    return os.path.join(TEACHER_DIR, 'teacher_sd%d' % sd)


def make_run(r, teacher, generic):
    """Menerjemahkan satu baris rencana menjadi argumen run_experiment.
    s6   = student 6-layer, inisialisasi dari layer TEACHER (sudah di-fine-tune)
    s6g  = student 6-layer, inisialisasi dari layer IndoBERT PRETRAINED (generik)
    lite = student ultra-light (IndoBERT-lite)"""
    kind, sd = r['kind'], r['seed']
    lr = r.get('lr')
    frame = None
    if 'fraction' in r:
        frame = train_df.sample(frac=r['fraction'], random_state=sd).reset_index(drop=True)
    if kind == 'teacher':
        return dict(build_fn=load_teacher, tok_s=tok_teacher, lr=LR_TEACHER)
    if kind in ('s6_kd', 's6_van'):
        nl = r.get('n_layers', 6)
        return dict(build_fn=(lambda nl=nl: build_student(teacher, nl)), tok_s=tok_teacher,
                    distill=teacher if kind.endswith('kd') else None, lr=lr or LR_TEACHER,
                    alpha=r.get('alpha', ALPHA), temperature=r.get('temperature', T_S6), train_frame=frame)
    if kind in ('s6g_kd', 's6g_van'):
        return dict(build_fn=(lambda: build_student(generic, 6)), tok_s=tok_teacher,
                    distill=teacher if kind.endswith('kd') else None, lr=lr or LR_TEACHER,
                    alpha=r.get('alpha', ALPHA), temperature=r.get('temperature', T_S6), train_frame=frame)
    if kind in ('lite_kd', 'lite_van'):
        # teacher menerima tokenisasi kosakatanya sendiri (tok_t), student memakai kosakata lite (tok_s)
        return dict(build_fn=load_lite, tok_s=tok_lite, tok_t=tok_teacher,
                    distill=teacher if kind.endswith('kd') else None, lr=lr or LR_LITE,
                    alpha=r.get('alpha', ALPHA), temperature=r.get('temperature', T_LITE), train_frame=frame)
    raise ValueError('jenis run tidak dikenal: %s' % kind)


def cleanup_teachers(scope):
    """Bobot teacher dihapus bila seluruh student-nya (pada paket yang dipilih) sudah selesai.
    Teacher seed 42 tetap disimpan (KEEP_TEACHER_WEIGHTS) untuk reproducibility."""
    for sd in sorted({r['seed'] for r in PLAN}):
        tname = 'teacher_sd%d' % sd
        if not is_done(tname) or not os.path.isdir(teacher_dir(sd)) or sd in KEEP_TEACHER_WEIGHTS:
            continue
        pending = [r for r in scope if r['seed'] == sd and r['kind'] != 'teacher' and not is_done(r['name'])]
        if pending:
            log('bobot teacher seed %d disimpan (%d run masih menunggu)' % (sd, len(pending)))
        else:
            shutil.rmtree(teacher_dir(sd), ignore_errors=True)
            log('bobot teacher seed %d dihapus (semua student-nya selesai)' % sd)


def run_all():
    t_all = time.time()
    run_baselines()
    scope = selected_runs() if (SMOKE_TEST or DEV_SEEDS) else [r for r in PLAN if r['package'] in PACKAGES]
    todo = [r for r in selected_runs() if not is_done(r['name'])]
    log('AKAN DIJALANKAN %d run%s' % (len(todo), ' (MODE SMOKE)' if SMOKE_TEST else ''))
    for sd in sorted({r['seed'] for r in todo}):
        students = [r for r in todo if r['seed'] == sd and r['kind'] != 'teacher']
        teacher, generic = None, None
        try:
            tname = 'teacher_sd%d' % sd
            # Teacher sudah selesai tetapi bobotnya tidak tersedia (sudah dihapus, atau mode uji cepat
            # yang memang tidak menyimpan bobot), sementara masih ada student yang menunggu:
            # latih ulang agar student benar-benar distilasi dari teacher seed ini.
            if is_done(tname) and students and not os.path.isdir(teacher_dir(sd)):
                log('bobot teacher seed %d tidak tersedia; teacher dilatih ulang%s'
                    % (sd, '' if SMOKE_TEST else ' (hasil lama disimpan sebagai metrics.prev_teacher.json)'))
                if not SMOKE_TEST:
                    shutil.copy2(metrics_path(tname), os.path.join(run_dir(tname), 'metrics.prev_teacher.json'))
                os.remove(metrics_path(tname))
            if not is_done(tname):
                _, teacher = run_experiment(tname, 'teacher', load_teacher, tok_teacher, seed=sd, lr=LR_TEACHER,
                                            save_weights_dir=None if SMOKE_TEST else teacher_dir(sd),
                                            return_model=True)
            if students:
                if teacher is None:
                    teacher = load_hf(load_seq_cls, teacher_dir(sd))
                teacher.to(DEVICE).eval()
                for r in students:
                    if r['kind'].startswith('s6g') and generic is None:
                        generic = load_generic_base(sd).to(DEVICE).eval()
                    kw = make_run(r, teacher, generic)
                    run_experiment(r['name'], r['kind'], seed=sd, **kw)
                    print_projection('  ')
        except Exception as e:
            log('GAGAL pada blok seed %d: %s: %s' % (sd, type(e).__name__, str(e)[:300]))
            log(traceback.format_exc()[-1500:])
        finally:
            del teacher, generic
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not SMOKE_TEST:
        cleanup_teachers(scope)
    left = [r['name'] for r in todo if not is_done(r['name'])]
    if left:
        log('SELESAI SEBAGIAN: %d run belum berhasil: %s' % (len(left), ', '.join(left)))
        log('Jalankan ulang notebook untuk mencoba lagi (run yang sudah selesai otomatis dilewati).')
    else:
        log('SEMUA RUN TERPILIH SELESAI dalam %.1f menit' % ((time.time() - t_all) / 60))
    pend = [r['name'] for r in PLAN if r['package'] in PACKAGES and int8_pending(r['name'])]
    if pend:
        log('PERHATIAN: %d run belum punya evaluasi INT8 / file ekspor lengkap (lihat CELL 10): %s'
            % (len(pend), ', '.join(pend)))
    print_projection(warn=True)


run_all()


# >>>>>>>> CELL 10 dari 11 <<<<<<<<

# ============================================================
# CELL 10: INT8 yang tertunda + folder ekspor untuk benchmark HP
# ============================================================
def hapus_run(name):
    """Menandai satu run agar dilatih ulang saat Run all berikutnya.
    Hasil lama tidak dihapus, hanya diganti nama menjadi metrics.broken.json."""
    os.replace(metrics_path(name), os.path.join(run_dir(name), 'metrics.broken.json'))
    log('run %s akan dilatih ulang saat Run all berikutnya' % name)


def retry_int8(name):
    """Mengulang evaluasi INT8 untuk run yang gagal di tahap INT8, tanpa melatih ulang
    (bobotnya disimpan otomatis saat kegagalan)."""
    m = read_metrics(name)
    wdir = weights_dir(name)
    if not m or not (m.get('int8') or {}).get('error') or not os.path.isdir(wdir):
        return False
    is_lite = m['kind'].startswith('lite')
    try:
        model = load_hf(load_seq_cls, wdir)
        loaders = make_loaders(tok_lite if is_lite else tok_teacher, tok_teacher if is_lite else None)
        p_test = np.load(os.path.join(run_dir(name), 'probs_test.npy'))
        files = export_files(name)
        res = int8_eval(model, loaders[2], np.array(m['thresholds'], dtype=float), p_test,
                        files[0].replace('_fp32.onnx', '') if files else None)
        m['int8'] = res
        save_json_atomic(m, metrics_path(name))
        shutil.rmtree(wdir, ignore_errors=True)
        log('INT8 untuk %s berhasil diulang: Macro-F1 %s'
            % (name, '%.4f' % res['test']['macro_f1'] if res else 'n/a'))
        return True
    except Exception as e:
        log('INT8 untuk %s masih gagal: %s: %s' % (name, type(e).__name__, str(e)[:200]))
        return False


if SMOKE_TEST:
    print('Mode SMOKE: pengulangan INT8 dan file ekspor untuk benchmark HP dilewati (hanya pada run sesungguhnya).')
else:
    _todo_int8 = [r['name'] for r in PLAN if r['package'] in PACKAGES and int8_pending(r['name'])]
    if _todo_int8:
        print('Run yang evaluasi INT8 / file ekspornya belum lengkap (%d):' % len(_todo_int8))
        for _n in _todo_int8:
            if retry_int8(_n):
                continue
            if os.path.isdir(weights_dir(_n)):
                print('  %s: masih gagal. Setelah masalahnya beres jalankan  retry_int8(\'%s\')' % (_n, _n))
            else:
                print('  %s: bobot untuk mengulang tidak tersedia. Jalankan  hapus_run(\'%s\')  lalu Run all.' % (_n, _n))
    else:
        print('Semua run yang dipilih sudah punya evaluasi INT8 dan file ekspor yang lengkap.')


def save_vocab(tok, path):
    """Satu token per baris; nomor baris = id token (format yang dibaca aplikasi benchmark)."""
    items = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(t for t, _ in items) + '\n')


if not SMOKE_TEST:
    # Vocab per model dengan nama yang dibaca aplikasi benchmark: <nama model>.onnx.vocab
    for _stem, _tok in (('teacher', tok_teacher), ('student6', tok_teacher), ('student_lite', tok_lite)):
        for _ext in ('_fp32', '_int8'):
            save_vocab(_tok, os.path.join(EXPORT_DIR, _stem + _ext + '.onnx.vocab'))
    with open(os.path.join(EXPORT_DIR, 'README.txt'), 'w', encoding='utf-8') as f:
        f.write('File untuk benchmark Android (protokol v2, seed 42).\n'
                'teacher_fp32.onnx / teacher_int8.onnx              : IndoBERT-base fine-tuned\n'
                'student6_fp32.onnx / student6_int8.onnx            : student 6-layer (KD)\n'
                'student_lite_fp32.onnx / student_lite_int8.onnx   : student ultra-light (KD)\n'
                'Vocab per model: <nama model>.onnx.vocab (teacher/student6: %d token, student_lite: %d token).\n'
                'Input: input_ids dan attention_mask [batch, 128] int64. Output: logits [batch, 12].\n'
                'Salin seluruh isi folder ini ke Android/data/com.mji.benchmark/files/models/ di HP.\n'
                % (len(tok_teacher), len(tok_lite)))
    print('Folder ekspor:', EXPORT_DIR)
    for _fp in sorted(glob.glob(os.path.join(EXPORT_DIR, '*'))):
        print('  %-36s %8.1f MB' % (os.path.basename(_fp), os.path.getsize(_fp) / 1e6))


# >>>>>>>> CELL 11 dari 11 <<<<<<<<

# ============================================================
# CELL 11: Analisis - ringkasan, uji signifikansi, sensitivitas
# ============================================================
# Cell ini hanya MEMBACA hasil dan menulis ke folder summary/, jadi aman dijalankan ulang.
from scipy import stats

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 60)
pd.set_option('display.max_rows', 300)

FAMILY_ORDER = ['tfidf_logreg', 'tfidf_svc', 'teacher', 's6_kd', 's6_van', 's6g_kd', 's6g_van',
                'lite_kd', 'lite_van']
METRICS = ['val_macro_f1', 'test_macro_f1', 'test_micro_f1', 'test_hamming', 'test_subset_acc',
           'test_macro_f1_fixed05', 'mean_auc_test', 'train_macro_f1', 'int8_macro_f1', 'int8_hamming']
CONTRASTS = [
    ('s6_kd', 's6_van', 'KD vs vanilla (inisialisasi teacher)'),
    ('s6g_kd', 's6g_van', 'KD vs vanilla (inisialisasi generik)'),
    ('s6_kd', 's6g_kd', 'inisialisasi teacher vs generik (KD)'),
    ('s6_van', 's6g_van', 'inisialisasi teacher vs generik (vanilla)'),
    ('s6_kd', 'teacher', 'student 6-layer KD vs teacher'),
    ('s6_van', 'teacher', 'student 6-layer vanilla vs teacher'),
    ('lite_kd', 'lite_van', 'ultra-light: KD vs vanilla'),
    ('lite_kd', 's6_kd', 'ultra-light KD vs student 6-layer KD'),
]
N_BOOT = 10000


def fam_of(name):
    """Nama keluarga run tanpa akhiran _sd<n>. Contoh: s6_kd_sd42 -> s6_kd."""
    return re.sub(r'_sd\d+$', '', name)


def fmt_m(mean):
    return '-' if pd.isna(mean) else '%.4f' % mean


def fmt_ms(mean, sd):
    if pd.isna(mean):
        return '-'
    return '%.4f' % mean if pd.isna(sd) else '%.4f +/- %.4f' % (mean, sd)


def load_table():
    """Satu baris per run dari semua metrics.json. Hanya run dari mode yang sama yang dibaca."""
    # Nama run bisa muncul di lebih dari satu paket (paket R memakai nama yang sama dengan paket A,
    # tetapi di folder hasil lain). Tiap nama dibaca sekali, dan paket yang tercatat adalah paket
    # yang sedang dipilih.
    plan_by_name = {}
    for r in PLAN:
        plan_by_name.setdefault(r['name'], r)
        if r['package'] in PACKAGES:
            plan_by_name[r['name']] = r
    rows = []
    for name in list(dict.fromkeys([r['name'] for r in PLAN] + ['tfidf_logreg', 'tfidf_svc'])):
        m = read_metrics(name)
        if m is None or bool(m.get('smoke')) != SMOKE_TEST:
            continue
        assert m.get('split_hash') == SPLIT_HASH, 'run %s berasal dari split data yang berbeda' % name
        p = plan_by_name.get(name, {})
        i8 = m.get('int8') or {}
        rows.append({
            'name': name, 'family': fam_of(name), 'kind': m['kind'], 'seed': m.get('seed'),
            'package': p.get('package', '-'), 'params_M': (m['params'] / 1e6) if m.get('params') else np.nan,
            'n_layers': m.get('n_layers'), 'alpha': m.get('alpha'), 'T': m.get('temperature'),
            'lr': m.get('lr'), 'fraction': p.get('fraction'),
            'val_macro_f1': m['val']['macro_f1'], 'test_macro_f1': m['test']['macro_f1'],
            'test_micro_f1': m['test']['micro_f1'], 'test_hamming': m['test']['hamming'],
            'test_subset_acc': m['test']['subset_acc'], 'test_macro_f1_fixed05': m['test_fixed05']['macro_f1'],
            'mean_auc_test': m.get('mean_auc_test'), 'train_macro_f1': m['train']['macro_f1'],
            'epochs_run': m.get('epochs_run'), 'sec_total': m.get('seconds_total'),
            'int8_macro_f1': (i8.get('test') or {}).get('macro_f1'),
            'int8_hamming': (i8.get('test') or {}).get('hamming'),
            'fp32_size_mb': i8.get('size_fp32_mb'), 'int8_size_mb': i8.get('size_int8_mb'),
            'int8_prob_diff': i8.get('mean_abs_prob_diff_vs_fp32'),
            'export_variant': i8.get('export_variant'), 'int8_error': i8.get('error'),
            'int8_left': i8.get('int8_unquantized_weight_matmul'),
            'env': json.dumps(m.get('env') or {}, sort_keys=True),
        })
    return pd.DataFrame(rows)


def summarize(T):
    """Rata-rata dan simpangan baku per keluarga run (antar seed)."""
    recs = []
    for fam, g in T.groupby('family', sort=False):
        rec = {'family': fam, 'n_runs': len(g), 'n_seeds': int(g['seed'].dropna().nunique()),
               'n_int8': int(g['int8_macro_f1'].notna().sum()),
               'params_M': float(g['params_M'].max()) if g['params_M'].notna().any() else np.nan}
        for c in METRICS:
            v = pd.to_numeric(g[c], errors='coerce').dropna()
            rec[c + '_mean'] = float(v.mean()) if len(v) else np.nan
            rec[c + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        for c in ('int8_size_mb', 'fp32_size_mb'):
            v = pd.to_numeric(g[c], errors='coerce').dropna()
            rec[c] = float(v.iloc[0]) if len(v) else np.nan
        recs.append(rec)
    S = pd.DataFrame(recs).set_index('family')
    order = [f for f in FAMILY_ORDER if f in S.index] + [f for f in sorted(S.index) if f not in FAMILY_ORDER]
    return S.loc[order]


def display_summary(S):
    ref = S.loc['teacher', 'test_macro_f1_mean'] if 'teacher' in S.index else np.nan
    out = pd.DataFrame({
        'n': S['n_runs'], 'params(M)': S['params_M'].map(lambda v: '-' if pd.isna(v) else '%.1f' % v),
        'val Macro-F1': S['val_macro_f1_mean'].map(fmt_m),
        'test Macro-F1': [fmt_ms(a, b) for a, b in zip(S['test_macro_f1_mean'], S['test_macro_f1_sd'])],
        'Micro-F1': [fmt_ms(a, b) for a, b in zip(S['test_micro_f1_mean'], S['test_micro_f1_sd'])],
        'Hamming': [fmt_ms(a, b) for a, b in zip(S['test_hamming_mean'], S['test_hamming_sd'])],
        '% of teacher': (100 * S['test_macro_f1_mean'] / ref).round(1),
        'INT8 Macro-F1': [fmt_ms(a, b) for a, b in zip(S['int8_macro_f1_mean'], S['int8_macro_f1_sd'])],
        'INT8 n': S['n_int8'], 'FP32 MB': S['fp32_size_mb'].round(1), 'INT8 MB': S['int8_size_mb'].round(1),
    })
    print(out.to_string())
    return out


def paired_test(T, fa, fb, col):
    """Uji berpasangan antar seed: beda mean, CI 95%, paired t-test, Wilcoxon, Cohen's dz,
    dan CI bootstrap berpasangan (seed di-resample, N_BOOT kali)."""
    a = T[(T['family'] == fa) & T['seed'].notna()].set_index('seed')[col].astype(float).dropna()
    b = T[(T['family'] == fb) & T['seed'].notna()].set_index('seed')[col].astype(float).dropna()
    seeds = sorted(set(a.index) & set(b.index))
    if len(seeds) < 2:
        return None
    x, y = a.loc[seeds].values, b.loc[seeds].values
    d = x - y
    n = len(d)
    sd = d.std(ddof=1)
    if sd > 0:
        t, p_t = stats.ttest_rel(x, y)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    else:                        # semua beda persis nol
        t, p_t, half = 0.0, 1.0, 0.0
    try:
        p_w = float(stats.wilcoxon(x, y).pvalue) if (d != 0).any() else 1.0
    except Exception:
        p_w = np.nan
    idx = np.random.default_rng(0).integers(0, n, (N_BOOT, n))
    boots = d[idx].mean(axis=1)
    return {'a': fa, 'b': fb, 'metric': col, 'n': n, 'mean_a': x.mean(), 'mean_b': y.mean(),
            'diff': d.mean(), 'ci95_lo': d.mean() - half, 'ci95_hi': d.mean() + half,
            'boot_ci95_lo': float(np.percentile(boots, 2.5)), 'boot_ci95_hi': float(np.percentile(boots, 97.5)),
            't': float(t), 'p_ttest': float(p_t), 'p_wilcoxon': p_w,
            'dz': float(d.mean() / sd) if sd > 0 else (0.0 if d.mean() == 0 else np.nan),
            'wins_a': int((d > 0).sum()), 'wins_b': int((d < 0).sum()), 'ties': int((d == 0).sum())}


def holm(pvals):
    """Koreksi Holm-Bonferroni untuk beberapa p-value."""
    p = np.asarray(pvals, dtype=float)
    adj = np.full(len(p), np.nan)
    idx = sorted([i for i in range(len(p)) if not np.isnan(p[i])], key=lambda i: p[i])
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - rank) * p[i]))
        adj[i] = run
    return adj


def run_contrasts(T):
    recs = []
    for fa, fb, label in CONTRASTS:
        for col in ('test_macro_f1', 'int8_macro_f1'):
            r = paired_test(T, fa, fb, col)
            if r:
                r['label'] = label
                recs.append(r)
    if not recs:
        return pd.DataFrame()
    D = pd.DataFrame(recs)
    D['p_holm'] = np.nan
    for _, g in D.groupby('metric'):
        D.loc[g.index, 'p_holm'] = holm(g['p_ttest'].values)
    return D[['label', 'a', 'b', 'metric', 'n', 'mean_a', 'mean_b', 'diff', 'ci95_lo', 'ci95_hi',
              'boot_ci95_lo', 'boot_ci95_hi', 't', 'p_ttest', 'p_holm', 'p_wilcoxon', 'dz',
              'wins_a', 'wins_b', 'ties']]


def print_contrasts(D):
    for _, r in D.iterrows():
        print('%s  [%s]  n=%d' % (r['label'], r['metric'], r['n']))
        print('   %s %.4f  vs  %s %.4f  |  beda %+.4f  (CI 95%%: %+.4f .. %+.4f)'
              % (r['a'], r['mean_a'], r['b'], r['mean_b'], r['diff'], r['ci95_lo'], r['ci95_hi']))
        print('   t=%.2f, p=%.4f, Holm p=%.4f | Wilcoxon p=%.4f | dz=%.2f | %s menang %d, %s menang %d, seri %d'
              % (r['t'], r['p_ttest'], r['p_holm'], r['p_wilcoxon'], r['dz'],
                 r['a'], r['wins_a'], r['b'], r['wins_b'], r['ties']))


def fp32_vs_int8(T):
    recs = []
    for fam, g in T[T['int8_macro_f1'].notna()].groupby('family', sort=False):
        a, b = g['test_macro_f1'].values.astype(float), g['int8_macro_f1'].values.astype(float)
        d = a - b
        n = len(d)
        sd = d.std(ddof=1) if n > 1 else np.nan
        rec = {'family': fam, 'n': n, 'fp32_macro_f1': a.mean(), 'int8_macro_f1': b.mean(),
               'drop': d.mean(), 'drop_sd': sd,
               'p_ttest': float(stats.ttest_rel(a, b).pvalue) if (n > 1 and sd > 0) else np.nan}
        for c in ('fp32_size_mb', 'int8_size_mb'):
            v = pd.to_numeric(g[c], errors='coerce').dropna()
            rec[c] = float(v.iloc[0]) if len(v) else np.nan
        rec['export_variant'] = '|'.join(sorted(set(v for v in g['export_variant'].dropna())))
        recs.append(rec)
    if not recs:
        return pd.DataFrame()
    Q = pd.DataFrame(recs).set_index('family')
    return Q.loc[[f for f in FAMILY_ORDER if f in Q.index] + [f for f in sorted(Q.index) if f not in FAMILY_ORDER]]


def sensitivity_table(T):
    """Run paket C dan D, satu baris per konfigurasi, dengan baris pembanding (konfigurasi utama)."""
    S = T[T['family'].str.match(r'^(sens_|de\d+_)')]
    if S.empty:
        return pd.DataFrame()

    def agg(g):
        first = lambda c: (g[c].dropna().iloc[0] if g[c].notna().any() else np.nan)
        return pd.Series({
            'n': len(g), 'fraction': first('fraction'), 'alpha': first('alpha'), 'T': first('T'),
            'layers': first('n_layers'), 'lr': first('lr'),
            'val_mean': g['val_macro_f1'].mean(), 'val_sd': g['val_macro_f1'].std(ddof=1) if len(g) > 1 else np.nan,
            'test_mean': g['test_macro_f1'].mean(), 'test_sd': g['test_macro_f1'].std(ddof=1) if len(g) > 1 else np.nan,
            'int8_mean': g['int8_macro_f1'].mean(), 'epochs_mean': g['epochs_run'].mean()})

    parts = []
    for ref_name, pattern in (('s6_kd', r'^(sens_s6kd|de\d+_)'), ('lite_kd', r'^sens_litekd')):
        sub = S[S['family'].str.match(pattern)]
        if sub.empty:
            continue
        rows = pd.DataFrame({fam: agg(g) for fam, g in sub.groupby('family', sort=False)}).T
        ref = T[T['name'] == '%s_sd%d' % (ref_name, SENS_SEED)]
        if not ref.empty:
            rows.loc['(utama) ' + ref_name] = agg(ref)
        parts.append(rows)
    X = pd.concat(parts)
    X = X.sort_values('val_mean', ascending=False)
    X['n'] = X['n'].astype(int)
    X['val Macro-F1'] = [fmt_ms(a, b) for a, b in zip(X['val_mean'], X['val_sd'])]
    X['test Macro-F1'] = [fmt_ms(a, b) for a, b in zip(X['test_mean'], X['test_sd'])]
    X['INT8 Macro-F1'] = X['int8_mean'].map(fmt_m)
    X['lr'] = X['lr'].map(lambda v: '-' if pd.isna(v) else '%g' % v)
    X['fraction'] = X['fraction'].map(lambda v: '-' if pd.isna(v) else '%g' % v)
    X['alpha'] = X['alpha'].map(lambda v: '-' if pd.isna(v) else '%g' % v)
    X['T'] = X['T'].map(lambda v: '-' if pd.isna(v) else '%g' % v)
    X['layers'] = X['layers'].map(lambda v: '-' if pd.isna(v) else '%g' % v)
    return X[['n', 'fraction', 'alpha', 'T', 'layers', 'lr', 'val Macro-F1', 'test Macro-F1', 'INT8 Macro-F1']]


def per_label_long(key):
    recs = {}
    for r in PLAN:
        m = read_metrics(r['name'])
        if m and bool(m.get('smoke')) == SMOKE_TEST and m.get(key) and m.get('label_cols') == LABEL_COLS:
            recs[r['name']] = m[key]
    if not recs:
        return pd.DataFrame()
    L = pd.DataFrame.from_dict(recs, orient='index', columns=LABEL_COLS).astype(float)
    L['family'] = [fam_of(i) for i in L.index]
    return L


# ---------------- eksekusi ----------------
T = load_table()
if T.empty:
    print('Belum ada hasil untuk dianalisis. Jalankan CELL 9 dulu.')
else:
    if SMOKE_TEST or DEV_TINY:
        print('!!! MODE UJI (%s): hasil uji cepat, BUKAN hasil eksperimen !!!'
              % ('SMOKE' if SMOKE_TEST else 'model mini'))
    _sel = selected_runs()
    print('run selesai: %d dari %d yang dipilih' % (sum(is_done(r['name']) for r in _sel), len(_sel)))
    _envs = [json.loads(e) for e in T['env'].unique() if e != '{}']
    for _e in _envs:
        print('lingkungan run: GPU %s | Python %s | torch %s (CUDA %s) | transformers %s | scikit-learn %s'
              % (_e.get('gpu'), _e.get('python'), _e.get('torch'), _e.get('cuda'),
                 _e.get('transformers'), _e.get('scikit_learn')))
    if len(_envs) > 1:
        print('>>> PERINGATAN: hasil berasal dari %d lingkungan yang berbeda (GPU atau versi pustaka). '
              'Jangan digabung tanpa dicatat di naskah.' % len(_envs))
    _part = T[T['int8_left'].fillna(0) > 0]
    if not _part.empty:
        print('>>> PERINGATAN: pada %d run kuantisasi INT8 hanya sebagian (ada MatMul berbobot yang tetap FP32): %s'
              % (len(_part), ', '.join(_part['name'][:8])))
    S = summarize(T)
    T.to_csv(os.path.join(SUMMARY_DIR, 'all_runs.csv'), index=False)
    S.to_csv(os.path.join(SUMMARY_DIR, 'family_summary.csv'))
    print('\n=== Ringkasan per keluarga run (rata-rata +/- SD antar seed, test set) ===')
    display_summary(S)

    D = run_contrasts(T)
    if not D.empty:
        D.to_csv(os.path.join(SUMMARY_DIR, 'paired_tests.csv'), index=False)
        print('\n=== Uji berpasangan antar seed (beda = a - b) ===')
        print_contrasts(D)
    elif not SMOKE_TEST:
        print('\nUji berpasangan antar seed belum dapat dihitung: perlu minimal 2 seed per model.')
    else:
        print('\nUji berpasangan antar seed tidak dihitung di uji cepat (hanya seed 42); '
              'muncul pada run sesungguhnya.')

    Q = fp32_vs_int8(T)
    if not Q.empty:
        Q.to_csv(os.path.join(SUMMARY_DIR, 'fp32_vs_int8.csv'))
        print('\n=== Dampak kuantisasi INT8 (berpasangan antar run; drop = FP32 - INT8) ===')
        V = Q.copy()
        V['fp32'] = Q['fp32_macro_f1'].map(fmt_m)
        V['int8'] = Q['int8_macro_f1'].map(fmt_m)
        V['drop'] = [fmt_ms(a, b) for a, b in zip(Q['drop'], Q['drop_sd'])]
        V['p'] = Q['p_ttest'].map(lambda v: '-' if pd.isna(v) else '%.4f' % v)
        print(V[['n', 'fp32', 'int8', 'drop', 'p', 'fp32_size_mb', 'int8_size_mb', 'export_variant']]
              .round(3).to_string())

    X = sensitivity_table(T)
    if not X.empty:
        X.to_csv(os.path.join(SUMMARY_DIR, 'sensitivity.csv'))
        print('\n=== Sensitivitas hiperparameter (diperingkat menurut Macro-F1 VALIDASI) ===')
        print(X.to_string())

    for key, fn in (('per_label_f1_test', 'per_label_f1'), ('per_label_auc_test', 'per_label_auc')):
        L = per_label_long(key)
        if L.empty:
            continue
        L.round(4).to_csv(os.path.join(SUMMARY_DIR, fn + '_all_runs.csv'))
        fams = [f for f in FAMILY_ORDER if f in set(L['family'])]
        M = L.groupby('family').mean(numeric_only=True).reindex(fams + [f for f in sorted(set(L['family'])) if f not in fams])
        M.round(4).to_csv(os.path.join(SUMMARY_DIR, fn + '.csv'))
        print('\n=== %s per label (rata-rata antar run) ===' % key)
        print(M.round(3).to_string())

    print('\nFile hasil analisis tersimpan di:', SUMMARY_DIR)
