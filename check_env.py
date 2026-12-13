"""Pemeriksaan lingkungan sebelum menjalankan eksperimen revisi MJI2627.
Jalankan setelah setup_env.sh:
    .venv/bin/python check_env.py
Keluar dengan kode 1 bila ada yang belum siap."""
import importlib
import os
import platform
import shutil
import sys
import urllib.request

DATA_URL = ('https://raw.githubusercontent.com/okkyibrohim/'
            'id-multi-label-hate-speech-and-abusive-language-detection/master/re_dataset.csv')
MODEL_URLS = ['https://huggingface.co/api/models/indobenchmark/indobert-base-p1',
              'https://huggingface.co/api/models/indobenchmark/indobert-lite-base-p1']
PACKAGES = ['torch', 'transformers', 'tokenizers', 'sklearn', 'pandas', 'numpy', 'scipy',
            'onnx', 'onnxruntime', 'onnxscript', 'accelerate', 'kagglehub', 'tqdm']

problems = []


def ok(msg):
    print('OK    ' + msg)


def bad(msg):
    print('GAGAL ' + msg)
    problems.append(msg)


print('Python %s | %s | folder %s' % (platform.python_version(), platform.platform(), os.getcwd()))
if sys.version_info < (3, 11):
    bad('Python harus 3.11 atau baru; jalankan ulang setup_env.sh')
if os.getcwd().startswith('/mnt/'):
    bad('Folder ini berada di /mnt/ (drive Windows). Salin folder ke filesystem Linux (mis. ~/mji2627); '
        'menjalankan dari /mnt/ sangat lambat.')

for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        ok('%-13s %s' % (name, getattr(mod, '__version__', '?')))
    except Exception as e:
        bad('%-13s tidak dapat diimpor: %s: %s' % (name, type(e).__name__, str(e)[:120]))

try:
    import torch
    print('CUDA tersedia di torch: %s | versi CUDA: %s' % (torch.cuda.is_available(), torch.version.cuda))
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        ok('GPU %s | VRAM %.1f GB | kemampuan komputasi %d.%d' % (p.name, p.total_memory / 1024 ** 3, p.major, p.minor))
        x = torch.randn(256, 256, device='cuda')
        ok('uji hitung di GPU: %.1f' % (x @ x).sum().item())
    else:
        bad('GPU tidak terdeteksi oleh torch. Perbaiki sebelum run sesungguhnya (lihat README, tabel masalah).')
except Exception as e:
    bad('torch tidak dapat dipakai: %s: %s' % (type(e).__name__, str(e)[:200]))

free_gb = shutil.disk_usage(os.getcwd()).free / 1024 ** 3
if free_gb < 6:
    bad('ruang kosong tinggal %.1f GB (perlu sekitar 6 GB)' % free_gb)
else:
    ok('ruang kosong %.0f GB' % free_gb)

for url in MODEL_URLS + [DATA_URL]:
    try:
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'python-urllib'})
        with urllib.request.urlopen(req, timeout=25) as r:
            ok('jaringan   HTTP %d  %s' % (r.status, url.split('/')[2]))
    except Exception as e:
        bad('jaringan   %s tidak terjangkau: %s: %s' % (url.split('/')[2], type(e).__name__, str(e)[:120]))

print()
if problems:
    print('BELUM SIAP: %d masalah. Perbaiki dulu (lihat README.md, bagian Troubleshooting).' % len(problems))
    sys.exit(1)
print('LINGKUNGAN SIAP. Lanjut ke: bash run_wsl.sh smoke')
