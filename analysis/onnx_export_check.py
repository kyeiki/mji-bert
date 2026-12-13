"""Memeriksa model ONNX hasil ekspor (``revision_v2/export``) dengan ONNX Runtime CPU.

Setiap file dieksekusi pada seluruh contoh test, lalu Macro-F1-nya dibandingkan dengan angka
di ``metrics.json`` run seed 42 yang bersangkutan. Ini memastikan file yang akan dipakai di
benchmark perangkat adalah model yang sama dengan yang dilaporkan di naskah.

Pemakaian (dari akar repo):
    python -I analysis/onnx_export_check.py --results revision_v2 [--data re_dataset.csv]
"""
import argparse
import json
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import onnx
import onnxruntime as ort
from sklearn.metrics import f1_score

from revision_v2_analysis import load_data

FILES = [('teacher', 'teacher_sd42'), ('student6', 's6_kd_sd42'), ('student_lite', 'lite_kd_sd42')]
BATCH = 32


def clean_text(t):
    """Sama seperti CELL 4 notebook."""
    t = str(t).strip('"\'')
    t = re.sub(r'\\[nrt]', ' ', t)
    t = re.sub(r'\\x[0-9a-fA-F]{2}', ' ', t)
    t = re.sub(r'(^|\s)RT(\s|$)', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()


def load_vocab_tokenizer(path):
    """Tokenizer WordPiece dari berkas kosakata yang ikut diekspor.

    Di transformers 5 argumen `vocab_file` masuk ke **kwargs dan diabaikan tanpa error: hasilnya
    tokenizer 5 token dan semua kata menjadi [UNK]. Karena itu kosakata dimuat lewat argumen
    `vocab` dan jumlah token diperiksa terhadap jumlah baris berkas."""
    from transformers import BertTokenizer
    with open(path, encoding='utf-8') as f:
        n_lines = sum(1 for line in f if line.strip())
    tok = BertTokenizer(vocab=path)
    assert abs(len(tok) - n_lines) <= 1, 'kosakata tidak termuat: %d token, berkas %d baris' % (len(tok), n_lines)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='revision_v2')
    ap.add_argument('--data', required=True)
    ap.add_argument('--only', default='all', choices=('all', 'fp32', 'int8'))
    args = ap.parse_args()
    kinds = ('fp32', 'int8') if args.only == 'all' else (args.only,)
    exp = os.path.join(args.results, 'export')

    df, labels = load_data(args.data)
    with open(os.path.join(args.results, 'split_indices.json'), encoding='utf-8') as f:
        test_idx = json.load(f)['test']
    test = df.iloc[np.asarray(test_idx, dtype=np.int64)].reset_index(drop=True)
    y = test[labels].astype(int).values
    texts = [clean_text(t) for t in test['Tweet']]

    worst = {'fp32': 0.0, 'int8': 0.0}
    for stem, run in FILES:
        with open(os.path.join(args.results, 'runs', run, 'metrics.json'), encoding='utf-8') as f:
            m = json.load(f)
        ths = np.asarray(m['thresholds'], dtype=float)[None, :]
        tok = load_vocab_tokenizer(os.path.join(exp, stem + '_fp32.onnx.vocab'))
        print('%-13s kosakata %d token' % (stem, len(tok)))
        enc = tok(texts, max_length=128, padding='max_length', truncation=True, return_tensors='np')
        ids, mask = enc['input_ids'].astype(np.int64), enc['attention_mask'].astype(np.int64)
        for kind in kinds:
            path = os.path.join(exp, '%s_%s.onnx' % (stem, kind))
            g = onnx.load(path).graph
            inits = {i.name for i in g.initializer}
            n_q = sum(1 for n in g.node if n.op_type == 'MatMulInteger')
            n_left = sum(1 for n in g.node if n.op_type == 'MatMul' and n.input[1] in inits)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 8          # tanpa ini sesi berjalan satu thread (±10× lebih lambat)
            sess = ort.InferenceSession(path, sess_options=so, providers=['CPUExecutionProvider'])
            names = [i.name for i in sess.get_inputs()]
            assert names == ['input_ids', 'attention_mask'], names
            out, t0 = [], time.time()
            for i in range(0, len(ids), BATCH):
                logits = sess.run(None, {'input_ids': ids[i:i + BATCH], 'attention_mask': mask[i:i + BATCH]})[0]
                out.append(1.0 / (1.0 + np.exp(-logits.astype(np.float64))))
            probs = np.vstack(out)
            f1 = float(f1_score(y, (probs >= ths).astype(int), average='macro', zero_division=0))
            ref = m['test']['macro_f1'] if kind == 'fp32' else m['int8']['test']['macro_f1']
            worst[kind] = max(worst[kind], abs(f1 - ref))
            print('%-13s %-4s | %6.1f MB | MatMulInteger %2d, MatMul berbobot tersisa %d | Macro-F1 ORT-CPU %.4f vs tercatat %.4f (selisih %+.4f) | %.0f s'
                  % (stem, kind, os.path.getsize(path) / 1e6, n_q, n_left, f1, ref, f1 - ref, time.time() - t0))
            if kind == 'int8':
                saved = np.load(os.path.join(args.results, 'runs', run, 'probs_test.npy'), allow_pickle=False)
                flips = int(((probs >= ths) != (saved >= ths)).sum())
                print('             |Δprob| terhadap FP32 tersimpan: di sini %.4f, tercatat di mesin run %.4f | keputusan label yang berubah: %d dari %d'
                      % (np.abs(probs - saved).mean(), m['int8']['mean_abs_prob_diff_vs_fp32'], flips, saved.size))
    print('selisih terbesar: FP32 %.4f, INT8 %.4f' % (worst['fp32'], worst['int8']))


if __name__ == '__main__':
    main()
