# Compressing IndoBERT via Knowledge Distillation and INT8 Quantization for Multi-Label Hate Speech Detection

Code, raw results, and the Android benchmark application for the manuscript of the same title,
submitted to *Media Jurnal Informatika* (manuscript MJI2627). The study fine-tunes IndoBERT-base
as a teacher, distils it into a six-layer student and an ultra-light student for 12-label
hate-speech and abusive-language classification of Indonesian tweets, quantizes the models to
INT8, and measures their inference cost on Android.

Every number reported below can be traced to a file in this repository;
[Verifying the reported numbers](#verifying-the-reported-numbers) lists where each one comes from.

**Status.** The manuscript is under revision. The training runs in `revision_v2/` were executed on
12 December 2026 in one environment, and the Android benchmark was run on 13 December 2026 with the
exported models, on the Android Emulator, on a Sharp Aquos R3, and on a POCO F6. The epoch-cap check
in `revision_v2_ep16/` was run on 13 December 2026 in the same environment as the training runs. The
numbers in the originally submitted version of the manuscript came from an earlier protocol with a
different data split; this code does not reproduce them.

## Contents

| Path | Content |
|---|---|
| `MJI_Revision_Experiments.ipynb` | All experiments as a Jupyter notebook (Colab or local Jupyter) |
| `run_experiments.py`, `run_wsl.sh`, `setup_env.sh`, `check_env.py`, `requirements.txt` | The same pipeline as a script, for long runs on Linux or WSL |
| `revision_v2/` | Raw results of the 81 training runs and the 2 TF-IDF baselines: metrics, per-example probabilities, summaries, split indices, environment record |
| `revision_v2_ep16/` | Epoch-cap check: the same five model families retrained from seeds 42–46 with a 16-epoch cap (25 runs) |
| `analysis/` | Scripts that recompute the reported numbers from the raw results, and their output: 13 CSV tables, 6 figures, logs; `out_ep16/` holds the epoch-cap comparison (3 CSV tables, 1 figure) |
| `android_benchmark/IndoBERTBenchmark/` | Android benchmark application (Kotlin, ONNX Runtime 1.17.0) |
| `android_benchmark/results_v2/` | Output of every benchmark run, device information, host-load and sensor logs, the list of excluded measurements, summary tables |
| `android_benchmark/benchmark_results.md` | Benchmark tables and notes (Indonesian) |

The ONNX models, the compiled APK, and the dataset are not in the git repository; see
[Not included](#not-included).

## Results

### Classification accuracy

Test Macro-F1 on the 1,312 held-out tweets, with one decision threshold per label tuned on the
validation set. Values are mean ± SD over seeds; `n` is the number of seeds.

| Model | n | Params (M) | FP32 / INT8 (MB) | Test Macro-F1 | INT8 Macro-F1 |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 1 | – | – | 0.684 | – |
| TF-IDF + linear SVM | 1 | – | – | 0.671 | – |
| Teacher: IndoBERT-base, 12 layers | 10 | 124.5 | 498.1 / 125.3 | 0.746 ± 0.008 | 0.746 ± 0.006 |
| Student 6-layer, teacher init., KD | 10 | 81.9 | 327.8 / 82.4 | 0.722 ± 0.010 | 0.723 ± 0.010 |
| Student 6-layer, teacher init., hard labels only | 10 | 81.9 | 327.8 / 82.4 | 0.716 ± 0.010 | 0.715 ± 0.011 |
| Student 6-layer, generic init., KD | 5 | 81.9 | 327.8 / 82.4 | 0.716 ± 0.007 | 0.715 ± 0.008 |
| Student 6-layer, generic init., hard labels only | 5 | 81.9 | 327.8 / 82.4 | 0.717 ± 0.004 | 0.718 ± 0.007 |
| Student ultra-light, KD | 5 | 11.7 | 47.1 / 12.4 | 0.737 ± 0.005 | 0.739 ± 0.005 |
| Student ultra-light, hard labels only | 5 | 11.7 | 47.1 / 12.4 | 0.735 ± 0.012 | 0.732 ± 0.010 |

"KD" is knowledge distillation from the fine-tuned teacher of the same seed; "hard labels only" is
the same architecture trained without distillation; "teacher init." means the six-layer student
starts from the teacher's layers 0, 2, 4, 6, 8, and 10, "generic init." from a generic six-layer
IndoBERT. The six-layer KD student is 0.024 below the teacher. Distillation changes its Macro-F1 by
+0.007 compared with hard labels alone (it wins 7 of 10 seeds; p = 0.053 before correction for
multiple comparisons), so the effect is small. INT8 quantization changes the mean Macro-F1 by at
most 0.0024 in every model family. The paired tests behind these statements are in
`analysis/out/table_paired_seed.csv`; the data-efficiency runs (25% and 50% of the training data)
are in `analysis/out/table_data_efficiency.csv`.

### Epoch-cap check

The main protocol stops training after at most 8 epochs (patience 2), and many runs reached that
cap, so the same five model families were retrained from seeds 42–46 with a 16-epoch cap. Because
the learning rate decays linearly to zero at the end of the cap, these are retrainings with twice
the budget, not continuations of the 8-epoch runs.

| Model (seeds 42–46, n = 5) | 8-epoch cap | 16-epoch cap | Difference [95% CI] | Runs ended by early stopping |
|---|---|---|---|---|
| Teacher | 0.744 ± 0.009 | 0.743 ± 0.008 | −0.0007 [−0.0122, +0.0108] | 5 of 5 |
| Student 6-layer, teacher init., KD | 0.716 ± 0.010 | 0.715 ± 0.006 | −0.0006 [−0.0125, +0.0112] | 5 of 5 |
| Student 6-layer, teacher init., hard labels only | 0.714 ± 0.010 | 0.711 ± 0.009 | −0.0036 [−0.0171, +0.0099] | 5 of 5 |
| Student ultra-light, KD | 0.737 ± 0.005 | 0.728 ± 0.025 | −0.0092 [−0.0396, +0.0213] | 4 of 5 |
| Student ultra-light, hard labels only | 0.735 ± 0.012 | 0.723 ± 0.010 | −0.0116 [−0.0337, +0.0105] | 5 of 5 |

Test Macro-F1, mean ± SD over seeds. Doubling the epoch cap did not raise test Macro-F1: every
confidence interval includes zero (p = 0.22–0.89). Early stopping ended 24 of the 25 runs before
the cap, and the best checkpoint lay after epoch 8 in five runs only (teacher seeds 42 and 44;
ultra-light KD seeds 42, 44, and 45). The contrasts of the main analysis keep their direction under
the 16-epoch cap. Distillation versus hard labels for the six-layer student is +0.0043
[−0.0005, +0.0090] (p = 0.067, Holm 0.268), against +0.0013 for the same seeds under the 8-epoch
cap. Two runs stopped early under the stretched learning-rate schedule (six-layer KD seed 44 after
3 epochs; ultra-light KD seed 43 after 5 epochs, test Macro-F1 0.684). The ultra-light student
therefore varies more under the 16-epoch cap, and its advantage over the six-layer KD student is
then +0.0132 [−0.0151, +0.0415] and no longer significant (p = 0.265), although it is higher in 4
of the 5 seeds. Per-run values are in `analysis/out_ep16/ep16_runs.csv`, the tests in
`ep16_contrasts.csv`.

### Inference cost on Android

Median latency over separate runs of the application, with the range of the run medians in
brackets; PSS is the median total proportional set size of the process after inference (for the
POCO F6, with each model loaded alone; see below). Each run does 10 warm-up and 100 timed
inferences at sequence length 128, batch 1.

| Model | Size (MB) | Emulator, 2 cores (ms) | PSS (MB) | Emulator, 4 cores (ms) | PSS (MB) | Aquos R3 (ms) | PSS (MB) | POCO F6 (ms) | PSS alone (MB) |
|---|---|---|---|---|---|---|---|---|---|
| Teacher FP32 | 498.1 | 257 [248–275] | 905 | 148 [147–150] | 905 | 281 [275–283] | 909 | 277 [272–322] | 977 |
| Teacher INT8 | 125.3 | 143 [134–149] | 284 | 75 [74–77] | 286 | 102 [101–103] | 278 | 79 [72–95] | 386 |
| Student 6-layer FP32 | 327.8 | 133 [125–170] | 563 | 74 [74–76] | 560 | 126 [124–127] | 556 | 103 [102–131] | 634 |
| Student 6-layer INT8 | 82.4 | 71 [66–100] | 194 | 38 [37–39] | 193 | 48 [47–49] | 187 | 39 [36–40] | 279 |
| Student ultra-light FP32 | 47.1 | 257 [245–312] | 456 | 148 [146–157] | 458 | 273 [267–274] | 435 | 273 [269–297] | 530 |
| Student ultra-light INT8 | 12.4 | 136 [131–193] | 174 | 75 [74–75] | 174 | 98 [98–100] | 164 | 82 [73–98] | 247 |

The emulator columns are controlled estimates, not measurements on physical phones. They were taken
with Android Emulator 37.2.13 (x86_64 Google Play image, Android 17 / API 37) with the guest limited
to 2 or 4 CPU cores. Both profiles had 4 GB of RAM, because the emulator raises `-memory 2048` to
4096 MB for this image, so the 2-core profile stands for a slow CPU, not for low memory. Emulator
latency also follows the load of the host computer — with the host in heavy use every model ran
about twice as slow — so the table uses five runs taken while the host was quiet; the three
discarded runs are kept in `android_benchmark/results_v2/` together with a log of the host load.

The Aquos R3 (Snapdragon 855, 6 GB, Android 11) is a physical phone. Its column uses five runs
taken with at least five minutes of cooling between them, each started after the CPU frequency
limits were back at their hardware maximum. An earlier series of five consecutive runs with
60-second pauses showed thermal throttling: from the third run on, the teacher models were almost
two times slower (teacher FP32 528 and 549 ms, teacher INT8 185–210 ms) while the four smaller
models moved by 2–5%. Right after that series the phone's CPU frequency limits were lowered, and a
run after nine minutes of cooling gave the fast values again. The throttled measurements are
marked in `android_benchmark/results_v2/exclusions.csv` and are not used in the table; the
consecutive series is kept in the results as evidence of the behaviour under sustained load. The
phone was charging over USB during the runs (battery 65%) and airplane mode was off. Its PSS comes
from these sequential runs; a later check with each model loaded alone gave values 0–18 MB lower
(`android_benchmark/results_v2/aquos_r3_solo/`).

The POCO F6 (Snapdragon 8s Gen 3, 12 GB, Android 16) is a physical phone that throttles within
seconds. Its CPU frequency limits step down 10–15 s after the load starts (2.57 → 2.19 → 2.07 →
1.92 GHz on the A720 cores; 2.67 → 2.30 → 2.15 GHz on the X4) and reach 1.59 and 1.46 GHz under
sustained load; they return to the resting values 2–5 minutes after the load stops. Runs started
after five minutes of cooling therefore gave stable medians only for the long FP32 measurements,
while the short INT8 measurements moved with the limits (student 6-layer INT8 26–70 ms across five
runs). Its column uses a consecutive series of six runs with 30-s pauses, without the first run,
which served as warm-up. In runs 2–6 the last five models ran at 1.59 / 1.46 GHz. Student 6-layer
FP32, the first model, was measured about 20 s after the previous run ended, while the X4 limit had
partly recovered, so its value is on the fast side; with the limits equal for both, the teacher
took 2.1–2.5× longer. The phone was charging over USB (battery 85–86%, 39.7–41.8 °C during these
runs) with airplane mode on. On this phone, PSS from a sequential run still included memory of the
previously loaded model (student 6-layer INT8 433–456 MB in sequence against 279 MB alone), so its
PSS was measured with each model loaded alone
(`android_benchmark/results_v2/pocof6_solo/`). Measured alone, PSS on the POCO F6 is 78–118 MB
higher than on the Aquos R3 for every model. Device details, all series, and sensor logs are
described in `android_benchmark/results_v2/device_info_pocof6.txt` and `device_info_aquosr3.txt`.

INT8 is 1.8–2.0× faster than FP32 on the emulator, 2.6–2.8× on the Aquos R3, and 2.6–3.5× on the
POCO F6. It lowers PSS by 62–69% on the emulator and the Aquos R3 and by 53–60% on the POCO F6
(measured alone). The six-layer student runs about twice as fast as the teacher. The ultra-light
student has 9% of the teacher's parameters but the same latency everywhere, because it executes 12
layers of BERT-base width with weights shared across layers: sharing saves storage, not
computation. The Aquos R3 is slower than the 4-core emulator for every model; against the 2-core emulator its
INT8 models are faster (48–102 ms against 71–143 ms) and its FP32 models are about equal (126–281 ms
against 133–257 ms). On the POCO F6 under sustained load, INT8 models ran about as fast as on the
4-core emulator (student 6-layer INT8 39 ms against 38 ms; teacher INT8 79 against 75 ms) and faster
than on the Aquos R3 (48 and 102 ms), while FP32 models were about as slow as on the Aquos R3
(teacher FP32 277 against 281 ms) and slower than on the 4-core emulator (148 ms). Emulator numbers
therefore do not predict a phone's latency in absolute terms, and on the POCO F6 the latency also
depends on how warm the phone is: teacher FP32 took 205–273 ms in the runs started cool and
275–344 ms in a later series on the warm phone.

## Reproducing the experiments

**Requirements.** An NVIDIA GPU (the reported runs used an RTX 4070 with 12 GB), Python 3.11,
about 6 GB of free disk, and access to PyPI, Hugging Face, and GitHub. The 81 runs took 8.9 hours
of training and evaluation on that GPU, and the 25 runs of the epoch-cap check 3.8 hours. The
reported environment is recorded in `revision_v2/versions.json` and `revision_v2/packages.txt`
(torch 2.15.0, transformers 5.22.0, scikit-learn 1.9.1, onnx 1.23.2, onnxruntime 1.32.0).

**Notebook.** Open `MJI_Revision_Experiments.ipynb` in Jupyter or Google Colab and run all cells.
Set `SMOKE_TEST = True` in cell 2 for a quick test on small data that also prints a time
projection; set it to `False` for the real runs. Results go to `revision_v2/` next to the notebook
(on Colab: `MyDrive/MJI2627/revision_v2/`). Because this repository already contains the reported
results in `revision_v2/`, move that folder aside before re-running; otherwise every run is found
complete and skipped.

**What is run.** Every model is trained from several seeds, and each seed has its own teacher, so
that students can be compared with their teacher in pairs.

| Package | Content | Runs |
|---|---|---|
| A | 5 seeds × {teacher, 6-layer KD, 6-layer hard labels only, 6-layer generic-init KD, 6-layer generic-init hard labels only, ultra-light KD, ultra-light hard labels only} | 35 |
| B | 5 more seeds × {teacher, 6-layer KD, 6-layer hard labels only} | 15 |
| C | Sensitivity on seed 42: α × T (8 runs), 2 and 4 layers (2), learning rates (5) | 15 |
| D | 25% and 50% of the training data × {KD, hard labels only} × 3 seeds (12); α and T for the ultra-light student (4) | 16 |
| R | Epoch-cap check: 5 models × seeds 42–46 with a 16-epoch cap, written to `revision_v2_ep16/` | 25 |

Packages A–C are the required set (65 runs); D is optional. R is a robustness check of the epoch
cap, reported separately above. TF-IDF baselines (logistic regression and linear SVM) and INT8
evaluation run alongside.

**Headless on Linux or WSL.** Run from the repository root. Put the repository on a Linux file
system, not on `/mnt/c`.

```bash
bash setup_env.sh              # creates .venv (Python 3.11) and installs the packages
bash run_wsl.sh smoke          # quick test and time projection; writes revision_v2_smoke/
bash run_wsl.sh run            # packages A, B, C (65 runs) in the background
bash run_wsl.sh run A,B,C,D    # adds package D (16 runs) once A–C are complete
bash run_wsl.sh status         # progress; finished when it prints SEMUA RUN TERPILIH SELESAI
bash run_wsl.sh pack           # tar.gz of revision_v2/ without teacher weights
bash run_wsl.sh smoke16        # quick test of package R
bash run_wsl.sh run16          # package R (25 runs)
```

Finished runs are never repeated: after an interruption, run the same command again. The scripts
print their messages in Indonesian; the troubleshooting table below gives the meaning of the ones
that need action.

## Re-running the analysis

`analysis/revision_v2_analysis.py` recomputes every metric from the raw data and the saved
probabilities, compares them with the stored `metrics.json`, and regenerates the 13 tables and 6
figures. It needs `numpy`, `pandas`, `scipy`, `scikit-learn`, and `matplotlib`. Run it from the
repository root:

```bash
python analysis/revision_v2_analysis.py --results revision_v2 --out analysis/out --data re_dataset.csv
```

`--data` is optional; without it the script downloads `re_dataset.csv` from the dataset
repository. `--out` is the directory for the tables and figures; use a new directory to keep the
shipped output for comparison.

`analysis/onnx_export_check.py` runs the six exported ONNX models on the test set with ONNX
Runtime on the CPU and compares them with the recorded metrics. It needs `onnxruntime` and
`transformers` and the six exported models (cell 10 of the notebook, in `revision_v2/export/`):

```bash
python analysis/onnx_export_check.py --results revision_v2 --data re_dataset.csv
```

The FP32 models give exactly the recorded Macro-F1. The INT8 models depend slightly on the CPU
that executes them: on a different machine the same INT8 files moved Macro-F1 by up to 0.009
(`analysis/out/onnx_export_check.txt`).

`analysis/ep16_analysis.py` regenerates the epoch-cap comparison from the two result folders — the
per-run table, the paired tests per model family and for the manuscript contrasts on both caps, and
`fig_ep16.png` — without changing either folder:

```bash
python analysis/ep16_analysis.py --base revision_v2 --ep16 revision_v2_ep16 --out analysis/out_ep16
```

## Android benchmark

### What the application measures

The application loads every `.onnx` file in its `models/` folder in alphabetical order. For each
model it tokenizes one fixed sentence with the matching vocabulary, loads the model through a file
path, runs 10 warm-up and 100 timed inferences (sequence length 128, batch 1), and records latency
(mean, median, minimum, maximum), model load time, Java heap, and total PSS. It measures inference
cost only; accuracy is evaluated by the notebook. Each launch overwrites `results.txt` with one
line per model:

```
RESULT|<model>|<size_mb>|<mean_ms>|<median_ms>|<min_ms>|<max_ms>|<pss_mb>|<java_mb>
```

### Install and run

The benchmark needs the APK and six models from seed 42, which are not distributed with this
repository: export the models with cell 10 of the notebook (folder `revision_v2/export/`) and build
the APK from the source below. The models are teacher, six-layer student, and ultra-light student,
each as FP32 and INT8, plus one vocabulary file per model
(`<model>.onnx.vocab`). The teacher and the six-layer student share a 30,521-token vocabulary; the
ultra-light student has its own 29,999-token vocabulary.

```bash
adb install -r MJIBenchmark.apk
adb shell am start -n com.mji.benchmark/.MainActivity      # opens the app once so its folders exist
adb shell am force-stop com.mji.benchmark
MODELS=/sdcard/Android/data/com.mji.benchmark/files/models
adb shell mkdir -p $MODELS
adb push student6_int8.onnx $MODELS/                       # repeat for every model and its .onnx.vocab
adb logcat -c
adb shell am start -n com.mji.benchmark/.MainActivity
adb logcat -s MJI_BENCH                                    # ends with "==== SELESAI SEMUA MODEL ===="
adb pull /sdcard/Android/data/com.mji.benchmark/files/results.txt .
```

Each model needs its `.onnx.vocab` file next to it; without it the application falls back to the
vocabulary bundled in the APK, which does not fit the ultra-light model.

On a physical phone, wake and unlock the screen before starting the application, and keep it on
while the phone is plugged in (`adb shell svc power stayon true`; reset afterwards with
`adb shell svc power stayon false`). With the lock screen in front of it, the application runs in
the background and every model is about 3.4× slower. Record the CPU frequency limits
(`/sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq`) during the runs and say under which
thermal state the numbers were taken: on the Aquos R3 (2019) five runs in a row with 60-s pauses
throttled the heaviest model, and on the POCO F6 (2024) the limits changed within seconds
whatever the pause between runs.

`android_benchmark/run_emu_bench.sh` repeats the launch a given number of times with a pause
between runs and pulls `results.txt` after each one into `android_benchmark/results_v2/`:

```bash
bash android_benchmark/run_emu_bench.sh low 4 8 60        # label, first run, last run, pause in seconds
SERIAL=<device serial> bash android_benchmark/run_emu_bench.sh phone1 1 5 60   # physical phone
python android_benchmark/parse_results.py --in android_benchmark/results_v2 \
    --select low=4-8 --select mid=1-5 --select aquosr3=8-12 --select pocof6s=2-6   # summary over the selected runs
python android_benchmark/parse_results.py --in android_benchmark/results_v2 --out /tmp/bench --select pocof6=1-5
                                                               # other series, written to a separate folder
```

The label is the file-name prefix (`low_run4.txt`). `--select` takes one `label=first-last`
argument per label; runs that are not listed stay in `benchmark_v2_runs.csv` but are left out of
`benchmark_v2_summary.csv`. `results_v2/exclusions.csv` excludes single measurements with a stated
reason, for example latency measured while the phone was thermally throttled.

The host-load log `android_benchmark/results_v2/host_load.txt` was produced by sampling the total
CPU load of the host computer every 10 seconds during the benchmark session.

### Emulator profiles

```bash
emulator -avd <name> -cores 2 -memory 2048 -no-window -no-audio -no-boot-anim \
    -gpu swiftshader_indirect -no-snapshot      # 2-core profile (RAM becomes 4096 MB, see above)
emulator -avd <name> -cores 4 -memory 4096 -no-window -no-audio -no-boot-anim \
    -gpu swiftshader_indirect -no-snapshot      # 4-core profile
```

The reported runs used an AVD with the `google_apis_playstore` x86_64 image of API 37. After a cold
boot, wait a few minutes before the first run, and check `/proc/meminfo` and
`grep -c ^processor /proc/cpuinfo` in the guest to confirm the RAM and core count.

### Build the application

The reported APK was built with JDK 21, Gradle 8.10.2, Android Gradle Plugin 8.8.0, and Kotlin
1.9.24. Building needs JDK 17 or later and an Android SDK with platform 36 (`ANDROID_HOME` set, or
`sdk.dir` in `local.properties`):

```bash
cd android_benchmark/IndoBERTBenchmark
./gradlew assembleDebug            # Windows: gradlew.bat assembleDebug
# output: app/build/outputs/apk/debug/app-debug.apk
```

## Verifying the reported numbers

Runs are named `<family>_sd<seed>`. The families are `teacher`, `s6_kd`, `s6_van` (six-layer
student with teacher initialisation, with and without KD), `s6g_kd`, `s6g_van` (generic
initialisation), `lite_kd`, `lite_van` (ultra-light student), `de25_*` and `de50_*` (data
efficiency), `sens_*` (sensitivity), and the two baselines `tfidf_logreg` and `tfidf_svc`.

| Reported value | Where it comes from |
|---|---|
| Accuracy per model (table above) | `analysis/out/table_main_formatted.csv`; per run in `revision_v2/summary/all_runs.csv` and `revision_v2/runs/<run>/metrics.json` |
| Paired seed comparisons, effect sizes, confidence intervals | `analysis/out/table_paired_seed.csv`, `table_bootstrap_prediction.csv`, `table_anova_2x2.csv` |
| Comparison with the TF-IDF baselines | `analysis/out/table_vs_baseline_seed.csv` |
| INT8 size and accuracy | `analysis/out/table_int8.csv`, `revision_v2/summary/fp32_vs_int8.csv` |
| Sensitivity to α, T, number of layers, and learning rate | `analysis/out/table_sensitivity.csv`, `revision_v2/summary/sensitivity.csv` |
| Data efficiency | `analysis/out/table_data_efficiency.csv` |
| F1 and AUC per label | `analysis/out/table_per_label.csv` |
| Epochs run and best epoch | `analysis/out/table_epochs.csv`, `table_learning_curves.csv` |
| Epoch-cap check (table above) | `analysis/out_ep16/ep16_summary.csv`, `ep16_contrasts.csv`; per run in `ep16_runs.csv`; raw results in `revision_v2_ep16/` |
| Data split and label prevalence | `revision_v2/split_indices.json`, `revision_v2/dataset_stats.json`, `analysis/out/table_prevalence_split.csv` |
| Tokenizer statistics | `revision_v2/token_stats.json` |
| Run environment | `revision_v2/versions.json`, `revision_v2/packages.txt`, `revision_v2/runs.log` |
| Benchmark latency and memory | `android_benchmark/results_v2/benchmark_v2_summary.csv`; per run in `benchmark_v2_runs.csv` and `<label>_run<N>.txt`; excluded measurements in `exclusions.csv`; PSS measured with each model alone in `pocof6_solo/` (POCO F6) and `aquos_r3_solo/` (Aquos R3); labels `pocof6`, `pocof6s`, `pocof6s5` are the POCO F6 series described in `device_info_pocof6.txt` |
| Behaviour of the exported ONNX models | `analysis/out/onnx_export_check.txt` |

`analysis/out/analysis_log.txt` is the complete log of the analysis run, including the recomputation
of the stored metrics (980 comparisons, no difference).

## Dataset

The dataset is not part of this repository. It holds 13,169 Indonesian tweets with 12 labels and is
distributed by its authors under CC BY-NC-SA 4.0:
M. O. Ibrohim and I. Budi, *Multi-label Hate Speech and Abusive Language Detection in Indonesian
Twitter*, ALW 2019, https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection
(doi:10.18653/v1/W19-3506). The notebook downloads `re_dataset.csv` from there.

All runs use one fixed split, stored as row indices in `revision_v2/split_indices.json`: 10,539
tweets for training, 1,318 for validation, and 1,312 for testing. Tweets that are identical or
near-identical always fall in the same split.

## Not included

| Item | Size | Where to get it |
|---|---|---|
| Six ONNX models (teacher, 6-layer student, ultra-light student; FP32 and INT8) and their vocabulary files, seed 42 | 1.0 GB | Regenerated by the notebook (cell 10, folder `revision_v2/export/`) |
| `MJIBenchmark.apk` | 69 MB | Build it from the source in `android_benchmark/IndoBERTBenchmark/` |
| Teacher checkpoints, one per seed | 500 MB each | Regenerated by the notebook |
| `re_dataset.csv` | 2 MB | Dataset repository linked above |

## License

The code in this repository is released under the MIT License (`LICENSE`). The dataset is not
included and is distributed by its authors under CC BY-NC-SA 4.0 (see [Dataset](#dataset)).
IndoBERT and the other pre-trained models are distributed under their own licenses.

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `check_env.py` prints a `GAGAL` line about the GPU | Run `nvidia-smi` inside WSL. If it fails, update the NVIDIA driver on Windows, then `wsl --shutdown`. If `nvidia-smi` works but torch reports no CUDA: driver 580 or newer uses `torch==2.15.0` (the default); driver 525–579 needs `torch==2.11.0` from `https://download.pytorch.org/whl/cu128`. `setup_env.sh` selects this automatically; set `TORCH_SPEC` and `TORCH_INDEX` to override. |
| `check_env.py` prints `GAGAL` on a network line | Hugging Face or GitHub is blocked. Use another network, or set `HTTPS_PROXY` and run `setup_env.sh` and `smoke` again. |
| `run`: `Sudah ada proses yang berjalan` | A run is already in progress; watch it with `status`. After a reboot, `pkill -f run_experiments.py` and start again. |
| `status`: `SELESAI SEBAGIAN` | Some runs failed; the reason is in `revision_v2/runs.log` under `GAGAL`. Run the same command again. |
| `PERHATIAN: ... belum punya evaluasi INT8` | INT8 evaluation failed for some runs; their FP32 results are kept. Run the same command again; INT8 is retried without retraining. |
| A message that the split differs from the previous session | The result folder contains runs from another version of the code. Move the old `revision_v2` away and start again. |
| `Paket R wajib memakai folder hasil sendiri` | Package R was started directly with `python run_experiments.py`. Use `bash run_wsl.sh smoke16` or `run16`. |
| `adb push` fails with `mkdir: 'C:': Read-only` | Git Bash rewrites `/sdcard/...`. Run `export MSYS_NO_PATHCONV=1` first, or use PowerShell or cmd. |
| The ultra-light model fails with `indices out of bounds` | Its `.onnx.vocab` file is missing next to the model, so the bundled 30,521-token vocabulary was used. Push the vocabulary file. |
| Emulator has more RAM than requested | The Google Play API 37 image raises RAM to 4096 MB. A true 2 GB profile needs a different system image and a new AVD. |
| Benchmark numbers vary a lot between runs | The host computer is busy. Repeat while it is idle and keep at least five runs. |
| All models about 3× slower than expected on a phone | The lock screen is in front of the application, so it runs in the background. Wake and unlock the screen and keep it on while plugged in (see *Install and run*). |
| On a phone, the largest models get slower from run to run | Thermal throttling from consecutive runs. Leave several minutes between runs; `scaling_max_freq` under `/sys/devices/system/cpu/cpu*/cpufreq/` shows the current frequency limit. |
