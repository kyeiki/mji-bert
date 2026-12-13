#!/usr/bin/env bash
# Jalankan aplikasi benchmark di emulator/HP yang sudah menyala (APK terpasang, model sudah di-push),
# lalu tarik results.txt tiap run ke results_v2/<label>_run<N>.txt beserta logcat-nya.
#
# Tiap run = force-stop -> buka aplikasi -> tunggu "SELESAI SEMUA MODEL" -> tarik hasil.
# Pemakaian (dari mana saja):
#     bash run_emu_bench.sh <label> <run-pertama> <run-terakhir> [jeda-antar-run-detik]
#     SERIAL=<serial perangkat> bash run_emu_bench.sh <label> ...   # HP fisik, atau bila ada lebih dari satu perangkat
#     ADB=<jalur adb> bash run_emu_bench.sh ...                     # adb tidak di PATH dan bukan di lokasi bawaan Windows
# contoh: bash run_emu_bench.sh low 4 8 60
set -eu   # tanpa pipefail: grep -q menutup pipa logcat lebih awal
LABEL=$1
R1=$2
R2=$3
JEDA=${4:-60}

# adb: yang diberikan lewat ADB, lalu yang ada di PATH, lalu lokasi bawaan Android Studio di Windows
ADB="${ADB:-adb}"
if ! command -v "$ADB" >/dev/null 2>&1; then
  ADB="$LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe"
fi
# -e = satu-satunya emulator; dengan SERIAL, perangkat dengan serial itu
DEV=(-e)
[ -n "${SERIAL:-}" ] && DEV=(-s "$SERIAL")

HERE="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -s)" in
  MSYS*|MINGW*)   # Git Bash: adb.exe tidak mengenal /f/..., dan /sdcard/... jangan diubah Git Bash
    HERE="$(cd "$HERE" && pwd -W)"
    export MSYS_NO_PATHCONV=1 ;;
esac
OUT="$HERE/results_v2"
D=/sdcard/Android/data/com.mji.benchmark/files
mkdir -p "$OUT"

for n in $(seq "$R1" "$R2"); do
  "$ADB" "${DEV[@]}" shell am force-stop com.mji.benchmark
  "$ADB" "${DEV[@]}" logcat -c
  date +"mulai $LABEL run $n: %H:%M:%S"
  "$ADB" "${DEV[@]}" shell am start -n com.mji.benchmark/.MainActivity > /dev/null
  ok=0
  for _ in $(seq 1 60); do
    sleep 10
    if "$ADB" "${DEV[@]}" logcat -d -s MJI_BENCH:D 2>/dev/null | grep -q "SELESAI SEMUA MODEL"; then ok=1; break; fi
  done
  [ "$ok" -eq 1 ] || echo "$LABEL run $n: TIDAK selesai dalam 600 detik"
  date +"akhir $LABEL run $n: %H:%M:%S"
  "$ADB" "${DEV[@]}" logcat -d -s MJI_BENCH:D > "$OUT/${LABEL}_run${n}_logcat.txt" 2>&1
  "$ADB" "${DEV[@]}" pull "$D/results.txt" "$OUT/${LABEL}_run${n}.txt" 2>&1 | tail -1
  grep -E "^----|RESULT\|" "$OUT/${LABEL}_run${n}.txt"
  [ "$n" -lt "$R2" ] && sleep "$JEDA"
done
echo "=== $LABEL run $R1-$R2 SELESAI ==="
