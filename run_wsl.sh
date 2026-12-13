#!/usr/bin/env bash
# Menjalankan eksperimen revisi MJI2627 di WSL / Linux. Jalankan dari folder ini dengan: bash run_wsl.sh <perintah>
#   setup               siapkan lingkungan (sekali saja; sama dengan bash setup_env.sh)
#   smoke [PAKET]       uji cepat: memastikan semuanya berjalan dan mencetak proyeksi durasi (bukan hasil eksperimen)
#   run [PAKET]         run sesungguhnya di latar belakang. PAKET bawaan A,B,C (wajib); D opsional
#   status              kemajuan: jumlah run selesai, log terakhir
#   pack                arsipkan hasil (tanpa bobot teacher) untuk disalin ke Windows
#   smoke16, run16, status16, pack16
#                       perintah yang sama untuk uji ketahanan batas epoch: paket R (5 model x 5 seed,
#                       batas 16 epoch) di folder hasil sendiri revision_v2_ep16
# Run yang sudah selesai tidak pernah diulang: setelah gangguan apa pun cukup jalankan `run` lagi.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
COMMON=(MJI_NO_PIP=1 MJI_SCRIPT=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1)
CMD="${1:-}"
PKG="${2:-A,B,C}"

# Profil "utama" = protokol naskah (paket A-D, batas 8 epoch, folder revision_v2).
# Profil "ep16" = paket R dengan batas 16 epoch di folder sendiri; protokol utama tidak tersentuh.
RES=revision_v2
PROFILE=()
case "$CMD" in
  smoke16|run16|status16|pack16)
    CMD="${CMD%16}"
    RES=revision_v2_ep16
    PKG=R
    PROFILE=(MJI_OUT="./$RES" MJI_MAX_EPOCHS=16) ;;
esac

pakai_lingkungan() {
  if [ ! -x "$PY" ]; then
    echo "Lingkungan belum siap. Jalankan dulu: bash setup_env.sh"; exit 1
  fi
}

case "$CMD" in
  setup)
    exec bash setup_env.sh ;;

  smoke)
    pakai_lingkungan
    mkdir -p logs
    LOG="logs/smoke_$(date +%Y%m%d_%H%M%S).log"
    echo "Uji cepat (paket $PKG). Log: $LOG"
    set +e
    env "${COMMON[@]}" ${PROFILE[@]+"${PROFILE[@]}"} MJI_SMOKE=1 MJI_PACKAGES="$PKG" "$PY" -u run_experiments.py 2>&1 | tee "$LOG"
    CODE="${PIPESTATUS[0]}"
    set -e
    echo
    grep -E "SEMUA RUN|SELESAI SEBAGIAN|PERHATIAN|proyeksi kasar" "${RES}_smoke/runs.log" | tail -4 || true
    if [ "$CODE" = "0" ]; then
      echo "Uji cepat selesai. Angka di atas BUKAN hasil eksperimen."
      if [ ${#PROFILE[@]} -gt 0 ]; then
        echo "Lanjut ke run sesungguhnya: bash run_wsl.sh run16"
      else
        echo "Lanjut ke run sesungguhnya: bash run_wsl.sh run $PKG"
      fi
    else
      echo "Uji cepat BERHENTI dengan kode $CODE. Lihat bagian akhir log: tail -n 40 $LOG"
    fi
    exit "$CODE" ;;

  run)
    pakai_lingkungan
    if pgrep -f run_experiments.py > /dev/null 2>&1; then
      echo "Sudah ada proses yang berjalan. Pantau dengan: bash run_wsl.sh status"; exit 1
    fi
    if [ ! -f "${RES}_smoke/summary/all_runs.csv" ]; then
      echo "Uji cepat untuk profil ini belum pernah selesai (disarankan: jalankan smoke dulu)."
      if [ -t 0 ]; then read -r -p "Tetap lanjut ke run sesungguhnya? [y/N] " JAWAB; [ "$JAWAB" = "y" ] || exit 1
      else echo "Dibatalkan."; exit 1; fi
    fi
    mkdir -p logs
    LOG="logs/run_$(date +%Y%m%d_%H%M%S).log"
    env "${COMMON[@]}" ${PROFILE[@]+"${PROFILE[@]}"} MJI_SMOKE=0 MJI_PACKAGES="$PKG" nohup "$PY" -u run_experiments.py > "$LOG" 2>&1 &
    PID=$!
    disown "$PID" 2> /dev/null || true
    echo "Run sesungguhnya dimulai di latar belakang (PID $PID). Paket: $PKG"
    echo "  hasil  : $RES/runs.log"
    echo "  log    : $LOG"
    echo "Biarkan terminal tetap terbuka dan matikan sleep komputer." ;;

  status)
    if [ ! -d "$RES/runs" ]; then echo "Belum ada run sesungguhnya di $RES."; exit 0; fi
    N=$(ls "$RES"/runs/*/metrics.json 2> /dev/null | wc -l)
    echo "Folder hasil: $RES"
    echo "Run dengan hasil tersimpan: $N"
    if pgrep -af run_experiments.py > /dev/null 2>&1; then echo "Proses: BERJALAN"; else echo "Proses: tidak berjalan"; fi
    grep -E "SELESAI SEBAGIAN|SEMUA RUN TERPILIH SELESAI|PERHATIAN|GAGAL|ekspor ONNX.*gagal" "$RES/runs.log" 2> /dev/null | tail -5 || true
    echo "--- 8 baris terakhir runs.log ---"
    tail -n 8 "$RES/runs.log" | cut -c1-200 ;;

  pack)
    if [ ! -d "$RES/runs" ]; then echo "Belum ada hasil untuk diarsipkan di $RES."; exit 1; fi
    if [ "$RES" = revision_v2 ]; then
      ARCH="mji2627_results_$(date +%Y%m%d_%H%M).tar.gz"
    else
      ARCH="mji2627_${RES#revision_v2_}_results_$(date +%Y%m%d_%H%M).tar.gz"
    fi
    if pgrep -f run_experiments.py > /dev/null 2>&1; then
      echo "Peringatan: run masih berjalan; arsip ini berisi hasil sampai saat ini saja."
    fi
    EXCL=(--exclude="$RES/teachers")
    if [ ${#PROFILE[@]} -gt 0 ]; then
      EXCL+=(--exclude="$RES/export")   # model ekspor run tambahan tidak diperlukan (±1 GB)
    fi
    tar -czf "$ARCH" "${EXCL[@]}" "$RES"
    echo "Arsip: $(pwd)/$ARCH ($(du -h "$ARCH" | cut -f1))"
    echo "Salin ke Windows lewat \\\\wsl$\\<nama-distro>$(pwd), lalu ekstrak ke folder yang Anda inginkan." ;;

  *)
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//' ; exit 1 ;;
esac
