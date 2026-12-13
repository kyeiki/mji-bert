#!/usr/bin/env bash
# Menyiapkan lingkungan Python untuk eksperimen revisi MJI2627 (WSL / Ubuntu / Linux).
# Hasil: folder .venv di folder ini (Python 3.11 + paket sesuai requirements.txt).
# Tidak butuh sudo.  Jalankan:  bash setup_env.sh
#
# Pilihan manual (bila perlu):  TORCH_SPEC="torch==2.11.0+cu128" TORCH_INDEX="https://download.pytorch.org/whl/cu128" bash setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"

if [ -x .venv/bin/python ]; then
  echo "Folder .venv sudah ada. Untuk membuat ulang: rm -rf .venv lalu jalankan lagi."
  exit 0
fi

# 1) uv: membuat venv Python 3.11 tanpa sudo dan tanpa paket apt python3-venv
if ! command -v uv > /dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "== memasang uv ke $HOME/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
UV=""
for c in "$(command -v uv || true)" "$HOME/.local/bin/uv" "${XDG_BIN_HOME:-/}/uv" "${UV_INSTALL_DIR:-/}/uv"; do
  if [ -n "$c" ] && [ -x "$c" ]; then UV="$c"; break; fi
done
if [ -z "$UV" ]; then echo "uv tidak ditemukan setelah dipasang. Pasang manual dari https://docs.astral.sh/uv/ lalu jalankan lagi."; exit 1; fi
echo "== $("$UV" --version)"

# 2) venv dengan Python 3.11 (uv mengunduhnya sendiri bila sistem hanya punya Python yang lebih lama)
echo "== membuat .venv dengan Python 3.11"
"$UV" venv --python 3.11 .venv
.venv/bin/python --version

# 3) torch sesuai driver NVIDIA. Build default torch 2.15.0 di PyPI memakai CUDA 13 (driver >= 580);
#    driver 525-579 memakai build CUDA 12.8 dari indeks PyTorch.
if [ -z "${TORCH_SPEC:-}" ]; then
  DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -1 | cut -d. -f1 || true)"
  if [ -n "$DRV" ] && [ "$DRV" -lt 580 ]; then
    TORCH_SPEC="torch==2.11.0+cu128"
    TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
    echo "== driver NVIDIA $DRV (di bawah 580): memakai $TORCH_SPEC"
  else
    TORCH_SPEC="torch==2.15.0"
    echo "== memakai $TORCH_SPEC (build CUDA 13; driver ${DRV:-tidak terdeteksi})"
  fi
fi
echo "== memasang $TORCH_SPEC (unduhan sekitar 2-3 GB)"
if [ -n "${TORCH_INDEX:-}" ]; then
  "$UV" pip install --python .venv/bin/python "$TORCH_SPEC" --index-url "$TORCH_INDEX"
else
  "$UV" pip install --python .venv/bin/python "$TORCH_SPEC"
fi

# 4) paket lainnya dengan versi yang sudah diuji
echo "== memasang paket lainnya"
"$UV" pip install --python .venv/bin/python -r requirements.txt

echo
echo "== pemeriksaan lingkungan"
.venv/bin/python check_env.py
