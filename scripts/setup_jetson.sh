#!/usr/bin/env bash
# Reproduce the drone-nav-rl Python environment on a Jetson AGX Orin (JetPack 6).
#
# Usage:
#   scripts/setup_jetson.sh [--dry-run] [--env NAME] [--gpd-dir DIR] [--skip-check]
#
# Re-runnable: every step checks the current state first and skips work that is
# already done. Nothing outside the conda env and the gym-pybullet-drones clone is
# modified, and no sudo is used. --dry-run prints every command without running it.
set -euo pipefail

# ---- pinned versions ---------------------------------------------------------
ENV_NAME="dronenav"
PY_VERSION="3.10"
TORCH_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126"
TORCH_PKGS=("torch==2.11.0" "torchvision==0.26.0")
GPD_REPO="https://github.com/utiasDSL/gym-pybullet-drones.git"
GPD_COMMIT="781e4340fd1a83d643ae8f874b9ec0172d0a99d3"
GPD_DIR="${HOME}/src/gym-pybullet-drones"
SYS_DIST="/usr/lib/python3.10/dist-packages"       # JetPack's TensorRT Python bindings
TRT_ITEMS=(tensorrt tensorrt_dispatch tensorrt_lean)

DRY_RUN=0
SKIP_CHECK=0
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)    DRY_RUN=1 ;;
    --env)        ENV_NAME="$2"; shift ;;
    --gpd-dir)    GPD_DIR="$2"; shift ;;
    --skip-check) SKIP_CHECK=1 ;;
    -h|--help)    sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

# ---- helpers -----------------------------------------------------------------
step() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
run() {
  printf '    $ %s\n' "$*"
  if [[ $DRY_RUN -eq 0 ]]; then "$@"; fi
}

export PYTHONNOUSERSITE=1   # never let ~/.local packages leak into the env

[[ $DRY_RUN -eq 1 ]] && info "DRY RUN: commands are printed, not executed"

# `conda` is usually a shell function from .bashrc and is not inherited by scripts,
# so locate the executable explicitly.
CONDA="${CONDA_EXE:-}"
if [[ -z "$CONDA" ]]; then
  for c in "$(command -v conda || true)" "$HOME/miniconda3/bin/conda" "$HOME/miniforge3/bin/conda" "$HOME/anaconda3/bin/conda"; do
    [[ -n "$c" && -x "$c" ]] && { CONDA="$c"; break; }
  done
fi
[[ -n "$CONDA" ]] || { echo "conda not found (set CONDA_EXE)" >&2; exit 1; }
conda() { "$CONDA" "$@"; }
info "using conda: $CONDA"
CONDA_BASE="$(conda info --base)"
ENV_PREFIX="${CONDA_BASE}/envs/${ENV_NAME}"
PY="${ENV_PREFIX}/bin/python"
PIP=("$PY" -m pip)
SITE_PACKAGES="${ENV_PREFIX}/lib/python${PY_VERSION}/site-packages"

# ---- 0. platform check -------------------------------------------------------
step "Platform"
if [[ -f /etc/nv_tegra_release ]]; then
  info "$(head -1 /etc/nv_tegra_release)"
else
  info "WARNING: /etc/nv_tegra_release not found; this script targets Jetson / JetPack 6"
fi

# ---- 1. conda env ------------------------------------------------------------
step "1. Conda env '${ENV_NAME}' (Python ${PY_VERSION})"
if [[ -x "$PY" ]]; then
  info "exists at ${ENV_PREFIX}: skipping create"
else
  run conda create -y -n "$ENV_NAME" "python=${PY_VERSION}"
fi

# ---- 2. isolate from user site-packages --------------------------------------
step "2. Persist PYTHONNOUSERSITE=1 for the env"
if [[ -x "$PY" ]] && conda env config vars list -n "$ENV_NAME" 2>/dev/null | grep -q 'PYTHONNOUSERSITE = 1'; then
  info "already set"
else
  run conda env config vars set PYTHONNOUSERSITE=1 -n "$ENV_NAME"
fi

# ---- 3. PyTorch from the Jetson index ----------------------------------------
step "3. CUDA PyTorch from ${TORCH_INDEX}"
if [[ -x "$PY" ]] && "$PY" -c "import torch, torchvision, sys; sys.exit(0 if torch.__version__.startswith('2.11.0') and torch.cuda.is_available() else 1)" 2>/dev/null; then
  info "torch 2.11.0 with CUDA already installed: skipping"
else
  run "${PIP[@]}" install --upgrade pip
  run "${PIP[@]}" install "${TORCH_PKGS[@]}" --index-url "$TORCH_INDEX"
fi

# ---- 4. Python packages (torch pinned via constraints) -----------------------
step "4. Project requirements (torch/torchvision held fixed)"
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
printf '%s\n' "${TORCH_PKGS[@]}" > "$CONSTRAINTS"
info "constraints: ${TORCH_PKGS[*]}"
run "${PIP[@]}" install -r "${REPO_ROOT}/requirements.txt" -c "$CONSTRAINTS"

# ---- 5. gym-pybullet-drones at a pinned commit -------------------------------
step "5. gym-pybullet-drones @ ${GPD_COMMIT:0:7} -> ${GPD_DIR}"
if [[ -d "${GPD_DIR}/.git" ]]; then
  HEAD_SHA="$(git -C "$GPD_DIR" rev-parse HEAD)"
  if [[ "$HEAD_SHA" == "$GPD_COMMIT" ]]; then
    info "clone already at pinned commit"
  else
    info "clone is at ${HEAD_SHA:0:7}; checking out pinned commit"
    run git -C "$GPD_DIR" fetch --depth 1 origin "$GPD_COMMIT"
    run git -C "$GPD_DIR" checkout --detach "$GPD_COMMIT"
  fi
elif [[ -e "$GPD_DIR" ]]; then
  echo "${GPD_DIR} exists but is not a git clone; refusing to touch it" >&2; exit 1
else
  # fetch exactly one commit instead of the full history
  run mkdir -p "$GPD_DIR"
  run git -C "$GPD_DIR" init -q
  run git -C "$GPD_DIR" remote add origin "$GPD_REPO"
  run git -C "$GPD_DIR" fetch --depth 1 origin "$GPD_COMMIT"
  run git -C "$GPD_DIR" checkout --detach FETCH_HEAD
fi
# Its pyproject requires Python>=3.12 and torch>=2.13; the code runs on 3.10 /
# torch 2.11, so install without its deps and without the Python version gate.
info "installing with --no-deps --ignore-requires-python (pip check warnings expected)"
run "${PIP[@]}" install --no-deps --ignore-requires-python -e "$GPD_DIR"

# ---- 6. TensorRT bindings from JetPack ---------------------------------------
step "6. Link JetPack TensorRT Python bindings into the env"
if [[ ! -d "${SYS_DIST}/tensorrt" ]]; then
  info "WARNING: ${SYS_DIST}/tensorrt not found; is JetPack's python3-libnvinfer installed? skipping"
else
  for item in "${TRT_ITEMS[@]}"; do
    for src in "${SYS_DIST}/${item}" "${SYS_DIST}/${item}"-*.dist-info; do
      [[ -e "$src" ]] || continue
      dst="${SITE_PACKAGES}/$(basename "$src")"
      if [[ -L "$dst" && "$(readlink "$dst")" == "$src" ]]; then
        info "ok: $(basename "$src")"
      elif [[ -e "$dst" ]]; then
        info "WARNING: ${dst} exists and is not our symlink; leaving it alone"
      else
        run ln -sn "$src" "$dst"
      fi
    done
  done
fi

# ---- 7. this repo as an editable package -------------------------------------
step "7. Install drone-nav-rl itself (editable, so envs/ agents/ ... are importable)"
run "${PIP[@]}" install --no-deps -e "$REPO_ROOT"

# ---- 8. verify ---------------------------------------------------------------
step "8. Verify"
if [[ $SKIP_CHECK -eq 1 ]]; then
  info "skipped (--skip-check)"
else
  run "$PY" "${REPO_ROOT}/scripts/check_env.py"
fi

step "Done. Activate with: conda activate ${ENV_NAME}"
