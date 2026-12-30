#!/usr/bin/env bash
set -euo pipefail

# Apply FlagOS Season 2 Track 2 (MiniCPM5-2B) optimization patches to clean
# checkouts of FlagGems (tag: v5.3.5) and vllm-plugin-FL (branch: flagos-2026-s2).
#
# Usage:
#   ./scripts/apply_patches.sh [WORKSPACE_DIR]
# Default WORKSPACE_DIR: ./upstream_work

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${1:-${REPO_ROOT}/upstream_work}"

FLAGGEMS_PATCH="${REPO_ROOT}/patches/flaggems_v5.3.5_track2.patch"
VLLM_FL_PATCH="${REPO_ROOT}/patches/vllm_plugin_fl_s2_track2.patch"

if [[ ! -f "${FLAGGEMS_PATCH}" || ! -f "${VLLM_FL_PATCH}" ]]; then
  echo "ERROR: Missing patch files in ${REPO_ROOT}/patches/" >&2
  exit 1
fi

mkdir -p "${WORK_DIR}"

clone_or_reset() {
  local name="$1"
  local url="$2"
  local ref="$3"
  local target="${WORK_DIR}/${name}"
  if [[ ! -d "${target}/.git" ]]; then
    echo "Cloning ${name} (${ref}) into ${target}..."
    git clone --depth 1 --branch "${ref}" "${url}" "${target}"
  else
    echo "Resetting existing checkout at ${target}..."
    git -C "${target}" reset --hard -q
    git -C "${target}" clean -fdq
  fi
}

apply_patch_safe() {
  local name="$1"
  local target="$2"
  local patch_file="$3"
  if git -C "${target}" apply --check "${patch_file}" 2>/dev/null; then
    git -C "${target}" apply "${patch_file}"
    echo "Applied ${patch_file} -> ${target}"
  elif git -C "${target}" apply --reverse --check "${patch_file}" 2>/dev/null; then
    echo "Patch already applied cleanly in ${target}"
  else
    echo "ERROR: Patch ${patch_file} failed to apply cleanly on ${name}" >&2
    exit 1
  fi
}

clone_or_reset "FlagGems" "https://github.com/flagos-ai/FlagGems.git" "v5.3.5"
clone_or_reset "vllm-plugin-FL" "https://github.com/flagos-ai/vllm-plugin-FL.git" "flagos-2026-s2"

apply_patch_safe "FlagGems" "${WORK_DIR}/FlagGems" "${FLAGGEMS_PATCH}"
apply_patch_safe "vllm-plugin-FL" "${WORK_DIR}/vllm-plugin-FL" "${VLLM_FL_PATCH}"

cat <<EOF

Patches applied successfully!

Next steps inside your GPU environment (BI150 / C500 / Kaggle T4):
  1) Install patched FlagGems:
       pip install --no-build-isolation -e "${WORK_DIR}/FlagGems"
  2) Install patched vllm-plugin-FL:
       pip install --no-build-isolation --no-deps -e "${WORK_DIR}/vllm-plugin-FL"
  3) Verify imports & unit checks:
       python3 -m unittest -v "${REPO_ROOT}/tests/test_optimizations.py"
  4) Run official Track 2 serving & accuracy benchmark (BI150 / C500):
       USE_FLAGGEMS=1 python3 "${WORK_DIR}/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py" \\
         --model /workspace/MiniCPM5-2B --port 9031 --served-model-name minicpm \\
         --test-cases '[[4096,1024,64,256],[16384,1024,64,128]]'
EOF
