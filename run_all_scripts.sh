#!/usr/bin/env bash
# Run a fixed list of .qsm scripts using qsm.py (continues on errors)
# Make it executable and run:
#   chmod +x run_selected.sh
#   ./run_selected.sh

set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR"
SCRIPTS_DIR="$ROOT/scripts"

# --- Pick Python interpreter (override with: PYTHON_BIN=/path/to/python ./run_selected.sh) ---
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON=( "$PYTHON_BIN" )
elif command -v python >/dev/null 2>&1; then
  PYTHON=( python )
elif command -v python3 >/dev/null 2>&1; then
  PYTHON=( python3 )
elif command -v py >/dev/null 2>&1; then
  PYTHON=( py -3 )
else
  echo "No Python interpreter found (python/python3/py)."
  exit 1
fi

# --- Scripts to run, in order ---
SCRIPTS=(
  "demo_bell.qsm"
  "qudit_walk_5.qsm"
  "depolarizeD_7.qsm"
  "oscillator_normal_order.qsm"
  "amplitude_damp_2q.qsm"
  "five_qubit_recovery.qsm"
  "depolarize_first_qubit_3q.qsm"
  "ramsey_magnetometer.qsm"
  "qkd_bell_link_noise.qsm"
  "ghz_phase_sensing_3q.qsm"
  "bosonic_kerr_meter.qsm"
  "qutrit_link_depolarizeD.qsm"
  "phase_damping_custom_single_qubit.qsm"
  "two_qubit_dephasing_correlation.qsm"
  "boson_photon_stats.qsm"
  "qudit_walk_noise_10.qsm"
  "qec_5_qubit_local_noise_and_recovery.qsm"
)

echo "Using interpreter: ${PYTHON[*]}"
echo "Scripts dir: $SCRIPTS_DIR"
echo

total=0; passed=0; failed=0
for s in "${SCRIPTS[@]}"; do
  (( total++ ))
  path="$SCRIPTS_DIR/$s"
  echo "==> Running $s"
  if [[ ! -f "$path" ]]; then
    echo "[SKIP] Not found: $path"
    (( failed++ ))
    echo
    continue
  fi
  if "${PYTHON[@]}" "$ROOT/qsm.py" "$path"; then
    echo "[OK]  $s"
    (( passed++ ))
  else
    rc=$?
    echo "[FAIL] $s (exit $rc)"
    (( failed++ ))
  fi
  echo
done

echo "Done. Total: $total, Passed: $passed, Failed: $failed"
[[ $failed -eq 0 ]]
