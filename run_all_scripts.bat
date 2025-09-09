@echo off
setlocal enableextensions

REM Root folder and Python
set "ROOT=%~dp0"
if not defined PYTHON_BIN set "PYTHON_BIN=python"

REM List the scripts to run (edit this list as you like)
for %%S in (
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
) do (
  echo ===> Running %%~S
  call "%PYTHON_BIN%" "%ROOT%qsm.py" "%ROOT%scripts\%%~S"
  echo.
)

echo All done.
exit /b 0
