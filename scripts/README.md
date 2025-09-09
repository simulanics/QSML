QSM Example Scripts Pack
========================

Contents:
- demo_bell.qsm
- qudit_walk_5.qsm
- depolarizeD_7.qsm
- oscillator_normal_order.qsm
- amplitude_damp_2q.qsm
- five_qubit_recovery.qsm
- depolarize_first_qubit_3q.qsm
- ramsey_magnetometer.qsm
- qkd_bell_link_noise.qsm
- ghz_phase_sensing_3q.qsm
- bosonic_kerr_meter.qsm
- qutrit_link_depolarizeD.qsm
- phase_damping_custom_single_qubit.qsm
- two_qubit_dephasing_correlation.qsm
- boson_photon_stats.qsm
- qudit_walk_noise_10.qsm
- qec_5_qubit_local_noise_and_recovery.qsm

Usage example:

    python qsm.py ./scripts/demo_bell.qsm

Notes:
- Some scripts define Kraus channels with explicit scalar multiples. Ensure your `qsm.py`
  is the latest version that allows expressions inside `kraus({ ... })` and `unitary(...)`.
- Oscillator demos expect `normal_order(...)` and ladder ops `a(N)`, `adag(N)`, `Nop(N)`.

Happy experimenting! 🧙‍♂️🤗
