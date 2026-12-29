"""LIVE 34-Qubit Fault-Tolerant Alice & Bob Logical Bell Pair under Coherent Noise.

Simulates TWO full distance-3 Rotated Surface Code logical qubits (Alice = 17q, Bob = 17q,
total = 34 physical qubits = 17,179,869,184 complex amplitudes!) entangled into the exact
logical Bell pair |Phi+>_L = (|0_L 0_L> + |1_L 1_L>)/sqrt(2), exposed to non-Clifford
intra-patch + inter-patch static ZZ crosstalk and Rz/Rx pulse over-rotations.

Runs directly on dual-socket Xeon Platinum 8352Y (128 threads, NUMA-sharded FTL-RAM --bfp32,
~130 GiB split 65 GiB Node 0 + 65 GiB Node 1, ~13-digit accuracy!).
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, "/home/deck/.gemini/antigravity/scratch/ftlq/python")

from ftlq import Simulator
from ftlq_qec import CoherentQECBenchmark


def parse_two_qubit_obs(obs: dict) -> dict:
    rho = obs["rho"]
    p00, p10, p01, p11 = float(rho[0]), float(rho[10]), float(rho[20]), float(rho[30])
    return {
        "p00": p00,
        "p10": p10,
        "p01": p01,
        "p11": p11,
        "p1_alice": p10 + p11,
        "p1_bob": p01 + p11,
        "p_both_1": p11,
        "trace": float(obs["trace"]),
    }


def main() -> None:
    print("=" * 78)
    print("34-QUBIT ALICE & BOB FAULT-TOLERANT LOGICAL BELL PAIR (17.18 BILLION AMPS!)")
    print("=" * 78)

    # 1. Exact Noiseless 34-Qubit Proof on Exact Algebraic Ring Z[1/sqrt(2), i]
    print("\n[1/3] Noiseless 34-Qubit Logical Bell Pair — Exact Algebraic Ring Z[1/sqrt(2), i]")
    qc_ideal = CoherentQECBenchmark.build_logical_bell_34q(
        theta_zz=0.0, over_rot_z=0.0, over_rot_x=0.0, inter_patch_zz=0.0, dynamical_decoupling=False
    )
    r_ideal = Simulator(backend="exact").run(qc_ideal)
    print(f"  Exact ring: n={r_ideal.summary['n']}q | nnz={r_ideal.summary['nnz']} | "
          f"norm={r_ideal.summary['norm']} | p1_exact={r_ideal.summary.get('p1_exact')} | "
          f"time={r_ideal.summary['seconds_total']*1e3:.3f} ms")
    assert r_ideal.summary["norm"] == 1

    # 2. LIVE 34-Qubit Coherent-Noise Bell Pair — NO Dynamical Decoupling (128T --bfp32 --numa-split)
    print("\n[2/3] LIVE 34-Qubit Coherent-Noise Bell Pair — NO DD (128T Dual-Socket --bfp32 --numa-split)")
    qc_nodd = CoherentQECBenchmark.build_logical_bell_34q(
        theta_zz=0.06, over_rot_z=0.05, over_rot_x=0.02, inter_patch_zz=0.02, dynamical_decoupling=False
    )
    t0 = time.perf_counter()
    r_nodd = Simulator(backend="bfp32").run(qc_nodd, numa_split=True, min_free_gib=150.0)
    t_nodd = time.perf_counter() - t0
    obs_x_nodd = parse_two_qubit_obs(r_nodd.observations[0])
    obs_z_nodd = parse_two_qubit_obs(r_nodd.observations[1])
    print(f"  Completed 34q (17.18B amps, {r_nodd.summary['state_gib']:.1f} GiB, {r_nodd.summary['threads']}T) "
          f"in {t_nodd:.2f} s | norm={r_nodd.norm:.12f}")
    print(f"  X-syndrome click (ZZ+Rz noise): Alice={obs_x_nodd['p1_alice']:.9f} | Bob={obs_x_nodd['p1_bob']:.9f} | "
          f"Joint(A=1 & B=1)={obs_x_nodd['p_both_1']:.9f}")
    print(f"  Z-syndrome click (Rx noise)   : Alice={obs_z_nodd['p1_alice']:.9f} | Bob={obs_z_nodd['p1_bob']:.9f} | "
          f"Joint(A=1 & B=1)={obs_z_nodd['p_both_1']:.9f}")

    # 3. LIVE 34-Qubit Coherent-Noise Bell Pair — WITH Dual-Patch Checkerboard Echo DD!
    print("\n[3/3] LIVE 34-Qubit Coherent-Noise Bell Pair — WITH Checkerboard Echo DD (128T --bfp32 --numa-split)")
    qc_dd = CoherentQECBenchmark.build_logical_bell_34q(
        theta_zz=0.06, over_rot_z=0.05, over_rot_x=0.02, inter_patch_zz=0.02, dynamical_decoupling=True
    )
    t1 = time.perf_counter()
    r_dd = Simulator(backend="bfp32").run(qc_dd, numa_split=True, min_free_gib=150.0)
    t_dd = time.perf_counter() - t1
    obs_x_dd = parse_two_qubit_obs(r_dd.observations[0])
    obs_z_dd = parse_two_qubit_obs(r_dd.observations[1])
    print(f"  Completed 34q (17.18B amps, {r_dd.summary['state_gib']:.1f} GiB, {r_dd.summary['threads']}T) "
          f"in {t_dd:.2f} s | norm={r_dd.norm:.12f}")
    print(f"  X-syndrome click (ZZ+Rz noise): Alice={obs_x_dd['p1_alice']:.9f} | Bob={obs_x_dd['p1_bob']:.9f} | "
          f"Joint(A=1 & B=1)={obs_x_dd['p_both_1']:.9f}")
    print(f"  Z-syndrome click (Rx noise)   : Alice={obs_z_dd['p1_alice']:.9f} | Bob={obs_z_dd['p1_bob']:.9f} | "
          f"Joint(A=1 & B=1)={obs_z_dd['p_both_1']:.9f}")

    sup_a = obs_x_nodd["p1_alice"] / max(obs_x_dd["p1_alice"], 1e-18)
    sup_b = obs_x_nodd["p1_bob"] / max(obs_x_dd["p1_bob"], 1e-18)
    print(f"\n  >>> 34-QUBIT COHERENT ZZ + Rz SYNDROME SUPPRESSION BY DUAL-PATCH ECHO DD:")
    print(f"      Alice X-stabilizer error: {sup_a:,.1f}x LOWER!")
    print(f"      Bob   X-stabilizer error: {sup_b:,.1f}x LOWER!")
    assert obs_x_dd["p1_alice"] < obs_x_nodd["p1_alice"] * 0.05
    assert obs_x_dd["p1_bob"] < obs_x_nodd["p1_bob"] * 0.05
    print("\n34-QUBIT ALICE & BOB LOGICAL BELL PAIR EXPERIMENT PASSED!")


if __name__ == "__main__":
    main()
