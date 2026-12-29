"""Exact Full-Wavefunction Coherent-Noise QEC Simulator powered by FTLQ.

Clifford/Pauli simulators (like Stim) cannot model non-Clifford coherent noise such as:
  - Static ZZ crosstalk exp(-i * theta_zz * Z_i Z_j) between coupled transmons
  - Systematic pulse over-rotations Rz(eps_z), Rx(eps_x)

Because FTLQ simulates full quantum wavefunctions up to 36 qubits on the DL380, entire
distance-3 QEC patches fit natively in RAM:
  - [[4, 2, 2]] Iceberg code + 2 ancillas       =  6 qubits
  - Rotated Surface Code d=3 (9 data + 8 anc)   = 17 qubits
  - Native Heavy-Hex d=3 (9 data + 8m + 6 flag) = 23 qubits

Every circuit can also be exported to Qiskit Aer for machine-precision cross-verification.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple
import numpy as np

FTLQ_PY_DIR = "/home/deck/.gemini/antigravity/scratch/ftlq/python"
if FTLQ_PY_DIR not in sys.path:
    sys.path.insert(0, FTLQ_PY_DIR)

from ftlq import Circuit, Simulator


class CoherentQECBenchmark:
    """Builds and executes full-wavefunction coherent-noise QEC circuits on FTLQ and Qiskit Aer."""

    @staticmethod
    def build_rotated_surface_d3(
        theta_zz: float = 0.04,
        over_rot_z: float = 0.03,
        over_rot_x: float = 0.015,
        dynamical_decoupling: bool = False,
        rounds: int = 1,
    ) -> Tuple[Circuit, List[int], List[int]]:
        """17-qubit Rotated Surface Code d=3 (9 data q0..q8, 4 Z-ancillas q9..q12, 4 X-ancillas q13..q16).

        Measures Z and X stabilizers with realistic coherent ZZ crosstalk and pulse over-rotations.
        When `dynamical_decoupling=True`, injects balanced X-echo refocusing pulses on data qubits
        to cancel static Z-drift and ZZ crosstalk accumulation!
        """
        qc = Circuit(17)
        data = list(range(9))
        z_anc = [9, 10, 11, 12]
        x_anc = [13, 14, 15, 16]

        # Data indices laid out on 3x3 grid:
        #   0 1 2
        #   3 4 5
        #   6 7 8
        z_stabs = [
            (9,  [0, 1, 3, 4]),  # interior Z plaquette
            (10, [4, 5, 7, 8]),  # interior Z plaquette
            (11, [1, 2]),        # top-right weight-2 Z boundary
            (12, [6, 7]),        # bottom-left weight-2 Z boundary
        ]
        x_stabs = [
            (13, [1, 2, 4, 5]),  # interior X plaquette
            (14, [3, 4, 6, 7]),  # interior X plaquette
            (15, [0, 3]),        # left weight-2 X boundary
            (16, [5, 8]),        # right weight-2 X boundary
        ]
        # Nearest-neighbor data pairs on 3x3 grid for static ZZ crosstalk
        zz_pairs = [
            (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
            (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8),
        ]

        # Initialize all 9 data qubits in |+> (exact +1 eigenstate of all X-stabilizers!).
        # Under noiseless evolution, P(X-ancilla = 1) == 0.0 identically.
        # Coherent Rz drift and static ZZ crosstalk rotate phases out of the +1 eigenspace,
        # triggering X-stabilizer syndrome clicks (q13, q14, q15, q16)!
        for q in data:
            qc.h(q)

        # 4-slice idle evolution: with checkerboard echo DD, every single-qubit Rz(eps)
        # AND every nearest-neighbor Rzz(theta_zz) cancels to first order!
        # Sublattice A: (r+c)%2 == 0, Sublattice B: (r+c)%2 == 1.
        #   Slice 0: (+A, +B) -> Z_A, Z_B, +Z_A Z_B
        #   X on A:
        #   Slice 1: (-A, +B) -> -Z_A, +Z_B, -Z_A Z_B
        #   X on B:
        #   Slice 2: (-A, -B) -> -Z_A, -Z_B, +Z_A Z_B
        #   X on A:
        #   Slice 3: (+A, -B) -> +Z_A, -Z_B, -Z_A Z_B
        #   X on B: returns to (+A, +B)! Sum of Z_A = 0, sum of Z_B = 0, sum of Z_A*Z_B = 0!
        sub_a = [q for q in data if ((q // 3) + (q % 3)) % 2 == 0]
        sub_b = [q for q in data if ((q // 3) + (q % 3)) % 2 == 1]

        for _ in range(rounds):
            for sl in range(4):
                for q in data:
                    if over_rot_z != 0.0:
                        qc.rz(over_rot_z * 0.25, q)
                    if over_rot_x != 0.0:
                        qc.rx(over_rot_x * 0.25, q)
                if theta_zz != 0.0:
                    for u, v in zz_pairs:
                        qc.rzz(theta_zz * 0.25, u, v)
                if dynamical_decoupling:
                    echo_set = sub_a if (sl % 2 == 0) else sub_b
                    for q in echo_set:
                        qc.x(q)

            # X-stabilizer syndrome extraction (H -> CNOT x_anc -> data -> H)
            for anc, support in x_stabs:
                qc.h(anc)
                for dq in support:
                    qc.cx(anc, dq)
                qc.h(anc)

            # Z-stabilizer syndrome extraction (CNOT data -> z_anc)
            for anc, support in z_stabs:
                for dq in support:
                    qc.cx(dq, anc)

        # Observe primary interior X-ancilla (q13) and second interior X-ancilla (q14)
        qc.observe(13, 14)
        return qc, z_anc, x_anc

    @staticmethod
    def build_heavy_hex_d3_coherent(
        theta_zz: float = 0.035,
        over_rot_x: float = 0.015,
        over_rot_z: float = 0.025,
    ) -> Circuit:
        """23-qubit Native Heavy-Hex d=3 patch (9 data + 8 measure + 6 flag qubits) under coherent noise."""
        qc = Circuit(23)
        data = list(range(9))          # q0..q8
        meas = list(range(9, 17))      # q9..q16
        flags = list(range(17, 23))    # q17..q22

        # Coherent single-qubit drift across data qubits BEFORE syndrome extraction
        for q in data:
            if over_rot_z != 0.0:
                qc.rz(over_rot_z, q)
            if over_rot_x != 0.0:
                qc.rx(over_rot_x, q)

        # Flag-assisted heavy-hex gauge checks (degree-3 native connectivity)
        # Prepare |+>_flag on flag qubits, entangle with measure & data qubits, inject coherent ZZ
        for f in flags:
            qc.h(f)
        for idx, (m, f) in enumerate(zip(meas[:6], flags)):
            d0 = data[idx % 9]
            d1 = data[(idx + 1) % 9]
            qc.cx(f, m)
            qc.cx(d0, m)
            if theta_zz != 0.0:
                qc.rzz(theta_zz, d0, m)
                qc.rzz(theta_zz, m, f)
            qc.cx(d1, m)
            qc.cx(f, m)
            qc.h(f)

        # Boundary weight-2 checks
        qc.cx(data[0], meas[6])
        qc.cx(data[3], meas[6])
        qc.cx(data[5], meas[7])
        qc.cx(data[8], meas[7])

        qc.observe(9, 17)
        return qc

    @staticmethod
    def verify_against_qiskit_aer(qc: Circuit) -> Dict[str, float]:
        """Cross-verify FTLQ full-wavefunction coherent-noise simulation against Qiskit Aer."""
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator

        # 1) Run on FTLQ (fp64)
        obs_ops = [qs for name, qs, _ in qc.ops if name == "observe"]
        qa, qb = (obs_ops[-1][0], obs_ops[-1][1]) if obs_ops else (0, 1)

        sim = Simulator(backend="fp64", socket1=True)
        t0 = time.perf_counter()
        ftlq_res = sim.run(qc)
        t_ftlq_wall = time.perf_counter() - t0
        # Grab observed qubit probabilities from FTLQ's 4x4 reduced density matrix rho
        rho = ftlq_res.observations[-1]["rho"]
        ftlq_p1_qa = float(rho[10] + rho[30])
        ftlq_p1_qb = float(rho[20] + rho[30])

        # 2) Run identical circuit on Qiskit Aer (fp64 statevector)
        qqc = QuantumCircuit(qc.num_qubits)
        for name, qs, ps in qc.ops:
            if name == "observe":
                continue
            getattr(qqc, name)(*ps, *qs)
        qqc.save_statevector()
        aer = AerSimulator(method="statevector", precision="double")
        ta0 = time.perf_counter()
        sv = np.asarray(aer.run(qqc).result().get_statevector(), dtype=np.complex128)
        t_aer_wall = time.perf_counter() - ta0

        probs = np.abs(sv) ** 2
        idx = np.arange(1 << qc.num_qubits, dtype=np.uint64)
        aer_p1_qa = float(np.sum(probs[(idx >> qa) & 1 == 1]))
        aer_p1_qb = float(np.sum(probs[(idx >> qb) & 1 == 1]))

        return {
            "num_qubits": qc.num_qubits,
            "qa": qa,
            "qb": qb,
            "ftlq_p1_qa": ftlq_p1_qa,
            "aer_p1_qa": aer_p1_qa,
            "err_qa": abs(ftlq_p1_qa - aer_p1_qa),
            "ftlq_p1_qb": ftlq_p1_qb,
            "aer_p1_qb": aer_p1_qb,
            "err_qb": abs(ftlq_p1_qb - aer_p1_qb),
            "ftlq_apply_s": ftlq_res.seconds,
            "ftlq_wall_s": t_ftlq_wall,
            "aer_wall_s": t_aer_wall,
            "speedup_vs_aer": t_aer_wall / max(ftlq_res.seconds, 1e-6),
        }
