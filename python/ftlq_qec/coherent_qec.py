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
    def build_logical_bell_34q(
        theta_zz: float = 0.06,
        over_rot_z: float = 0.05,
        over_rot_x: float = 0.02,
        dynamical_decoupling: bool = False,
        inter_patch_zz: float = 0.02,
    ) -> Circuit:
        """34-qubit Fault-Tolerant Alice & Bob Logical Bell Pair |Phi+>_L = (|0_L 0_L> + |1_L 1_L>)/sqrt(2).

        Qubit layout (34 physical qubits = 17,179,869,184 complex amplitudes):
          - Alice Patch A (17q): data q0..q8,  Z-ancillas q18..q21, X-ancillas q22..q25
          - Bob   Patch B (17q): data q9..q17, Z-ancillas q26..q29, X-ancillas q30..q33

        Protocol:
          1. Unitarily prepare Alice in exact rotated surface code logical |+>_L (12 gates + 9 H).
          2. Unitarily prepare Bob   in exact rotated surface code logical |0>_L (12 gates).
          3. Apply Transversal Logical CNOT (9 parallel CX(Alice[i], Bob[i])) -> exact |Phi+>_L
             (all 16 stabilizers == +1, <X_L^A X_L^B> == +1, <Z_L^A Z_L^B> == +1).
          4. Subject all 18 data qubits (both patches) to non-Clifford coherent noise:
             - Intra-patch static ZZ crosstalk across all 24 nearest-neighbor couplers
             - Inter-patch residual ZZ crosstalk during transversal entanglement
             - Systematic Rz + Rx pulse over-rotations
             Optionally protected by 4-slice Checkerboard Echo Dynamical Decoupling on both patches.
          5. Extract ALL 16 surface-code stabilizers (8 Alice + 8 Bob) onto ancillas q18..q33
             and observe joint reduced density matrices (q22, q30) and (q18, q26).
        """
        qc = Circuit(34)

        # 1) Prepare Alice (q0..q8) in exact logical |+>_L via 90-deg rotated dual encoder + H
        rot90 = [2, 5, 8, 1, 4, 7, 0, 3, 6]
        for piv, rest in [(2, [1, 4, 5]), (6, [3, 4, 7]), (0, [3]), (8, [5])]:
            p = rot90[piv]
            qc.h(p)
            for t in rest:
                qc.cx(p, rot90[t])
        for i in range(9):
            qc.h(i)

        # 2) Prepare Bob (q9..q17) in exact logical |0>_L
        for piv, rest in [(2, [1, 4, 5]), (6, [3, 4, 7]), (0, [3]), (8, [5])]:
            qc.h(9 + piv)
            for t in rest:
                qc.cx(9 + piv, 9 + t)

        # 3) Transversal Logical CNOT: Alice (q0..q8) -> Bob (q9..q17) => |Phi+>_L!
        for i in range(9):
            qc.cx(i, 9 + i)

        # 4) Coherent-noise idle + crosstalk window (4 slices; optional Checkerboard Echo DD)
        zz_pairs_local = [
            (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
            (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8),
        ]
        # Sublattice bipartition across BOTH patches so intra-patch ZZ AND inter-patch ZZ cancel!
        # Alice: sub_a = (r+c)%2 == 0; Bob: invert parity so Alice[i] and Bob[i] sit on opposite sublattices!
        sub_a = [q for q in range(9) if ((q // 3) + (q % 3)) % 2 == 0] + [
            9 + q for q in range(9) if ((q // 3) + (q % 3)) % 2 == 1
        ]
        sub_b = [q for q in range(9) if ((q // 3) + (q % 3)) % 2 == 1] + [
            9 + q for q in range(9) if ((q // 3) + (q % 3)) % 2 == 0
        ]

        if theta_zz != 0.0 or over_rot_z != 0.0 or over_rot_x != 0.0 or inter_patch_zz != 0.0:
            for sl in range(4):
                for q in range(18):
                    if over_rot_z != 0.0:
                        qc.rz(over_rot_z * 0.25, q)
                    if over_rot_x != 0.0:
                        qc.rx(over_rot_x * 0.25, q)
                if theta_zz != 0.0:
                    for off in (0, 9):
                        for u, v in zz_pairs_local:
                            qc.rzz(theta_zz * 0.25, off + u, off + v)
                if inter_patch_zz != 0.0:
                    for i in range(9):
                        qc.rzz(inter_patch_zz * 0.25, i, 9 + i)
                if dynamical_decoupling:
                    for q in (sub_a if sl % 2 == 0 else sub_b):
                        qc.x(q)

        # 5) Full 16-stabilizer syndrome extraction on Alice (q18..q25) and Bob (q26..q33)
        z_stabs_local = [[0, 1, 3, 4], [4, 5, 7, 8], [1, 2], [6, 7]]
        x_stabs_local = [[1, 2, 4, 5], [3, 4, 6, 7], [0, 3], [5, 8]]

        for off_d, off_z, off_x in [(0, 18, 22), (9, 26, 30)]:
            for idx, supp in enumerate(z_stabs_local):
                anc = off_z + idx
                for dq in supp:
                    qc.cx(off_d + dq, anc)
            for idx, supp in enumerate(x_stabs_local):
                anc = off_x + idx
                qc.h(anc)
                for dq in supp:
                    qc.cx(anc, off_d + dq)
                qc.h(anc)

        # Zero-copy 2-qubit reduced density matrix observations across Alice & Bob!
        # Observe (Alice X0 ancilla q22, Bob X0 ancilla q30) and (Alice Z0 ancilla q18, Bob Z0 ancilla q26)
        qc.observe(22, 30)
        qc.observe(18, 26)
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
