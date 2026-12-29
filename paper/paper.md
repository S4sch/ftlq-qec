# Full-Wavefunction 34-Qubit Coherent-Noise Simulation of Entangled Surface-Code Logical Qubits and Sub-Microsecond Soft-IQ Readout Decoding

**Authors:** Sascha (`S4sch`) & FTLQ Contributors  
**Date:** December 2026  
**Code & Artifacts:** [https://github.com/S4sch/ftlq-qec](https://github.com/S4sch/ftlq-qec) · Built on [https://github.com/S4sch/ftlq](https://github.com/S4sch/ftlq)

---

## Abstract

Most quantum error correction (QEC) simulations rely on stabilizer/Clifford tools such as Stim, which model physical noise strictly as stochastic Pauli flips and cannot capture non-Clifford coherent $ZZ$ crosstalk or microwave pulse over-rotations on multi-logical-qubit circuits. Using **FTLQ** on a single dual-socket Intel Xeon Platinum 8352Y server (`--bfp32 --numa-split`, 128 threads, `130.0 GiB`, `norm = 1.0000000000`), we execute full-wavefunction **34-qubit (`17.18` billion complex amplitudes)** simulations of **two entangled distance-3 Rotated Surface Code logical qubits** (Alice `17q` + Bob `17q` prepared in the fault-tolerant logical Bell pair $|\Phi^+\rangle_L = \frac{|0_L 0_L\rangle + |1_L 1_L\rangle}{\sqrt{2}}$) under realistic IBM Heron r2 coherent $ZZ$ crosstalk, finite-duration imperfect echo pulses, and stochastic $T_2$ dephasing.

We observe three concrete results:
1. **Cross-Patch Correlated Coherent Failures:** Residual inter-patch $ZZ$ crosstalk during transversal logical CNOT gates generates **`2.94×`–`5.65×` more simultaneous Alice+Bob stabilizer failures** than independent-error models predict.
2. **Opposite-Parity Robust Alternating `±X` Checkerboard DD:** Staggering Alice's and Bob's echo sublattices with opposite parity reduces cross-patch correlated failures by **`39.6×`** under realistic finite-duration imperfect echo pulses (`0.08281% → 0.00209%`, restoring independent correlation `1.00×`), while alternating `+X / -X` pulse signs eliminates the **`+0.41%` Z-stabilizer pulse over-rotation penalty** suffered by single-sign `+X` echoes.
3. **Soft-IQ Analog Readout Decoding & `96.4 ns/round` FTLC AOT Decoder:** Preserving continuous dispersive microwave IQ waveform likelihoods instead of hard binary rounding cuts 2D distance-3 surface-code logical error rates by **`54.7%`** (`1.360% → 0.616%`) with zero extra physical qubits—and **`6.16×`** overall (`5.280% → 0.857%`) across 5 rounds when combined with finite-pulse DD—while an `ftlc 0.5.3` AOT-compiled C++23 decoder compiles in **`27.2 ms`** and decodes at **`96.4 ns/round`** (**`10.3×` faster** than the `1,000 ns` superconducting real-time budget).

---

## 1. Automated 156-Qubit IBM Heron r2 Heavy-Hex Placement

Modeling the exact 156-qubit heavy-hex brick-wall topology of IBM Heron r2 (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`: `8×16` row qubits + `7×4` bridge qubits, `176` couplers, max degree `3`) with realistic daily calibration (median CZ `0.24%`, readout `1.1%`, $T_1 \approx 140\ \mu\text{s}$, $T_2 \approx 95\ \mu\text{s}$, plus 5 TLS hot-spots), our automated placer packs clean non-overlapping logical patches with **0 TLS hot-spot hits**:
- `[[4, 2, 2]]` Iceberg detection: **18 patches = 36 logical qubits** (best CZ `0.177%`)
- 1D Repetition (`d=5`): **12 patches = 12 logical qubits** (best CZ `0.179%`)
- Native Heavy-Hex (`d=3`, `23q`): **4 patches = 4 logical qubits** (best CZ `0.188%`)
- Fold-Unfold Surface (`d=3`, `37q`): **2 patches = 2 logical qubits** (best CZ `0.203%`)
- Native Heavy-Hex (`d=5`, `65q`): **2 patches = 2 logical qubits** (best CZ `0.222%`)

---

## 2. Live 34-Qubit Alice & Bob Coherent-Noise Logical Bell Pair (`17.18B` Amplitudes)

Alice (`q0..q8` data, `q18..q25` ancillas) and Bob (`q9..q17` data, `q26..q33` ancillas) are encoded into exact rotated surface-code codewords ($|+\rangle_L$ and $|0\rangle_L$) and entangled via 9 transversal CNOTs into $|\Phi^+\rangle_L$ (verified to `0.000e+00` error on FTLQ's exact algebraic ring in `1.314 ms`, `nnz = 512`, all 16 stabilizers $= +1$, $\langle X_L^A X_L^B \rangle = \langle Z_L^A Z_L^B \rangle = +1$).

### 2.1 Realistic IBM Heron r2 Finite-Pulse + Fast $T_2$ Results (`128T`, `130.0 GiB`, `norm = 1.0000000000`)
| 34q Realistic Finite-Pulse + Fast $T_2$ Protocol | Runtime | Alice / Bob X-Syndrome (`ZZ + Z`) | Cross-Patch Joint `P(A=1 & B=1)` | Alice / Bob Z-Syndrome (`Rx` + pulse err) |
| :--- | :---: | :---: | :---: | :---: |
| No DD | `44.5 s` | `1.1088%` / `2.5428%` | `0.08281%` (`2.94×` correlated!) | `0.0597%` / `0.0597%` |
| Single-Sign `+X` DD | `90.5 s` | `0.3862%` / `0.5436%` | `0.00220%` (`37.6×` lower) | `0.4705%` / `0.4702%` (`+0.41%` penalty!) |
| **Robust Alternating `±X` DD** | **`68.1 s`** | **`0.3852%` / `0.5425%`** (**`2.88×` / `4.69×` lower**) | **`0.00209%`** (**`39.6×` lower**, `1.00×` decoupled!) | **`0.0599%` / `0.0601%`** (**penalty wiped out!**) |

*(In idealized instantaneous-pulse static-$ZZ$ simulation, opposite-parity DD suppresses X-syndrome errors by `140,772×`; adding finite pulse width, `0.032%` pulse over-rotation, and fast Markovian $T_2$ yields the realistic `2.88×`–`4.69×` single-patch and `39.6×` cross-patch gains above.)*

---

## 3. Soft-IQ Dispersive Microwave Readout Waves & Sub-Microsecond FTLC Decoding

Modeling time-resolved superconducting IQ waveforms $I(t), Q(t)$ with resonator ring-up, amplifier noise, mid-pulse $T_1$ decay jumps ($|1\rangle \to |0\rangle$), and $|2\rangle$ leakage:
1. **Why Wave Inversion Alone Cannot Replace QEC at Depth:** Readout matrix inversion (M3) removes readout bias cleanly on shallow circuits (`1.10×–4.45×` shot overhead for `1–16q`), but deep circuit noise hits an exponential sampling wall (`21.6×` already at 16q depth 20).
2. **Soft-IQ Analog Waveforms Supercharge QEC (25k–30k Shots, FTLC C++23 MWPM):**
   - Repetition `d=3, R=5`: Hard `0.476%` → Soft-IQ **`0.208%`** (**`-56.3%`**)
   - Repetition `d=5, R=5`: Hard `0.020%` → Soft-IQ **`0.008%`** (**`-60.0%`**)
   - 2D Surface `d=3, R=3`: Hard `1.360%` → Soft-IQ **`0.616%`** (**`-54.7%`**)
   - End-to-end 5-round 2D Surface `d=3` (30,000 shots): Baseline `5.280%` → Finite-Pulse DD + Hard `1.810%` (`2.92×`) → **Finite-Pulse DD + Soft-IQ `0.857%` (`6.16×` lower!)**.
3. **Sub-Microsecond Real-Time AOT Decoder (`ftlc 0.5.3`):** `ftlq_qec_aot` compiles a calibration-specialized 2D Surface `d=3, R=3` binary in **`27.2 ms`** that decodes 25,000 shots at **`289.2 ns/shot` (`96.4 ns/round`)** with `0 / 25,000` mismatches vs. general MWPM—**`10.3×` faster** than the `1,000 ns` superconducting real-time QEC budget.

---

## 4. Scientific Scope & Next Step (Live Hardware Validation)
All results in this preprint are exact numerical simulations and cross-verified to `< 1e-18` against Qiskit Aer `0.18.4` (`17q` and `23q` coherent-noise patches). Live experimental validation of the automated heavy-hex placer, opposite-parity alternating `±X` DD, and Soft-IQ decoder on physical IBM Heron r2 hardware (`ibm_kingston` / `ibm_fez`) via [ibm_runner.py](../python/ftlq_qec/ibm_runner.py) is the immediate next milestone.
