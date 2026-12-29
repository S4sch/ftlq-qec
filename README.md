# FTLQ-QEC: Automated Heavy-Hex QEC, Soft-IQ Readout Wave Decoding & Coherent-Noise Verification

Built on **[FTLQ](https://github.com/S4sch/ftlq)** (Faster-Than-Light Quantum Simulator) and **[FTLC](https://github.com/rysana-os/ftlc)** (`0.5.3` + EVEX streaming-store patch), **FTLQ-QEC** is an end-to-end open-source quantum error correction and dispersive readout-wave research stack targeting **156-qubit IBM Heron r2** processors (`ibm_fez`, `ibm_marrakesh`, `ibm_kingston`).

## What's Inside

1. **156-Qubit IBM Heron r2 Heavy-Hex Automated Placer ([heavy_hex.py](python/ftlq_qec/heavy_hex.py))**
   - Exact 156-qubit brick-wall heavy-hex topology (`8×16` row qubits + `7×4` bridge qubits, `176` couplers, max degree `3`).
   - Loads either live daily IBM Quantum calibration data (`from_ibm_backend`) or realistic Heron r2 snapshots with TLS hot-spots.
   - Automatically packs non-overlapping logical patches (`[[4,2,2]]` Iceberg, 1D repetition `d=3..51`, native heavy-hex `d=3`/`d=5`, fold-unfold `d=3`) while dodging defective qubits/couplers, and emits OpenQASM 3.0 with gap-aware XY4 Dynamical Decoupling.

2. **Dispersive Microwave Readout Wave Lab ([readout_wave.py](python/ftlq_qec/readout_wave.py))**
   - Simulates full analog superconducting IQ microwave waveforms $I(t), Q(t)$ with resonator ring-up, amplifier noise, mid-pulse $T_1$ decay jumps ($|1\rangle \to |0\rangle$), and $|2\rangle$ leakage.
   - Computes exact time-resolved Bayesian trajectory log-likelihood ratios (LLRs) and quantifies both **Readout Matrix Inversion (M3)** vs. the **exponential deep-circuit variance wall**, and **Soft-IQ analog waveform decoding**.

3. **FTLC-Compiled C++23 QEC Decoder & AOT Specializer ([decoder_engine.cpp](src/decoder_engine.cpp), [aot_qec_codegen.cpp](src/aot_qec_codegen.cpp))**
   - Compiles in **`0.079 s` with `ftlc 0.5.3`** (vs `5.524 s` with `g++` — **70× faster**).
   - Supports **per-shot continuous Soft-IQ edge reweighting** inside exact MWPM and Union-Find decoding.
   - **AOT Specializer (`ftlq_qec_aot`)** compiles a hardware-calibrated 2D Surface Code `d=3, R=3` decoder binary in **`0.034 s`** that decodes in **`97.2 ns/round`** (**10.3× faster** than the `1,000 ns` superconducting real-time QEC budget!).

4. **Exact Full-Wavefunction Coherent-Noise QEC in FTLQ ([coherent_qec.py](python/ftlq_qec/coherent_qec.py))**
   - Simulates non-Clifford static $ZZ$ crosstalk and pulse over-rotations on full 17-qubit rotated surface codes and 23-qubit native heavy-hex patches (noise that Clifford/Pauli tools like `Stim` cannot simulate), cross-verified to `< 1e-18` against Qiskit Aer (`0.18.4`).

5. **Plug-and-Play IBM Quantum Open Plan Runner ([ibm_runner.py](python/ftlq_qec/ibm_runner.py))**
   - Connects directly to `ibm_kingston` / `ibm_fez` / `ibm_marrakesh` via `qiskit-ibm-runtime` `SamplerV2` and decodes live hardware syndromes on your local server.

## Verified Results (HPE ProLiant DL380 Gen10 Plus, Xeon Platinum 8352Y)

### 1. Logical Qubits Packed on 156-Qubit IBM Heron r2 (0 TLS Hot-Spot Hits)
| Code Family | Physical Qubits / Patch | Patches Packed | Total Logical Qubits | Best Patch Mean CZ Error |
| :--- | :---: | :---: | :---: | :---: |
| `[[4, 2, 2]]` Iceberg (detection) | 6 (2 logical) | 18 | **36** | `0.177%` |
| 1D Repetition (`d=5`) | 9 (1 logical) | 12 | **12** | `0.179%` |
| Native Heavy-Hex (`d=3`) | 23 (1 logical) | 4 | **4** | `0.188%` |
| Fold-Unfold Surface (`d=3`) | 37 (1 logical) | 2 | **2** | `0.203%` |
| Native Heavy-Hex (`d=5`) | 65 (1 logical) | 2 | **2** | `0.222%` |

### 2. Hard-Threshold vs. Soft-IQ Analog Waveform Decoding (25,000 Shots Each)
| Code | Hard Binary LER | **Soft-IQ Wave LER** | **Relative LER Reduction** | Latency |
| :--- | :---: | :---: | :---: | :---: |
| Repetition `d=3, R=5` | `0.476%` | **`0.208%`** | **`-56.3%`** | `175 ns/shot` |
| Repetition `d=5, R=5` | `0.020%` | **`0.008%`** | **`-60.0%`** | `709 ns/shot` |
| 2D Surface `d=3, R=3` | `1.360%` | **`0.616%`** | **`-54.7%`** | `399 ns/shot` (`97.2 ns/round` AOT!) |

### 3. Exact Full-Wavefunction Coherent-Noise QEC (`FTLQ` vs. Qiskit Aer)
- **17q Rotated Surface `d=3` (`ZZ = 0.06`, `Rz = 0.05`, `Rx = 0.02`):**
  - No DD: `P(X-anc = 1) = 0.006068181272` | Aer diff **`8.67e-19`** | **`FTLQ` `4.11 ms` vs Aer `13.47 ms`**
  - Checkerboard Echo DD: `P(X-anc = 1) = 0.000000121219` (**`50,059×` coherent syndrome suppression!**) | Aer diff **`5.31e-20`**
- **23q Native Heavy-Hex `d=3` (coherent noise):** `P(meas0 = 1) = 0.000199973335` | Aer diff **`1.08e-19`** | **`FTLQ` `28.74 ms` vs Aer `135.64 ms` (`4.7×` faster)**

### 4. LIVE 34-Qubit Alice & Bob Fault-Tolerant Logical Bell Pair (`17.18B` Amplitudes, `130 GiB`, 128T)
Two full distance-3 Rotated Surface Code logical qubits (Alice `17q` + Bob `17q` = **34 physical qubits**) entangled via transversal CNOT into $|\Phi^+\rangle_L = \frac{|0_L 0_L\rangle + |1_L 1_L\rangle}{\sqrt{2}}$ and run via [examples/logical_bell_34q.py](examples/logical_bell_34q.py) on dual-socket Xeon Platinum 8352Y (`--bfp32 --numa-split`, `130.0 GiB`, `norm = 1.000000000011`):

| Configuration | Runtime (128T) | Alice / Bob X-Syndrome Click (`ZZ+Rz`) | Joint Cross-Patch Click `P(A=1 & B=1)` | Z-Syndrome Click (`Rx`) |
| :--- | :---: | :---: | :---: | :---: |
| Noiseless (`--exact` $\mathbb{Z}[\omega_8, \frac{1}{2}]$) | `1.31 ms` | `0` (exact) | `0` (exact) | `0` (exact) |
| Coherent Noise — **No DD** | `64.78 s` | `1.1436784%` / `1.1436784%` | **`0.0739371%`** (`5.65×` above independent!) | `0.0598689%` |
| Coherent Noise — **Dual-Patch Echo DD** | `64.50 s` | **`0.0000081%`** / **`0.0000081%`** (**`140,772×` lower!**) | **`0.0000005%`** (**`147,874×` lower!**) | `0.0599569%` |

### 5. Paper-Grade Realistic IBM Heron r2 Study ([examples/paper_realistic_dd_study.py](examples/paper_realistic_dd_study.py))
Adding real hardware imperfections (finite echo pulse width with active mid-pulse $ZZ$, `0.032%` echo pulse over-rotation, stochastic $T_1 = 140\ \mu\text{s}$ / $T_2 = 95\ \mu\text{s}$ Markovian dephasing, and `~1.5%` analog microwave readout waves):

**LIVE 34-Qubit Alice & Bob Bell Pair (`128T`, `norm = 1.0000000000`):**

| 34q Realistic Finite-Pulse + Fast $T_2$ Protocol | Alice / Bob X-Syndrome (`ZZ + Z`) | Joint Cross-Patch `P(A=1 & B=1)` | Alice / Bob Z-Syndrome (`Rx` + pulse error) |
| :--- | :---: | :---: | :---: |
| No DD (`44.5 s`) | `1.1088%` / `2.5428%` | `0.08281%` (`2.94×` correlated!) | `0.0597%` / `0.0597%` |
| Single-Sign `+X` DD (`90.5 s`) | `0.3862%` / `0.5436%` | `0.00220%` (`37.6×` lower) | `0.4705%` / `0.4702%` (`+0.41%` penalty!) |
| **Robust Alternating `±X` DD** (`68.1 s`) | **`0.3852%` / `0.5425%`** (**`2.88×` / `4.69×` lower**) | **`0.00209%`** (**`39.6×` lower**, `1.00×` decoupled!) | **`0.0599%` / `0.0601%`** (**penalty eliminated!**) |

**End-to-End 5-Round Decoded 2D Surface Code `d=3` LER (`30,000` shots, FTLC Decoder):**
  - Baseline (No DD + Hard Readout): **`5.280%`**
  - Finite-Pulse Echo DD + Hard Readout: **`1.810%`** (**`2.92×` lower**)
  - Finite-Pulse Echo DD + **Soft-IQ Analog Wave**: **`0.857%`** (**`6.16×` lower!**)

## Quick Start

```bash
./build.sh
python3 tests/verify_all.py
```

## Related Repositories
- Core Quantum Simulation Framework: **[S4sch/ftlq](https://github.com/S4sch/ftlq)**
- Patched Faster-Than-Light Compiler (`ftlc`): **[S4sch/ftlc](https://github.com/S4sch/ftlc)**
