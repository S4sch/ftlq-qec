"""IBM Quantum Open Plan Connector for FTLQ-QEC.

Once you have a free IBM Quantum API token (10 min/month on 156q Heron r2 chips such as
ibm_kingston, ibm_fez, ibm_marrakesh), save it once via:

    python3 -c '
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(token="YOUR_IBM_TOKEN", plans_preference=["open"], overwrite=True)
    '

Then run this module to automatically:
  1. Fetch live daily calibration from IBM Heron r2
  2. Auto-place your logical qubit patch on the cleanest physical qubits (dodging TLS hot-spots)
  3. Inject XY4 Dynamical Decoupling and execute on real superconducting qubits via SamplerV2
  4. Decode the live syndromes on your DL380 with our FTLC-compiled C++23 AVX-512 decoder!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import numpy as np

from .heavy_hex import HeronHeavyHex

DEFAULT_DECODER_BIN = os.path.join(
    os.path.dirname(__file__), "..", "..", "build", "ftlq_qec_decoder"
)


def run_live_ibm_repetition(
    backend_name: str = "ibm_kingston",
    distance: int = 7,
    rounds: int = 5,
    shots: int = 4096,
    dynamical_decoupling: bool = True,
) -> dict:
    """Place, execute, and decode a live repetition-code logical qubit on IBM Heron r2."""
    try:
        from qiskit import qasm3
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    except ImportError as exc:
        raise RuntimeError(
            "Install qiskit-ibm-runtime (`pip install qiskit-ibm-runtime`) to run on live IBM QPU hardware."
        ) from exc

    service = QiskitRuntimeService()
    backend = service.backend(backend_name)
    topo, cal = HeronHeavyHex.from_ibm_backend(backend)
    patch = topo.place_repetition_chain(distance, cal)
    if patch is None:
        raise RuntimeError(f"Could not place distance-{distance} chain on {backend_name}")

    qasm_str = topo.emit_repetition_qasm3(
        patch, rounds=rounds, initial_logical_state=0, dynamical_decoupling=dynamical_decoupling
    )
    qc = qasm3.loads(qasm_str)

    # Transpile onto the exact auto-selected physical qubits
    from qiskit.compiler import transpile
    layout = patch.data_qubits + patch.ancilla_qubits
    tqc = transpile(qc, backend=backend, initial_layout=layout, optimization_level=1)

    sampler = SamplerV2(mode=backend)
    job = sampler.run([tqc], shots=shots)
    pub_res = job.result()[0]

    syn_bits = pub_res.data.syn.get_bitstrings()
    data_bits = pub_res.data.final_data.get_bitstrings()

    # Convert bitstrings into detector events and decode on DL380 with FTLC decoder
    n_anc = distance - 1
    n_det = (rounds + 1) * n_anc
    n_meas = rounds * n_anc + distance
    dets = np.zeros((shots, n_det), dtype=np.uint8)
    raw_obs = np.zeros(shots, dtype=np.uint8)

    for s in range(shots):
        # Qiskit returns big-endian bitstrings
        sb = [int(c) for c in reversed(syn_bits[s])]
        db = [int(c) for c in reversed(data_bits[s])]
        raw_obs[s] = db[0]
        for r in range(rounds):
            for a in range(n_anc):
                prev = 0 if r == 0 else sb[(r - 1) * n_anc + a]
                dets[s, r * n_anc + a] = sb[r * n_anc + a] ^ prev
        for a in range(n_anc):
            final_par = db[a] ^ db[a + 1]
            dets[s, rounds * n_anc + a] = final_par ^ sb[(rounds - 1) * n_anc + a]

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as fin, tempfile.NamedTemporaryFile(
        suffix=".bin", delete=False
    ) as fout:
        in_path, out_path = fin.name, fout.name
        np.array([shots, n_det, n_meas], dtype=np.uint32).tofile(fin)
        dets.tofile(fin)

    try:
        cmd = [
            DEFAULT_DECODER_BIN,
            "batch-rep",
            str(distance),
            str(rounds),
            f"{patch.mean_cz_error:.6f}",
            f"{patch.mean_readout_error:.6f}",
            in_path,
            "0",
            out_path,
        ]
        res_json = json.loads(subprocess.check_output(cmd, text=True).strip())
        preds = np.fromfile(out_path, dtype=np.uint8)
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.unlink(p)

    logical_err = float(np.mean(preds != raw_obs))
    raw_phys_err = float(np.mean(raw_obs != 0))
    return {
        "backend": backend_name,
        "job_id": job.job_id(),
        "distance": distance,
        "rounds": rounds,
        "shots": shots,
        "physical_qubits": patch.physical_qubits,
        "mean_cz_error": patch.mean_cz_error,
        "mean_readout_error": patch.mean_readout_error,
        "raw_physical_error": raw_phys_err,
        "decoded_logical_error": logical_err,
        "decoder_perf": res_json,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FTLQ-QEC live on IBM Quantum Open Plan hardware")
    ap.add_argument("--backend", default="ibm_kingston")
    ap.add_argument("--distance", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--no-dd", action="store_true")
    args = ap.parse_args()
    out = run_live_ibm_repetition(
        backend_name=args.backend,
        distance=args.distance,
        rounds=args.rounds,
        shots=args.shots,
        dynamical_decoupling=not args.no_dd,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
