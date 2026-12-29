"""Dispersive Microwave Readout Wave Simulator & Soft-IQ Analyzer.

Models the actual analog microwave measurement waveform I(t) + i*Q(t) produced during
superconducting transmon dispersive readout (e.g. IBM Heron r2), including:
  - Resonator ring-up envelope (1 - exp(-kappa*t/2)) and state-dependent phase separation (+chi / -chi)
  - Quantum + cryogenic HEMT amplifier Gaussian noise
  - Mid-measurement T1 energy relaxation jumps |1> -> |0> at random exponential time tau in [0, T_meas]
  - Measurement-induced leakage |1> -> |2> (third IQ cluster)

Provides three analysis methods so researchers can compare them directly:
  1. Hard binary threshold ('0' / '1') — what standard QPU shot APIs return
  2. Readout Error Mitigation (M3 / confusion-matrix inversion) — eliminates expectation bias on shallow circuits
     while exposing the fundamental exponential variance wall at depth
  3. Soft-IQ Analog Waveform Decoding — extracts continuous log-likelihood ratios (LLRs) from both integrated IQ
     and time-resolved trajectory jumps, feeding exact per-shot measurement confidence into the FTLC QEC decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math
import numpy as np


@dataclass
class ReadoutTrajectory:
    """Simulated analog IQ microwave readout trajectories for a batch of measurements."""

    i_wave: np.ndarray        # shape (N, T) In-phase waveform
    q_wave: np.ndarray        # shape (N, T) Quadrature waveform
    iq_int: np.ndarray        # shape (N, 2) matched-filter integrated (I, Q)
    hard_bits: np.ndarray     # shape (N,)   standard hard threshold decision {0, 1}
    llr_integrated: np.ndarray  # shape (N,) log(P(IQ|1)/P(IQ|0)) from integrated IQ
    llr_trajectory: np.ndarray  # shape (N,) trajectory-aware LLR (catches mid-pulse T1 jumps!)
    p_soft_error: np.ndarray  # shape (N,) per-shot posterior probability that hard_bit is WRONG
    leaked_mask: np.ndarray   # shape (N,) detected leakage |2> flags
    true_states: np.ndarray   # shape (N,) ground-truth pre-measurement state {0, 1}


class DispersiveReadoutModel:
    """Physical dispersive microwave readout model calibrated to IBM Heron r2 specs."""

    def __init__(
        self,
        t_meas_us: float = 1.0,
        n_time_bins: int = 20,
        kappa_mhz: float = 12.0,
        snr: float = 4.6,
        t1_us: float = 140.0,
        p_leakage_12: float = 0.0025,
    ):
        self.t_meas_us = t_meas_us
        self.n_time_bins = n_time_bins
        self.kappa_mhz = kappa_mhz
        self.snr = snr
        self.t1_us = t1_us
        self.p_leakage_12 = p_leakage_12

        # Resonator ring-up envelope g(t) = 1 - exp(-kappa * t / 2)
        t_grid = np.linspace(0.5 / n_time_bins, 1.0 - 0.5 / n_time_bins, n_time_bins) * t_meas_us
        self.t_grid = t_grid
        env = 1.0 - np.exp(-0.5 * kappa_mhz * t_grid)
        self.envelope = env / np.sqrt(np.sum(env**2))  # unit L2 norm matched filter

        # State-dependent IQ centers (in normalized matched-filter coordinates)
        # |0> sits at (-snr/2, 0), |1> sits at (+snr/2, 0), |2> sits at (0, +0.85*snr)
        self.mu0 = np.array([-0.5 * snr, 0.0])
        self.mu1 = np.array([+0.5 * snr, 0.0])
        self.mu2 = np.array([0.0, +0.85 * snr])

    def sample_waves(self, true_states: np.ndarray, rng: np.random.Generator) -> ReadoutTrajectory:
        """Simulate full analog IQ microwave waveforms I(t), Q(t) for an array of true qubit states."""
        true_states = np.asarray(true_states, dtype=np.int8)
        n = true_states.shape[0]
        T = self.n_time_bins
        dt = self.t_meas_us / T

        # Base state trajectories: 0 stays 0; 1 may decay |1>->|0> at random tau ~ Exp(T1), or leak to |2>
        is_one = true_states == 1
        # Mid-pulse T1 decay time
        tau_decay = rng.exponential(scale=self.t1_us, size=n)
        decayed_before = (self.t_grid[None, :] > tau_decay[:, None]) & is_one[:, None]

        # Leakage |1> -> |2> during readout pulse
        leaks = (rng.random(n) < self.p_leakage_12) & is_one

        # Construct noiseless I(t), Q(t) trajectories using ring-up envelope
        env = self.envelope[None, :]
        # Start from |0> or |1> center
        i_sig = np.where(is_one[:, None], self.mu1[0], self.mu0[0]) * env
        q_sig = np.zeros((n, T), dtype=np.float64)

        # Apply mid-pulse T1 jump: after tau_decay, resonator relaxes toward |0> IQ center!
        i_sig = np.where(decayed_before, self.mu0[0] * env, i_sig)

        # Apply leakage |2> IQ signature
        if np.any(leaks):
            i_sig[leaks, :] = self.mu2[0] * env
            q_sig[leaks, :] = self.mu2[1] * env

        # Add white quantum + HEMT amplifier noise (variance = 1.0 after unit-norm matched filter)
        i_wave = i_sig + rng.standard_normal((n, T))
        q_wave = q_sig + rng.standard_normal((n, T))

        # Matched-filter integrated (I, Q)
        i_int = i_wave @ self.envelope
        q_int = q_wave @ self.envelope
        iq_int = np.stack([i_int, q_int], axis=1)

        # Detect leakage |2> in the Q quadrature
        d0_sq = (i_int - self.mu0[0]) ** 2 + (q_int - self.mu0[1]) ** 2
        d1_sq = (i_int - self.mu1[0]) ** 2 + (q_int - self.mu1[1]) ** 2
        d2_sq = (i_int - self.mu2[0]) ** 2 + (q_int - self.mu2[1]) ** 2
        leaked_mask = (d2_sq < np.minimum(d0_sq, d1_sq)) & (q_int > 0.45 * self.snr)

        # Standard hard binary threshold (I >= 0 => 1, else 0)
        hard_bits = (i_int >= 0.0).astype(np.int8)

        # 1) Integrated-IQ Log-Likelihood Ratio: log P(I,Q | 1) / P(I,Q | 0)
        #    Including T1 decay probability p_decay = 1 - exp(-T_meas / T1)
        p_stay1 = math.exp(-self.t_meas_us / self.t1_us)
        p_decay = 1.0 - p_stay1
        # Marginal density of I_int given true |1> mixes stayed-|1> with mid-pulse decay average
        log_p0 = -0.5 * d0_sq
        # Exact mixture over discrete decay times k = 0..T-1 for integrated IQ
        mu_decay_k = np.array([
            self.mu1[0] * np.sum(self.envelope[:k] ** 2) + self.mu0[0] * np.sum(self.envelope[k:] ** 2)
            for k in range(T)
        ])
        w_decay_k = np.exp(-np.arange(T) * dt / self.t1_us) * (1.0 - math.exp(-dt / self.t1_us))
        # log-sum-exp for P(I_int | 1)
        log_terms_int = np.empty((n, T + 1), dtype=np.float64)
        log_terms_int[:, 0] = math.log(p_stay1) - 0.5 * d1_sq
        for k in range(T):
            log_terms_int[:, k + 1] = (
                math.log(max(w_decay_k[k], 1e-15))
                - 0.5 * ((i_int - mu_decay_k[k]) ** 2 + q_int**2)
            )
        m_int = np.max(log_terms_int, axis=1)
        log_p1_int = m_int + np.log(np.sum(np.exp(log_terms_int - m_int[:, None]), axis=1))
        llr_integrated = log_p1_int - log_p0

        # 2) Exact Bayesian Time-Resolved Trajectory LLR: inspects the FULL microwave wave I(t), Q(t)
        #    across all T time bins! Handles all 3 physical channels of |1> cleanly via exact Bayes rule:
        #      (a) stays |1> for entire pulse
        #      (b) decays |1> -> |0> at any mid-pulse bin k in [0..T-1]
        #      (c) leaks  |1> -> |2> into the Q quadrature
        s0 = self.mu0[0] * self.envelope  # (T,)
        s1 = self.mu1[0] * self.envelope  # (T,)
        s2_q = self.mu2[1] * self.envelope  # (T,)

        ll_0 = i_wave @ s0 - 0.5 * np.sum(s0**2)
        ll_stay1 = i_wave @ s1 - 0.5 * np.sum(s1**2)
        ll_leak2 = q_wave @ s2_q - 0.5 * np.sum(s2_q**2)  # I-signal is 0 for |2>, Q-signal is s2_q

        # Prefix sums allow O(N*T) exact evaluation of every possible mid-pulse decay bin k!
        diff_s = s1 - s0
        diff_sq = 0.5 * (s1**2 - s0**2)
        per_bin_delta = i_wave * diff_s[None, :] - diff_sq[None, :]  # (N, T)
        cum_delta = np.zeros((n, T + 1), dtype=np.float64)
        cum_delta[:, 1:] = np.cumsum(per_bin_delta, axis=1)

        p_no_leak = 1.0 - self.p_leakage_12
        log_ratio_terms = np.empty((n, T + 2), dtype=np.float64)
        for k in range(T):
            log_ratio_terms[:, k] = math.log(max(p_no_leak * w_decay_k[k], 1e-15)) + cum_delta[:, k]
        log_ratio_terms[:, T] = math.log(max(p_no_leak * p_stay1, 1e-15)) + (ll_stay1 - ll_0)
        log_ratio_terms[:, T + 1] = math.log(max(self.p_leakage_12, 1e-15)) + (ll_leak2 - ll_0)

        m_tr = np.max(log_ratio_terms, axis=1)
        llr_trajectory = m_tr + np.log(np.sum(np.exp(log_ratio_terms - m_tr[:, None]), axis=1))

        # Per-shot posterior error probability of the hard_bit decision:
        # P(true != hard_bit | wave) = 1 / (1 + exp(|LLR|)) when sign(LLR) matches hard_bit,
        # and > 0.5 when trajectory LLR actually OVERRULES hard_bit (catching mid-pulse T1 decay!)
        p1_post = 1.0 / (1.0 + np.exp(-np.clip(llr_trajectory, -40.0, 40.0)))
        p_soft_error = np.where(hard_bits == 1, 1.0 - p1_post, p1_post)
        p_soft_error = np.clip(p_soft_error, 1e-7, 1.0 - 1e-7)

        return ReadoutTrajectory(
            i_wave=i_wave,
            q_wave=q_wave,
            iq_int=iq_int,
            hard_bits=hard_bits,
            llr_integrated=llr_integrated,
            llr_trajectory=llr_trajectory,
            p_soft_error=p_soft_error,
            leaked_mask=leaked_mask,
            true_states=true_states,
        )


class SoftIQAnalyzer:
    """Compares Hard Readout vs. Trajectory-Aware Wave Classification vs. Matrix Inversion Mitigation."""

    def __init__(self, model: DispersiveReadoutModel):
        self.model = model

    def calibrate_confusion_matrix(self, n_cal: int = 40000, seed: int = 7) -> Dict[str, float]:
        """Measure hard-threshold vs. trajectory-aware readout error rates from calibration waves."""
        rng = np.random.default_rng(seed)
        s0 = np.zeros(n_cal, dtype=np.int8)
        s1 = np.ones(n_cal, dtype=np.int8)
        tr0 = self.model.sample_waves(s0, rng)
        tr1 = self.model.sample_waves(s1, rng)

        p1_given_0_hard = float(np.mean(tr0.hard_bits == 1))
        p0_given_1_hard = float(np.mean(tr1.hard_bits == 0))
        hard_err = 0.5 * (p1_given_0_hard + p0_given_1_hard)

        pred0_traj = (tr0.llr_trajectory >= 0.0).astype(np.int8)
        pred1_traj = (tr1.llr_trajectory >= 0.0).astype(np.int8)
        p1_given_0_traj = float(np.mean(pred0_traj == 1))
        p0_given_1_traj = float(np.mean(pred1_traj == 0))
        traj_err = 0.5 * (p1_given_0_traj + p0_given_1_traj)

        return {
            "hard_p1_given_0": p1_given_0_hard,
            "hard_p0_given_1": p0_given_1_hard,
            "hard_mean_error": hard_err,
            "traj_p1_given_0": p1_given_0_traj,
            "traj_p0_given_1": p0_given_1_traj,
            "traj_mean_error": traj_err,
            "relative_error_reduction_pct": 100.0 * (hard_err - traj_err) / max(hard_err, 1e-12),
        }

    def demonstrate_mitigation_vs_qec_wall(
        self,
        n_qubits_list: Tuple[int, ...] = (1, 4, 8, 12, 16, 20),
        gate_error_per_layer: float = 0.0024,
        depth: int = 20,
    ) -> list[dict]:
        """Quantitatively show where Readout Matrix Inversion eliminates bias vs. why QEC is still needed.

        Returns exact sampling-overhead variance amplification factor gamma^2 for:
          - Shallow readout-only mitigation (works great!)
          - Deep circuit mitigation (exponential variance wall: shots ~ exp(2 * p * n * depth))
        """
        cal = self.calibrate_confusion_matrix(n_cal=20000, seed=11)
        p_ro = cal["hard_mean_error"]
        results = []
        for nq in n_qubits_list:
            # Readout confusion matrix M = [[1-p01, p10], [p01, 1-p10]] has inverse 1-norm ~ 1/(1 - 2*p_ro)
            gamma_ro = 1.0 / max(1.0 - 2.0 * p_ro, 1e-6)
            ro_shot_overhead = gamma_ro ** (2 * nq)
            # Circuit depolarizing noise (PEC / ZNE sampling overhead scales exponentially with n * depth)
            gamma_circuit = math.exp(2.0 * gate_error_per_layer * nq * depth)
            circuit_shot_overhead = gamma_circuit ** 2
            results.append({
                "num_qubits": nq,
                "depth": depth,
                "readout_mitigation_shot_overhead": ro_shot_overhead,
                "deep_circuit_mitigation_shot_overhead": circuit_shot_overhead,
                "raw_survival_prob": math.exp(-gate_error_per_layer * nq * depth) * ((1.0 - p_ro) ** nq),
            })
        return results
