#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ftlq_qec {

struct Edge {
    int u;            // detector index [0..num_detectors-1]
    int v;            // detector index, or -1 for boundary
    double weight;    // log((1-p)/p)
    uint8_t obs_flip; // 1 if this edge flips the logical observable
    int meas_id;      // >= 0 if this is a time-like measurement edge tied to soft-IQ measurement `meas_id`, else -1
};

struct DetectorGraph {
    int num_detectors = 0;
    int num_measurements = 0;
    std::vector<Edge> edges;
    // Adjacency list: adj[u] = list of edge indices
    std::vector<std::vector<int>> adj;

    void build_adjacency() {
        adj.assign(num_detectors, {});
        for (int i = 0; i < (int)edges.size(); ++i) {
            const auto& e = edges[i];
            if (e.u >= 0 && e.u < num_detectors) adj[e.u].push_back(i);
            if (e.v >= 0 && e.v < num_detectors) adj[e.v].push_back(i);
        }
    }
};

struct DecodeResult {
    uint8_t logical_flip = 0;
    double total_weight = 0.0;
    int num_defects = 0;
};

inline double prob_to_weight(double p) {
    p = std::clamp(p, 1e-7, 0.499999);
    return std::log((1.0 - p) / p);
}

// Builds the 1D Repetition Code spacetime detector graph for distance `d` and `rounds` syndrome rounds.
// Detectors are indexed (r, a) -> r * (d - 1) + a for r in [0..rounds], a in [0..d-2].
// Meas IDs: ancilla measurements [0 .. rounds*(d-1) - 1], final data readouts [rounds*(d-1) .. rounds*(d-1) + d - 1].
DetectorGraph build_repetition_graph(
    int d,
    int rounds,
    const std::vector<double>& p_data_qubit, // length d (per-round data error probability)
    const std::vector<double>& p_meas_anc,   // length d-1 (per-round ancilla readout error)
    const std::vector<double>& p_meas_final  // length d (final data readout error)
);

// Builds a 2D Rotated Surface Code Z-memory spacetime detector graph (distance d = 3 or 5).
// Z-stabilizers detect X errors; logical Z crosses top-to-bottom (or left-to-right) boundary.
DetectorGraph build_rotated_surface_z_graph(
    int d,
    int rounds,
    double p_data,
    double p_meas
);

// Zero-allocation scratchpad for sub-microsecond decoding across shots.
struct DecoderScratch {
    std::vector<double> dist;
    std::vector<uint8_t> obs_parity;
    std::vector<int> heap_node;
    std::vector<double> heap_dist;
    std::vector<int> defects;
    std::vector<double> pair_cost;
    std::vector<uint8_t> pair_obs;
    std::vector<double> bnd_cost;
    std::vector<uint8_t> bnd_obs;
    std::vector<double> dp;
    std::vector<uint8_t> dp_obs;
    std::vector<double> edge_weights;

    void prepare(const DetectorGraph& g) {
        dist.resize(g.num_detectors);
        obs_parity.resize(g.num_detectors);
        edge_weights.resize(g.edges.size());
        for (size_t i = 0; i < g.edges.size(); ++i) edge_weights[i] = g.edges[i].weight;
    }
};

// Exact Minimum-Weight Perfect Matching decoder on the detector graph.
// If `soft_p_err != nullptr` (length g.num_measurements), dynamically updates every measurement
// edge weight to log((1 - p_soft) / p_soft) for that shot before shortest-path + matching!
DecodeResult decode_mwpm_shot(
    const DetectorGraph& g,
    const uint8_t* detector_bits, // length g.num_detectors
    const double* soft_p_err,     // optional length g.num_measurements (nullptr = hard fixed weights)
    DecoderScratch& sc
);

// Fast Union-Find + Boundary Clustering decoder (O(E alpha(V)), ultra-low latency).
DecodeResult decode_union_find_shot(
    const DetectorGraph& g,
    const uint8_t* detector_bits,
    const double* soft_p_err,
    DecoderScratch& sc
);

} // namespace ftlq_qec
