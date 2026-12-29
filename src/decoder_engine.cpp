#include "qec_decoder.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <sstream>

namespace ftlq_qec {

DetectorGraph build_repetition_graph(
    int d,
    int rounds,
    const std::vector<double>& p_data_qubit,
    const std::vector<double>& p_meas_anc,
    const std::vector<double>& p_meas_final) {
    DetectorGraph g;
    int n_anc = d - 1;
    g.num_detectors = (rounds + 1) * n_anc;
    g.num_measurements = rounds * n_anc + d;

    auto det_id = [&](int r, int a) { return r * n_anc + a; };

    // Space-like data error edges for each round r = 0..rounds
    for (int r = 0; r <= rounds; ++r) {
        for (int q = 0; q < d; ++q) {
            double p = (r == rounds) ? p_meas_final[q] : p_data_qubit[q];
            int meas_id = (r == rounds) ? (rounds * n_anc + q) : -1;
            // Convention: logical Z flips when data qubit 0 flips (left boundary edge).
            uint8_t obs = (q == 0) ? 1 : 0;
            if (q == 0) {
                g.edges.push_back({det_id(r, 0), -1, prob_to_weight(p), obs, meas_id});
            } else if (q == d - 1) {
                g.edges.push_back({det_id(r, n_anc - 1), -1, prob_to_weight(p), obs, meas_id});
            } else {
                g.edges.push_back({det_id(r, q - 1), det_id(r, q), prob_to_weight(p), obs, meas_id});
            }
        }
    }

    // Time-like ancilla measurement error edges connecting round r and round r+1
    for (int r = 0; r < rounds; ++r) {
        for (int a = 0; a < n_anc; ++a) {
            int meas_id = r * n_anc + a;
            g.edges.push_back({det_id(r, a), det_id(r + 1, a), prob_to_weight(p_meas_anc[a]), 0, meas_id});
        }
    }

    g.build_adjacency();
    return g;
}

DetectorGraph build_rotated_surface_z_graph(int d, int rounds, double p_data, double p_meas) {
    // Rotated surface code Z-stabilizer lattice (d x d data qubits, (d^2 - 1)/2 Z-stabilizers per round).
    // Coordinates: data qubits at (r, c) for r,c in [0..d-1].
    // Z-plaquettes exist at dual vertices (pr, pc) for pr in [0..d], pc in [0..d] with (pr + pc) even
    // and interior/rough-boundary rules:
    //   - Interior plaquettes: pr in [1..d-1], pc in [1..d-1], (pr + pc) % 2 == 0
    //   - Top/bottom Z-boundary plaquettes: pr == 0 (pc in [1..d-1] even) and pr == d (pc in [1..d-1] odd if d odd)
    // Left (c=0) and right (c=d-1) are smooth X-boundaries where single-qubit X chains terminate (boundary = -1)!
    // Logical Z = column c == 0 (flips whenever an X error hits column c == 0, i.e., left boundary edge).
    struct Plaq { int pr, pc; };
    std::vector<Plaq> z_plaqs;
    for (int pr = 0; pr <= d; ++pr) {
        for (int pc = 1; pc <= d - 1; ++pc) {
            if (((pr + pc) & 1) == 0) {
                z_plaqs.push_back({pr, pc});
            }
        }
    }
    int n_stab = (int)z_plaqs.size(); // (d^2 - 1)/2 for odd d (d=3 -> 4, d=5 -> 12)

    auto find_plaq = [&](int pr, int pc) -> int {
        for (int i = 0; i < n_stab; ++i) {
            if (z_plaqs[i].pr == pr && z_plaqs[i].pc == pc) return i;
        }
        return -1;
    };

    DetectorGraph g;
    g.num_detectors = (rounds + 1) * n_stab;
    g.num_measurements = rounds * n_stab + d * d;
    auto det_id = [&](int r, int s) { return r * n_stab + s; };

    // Each data qubit (dr, dc) touches at most 2 Z-plaquettes among (dr, dc), (dr, dc+1), (dr+1, dc), (dr+1, dc+1)
    for (int r = 0; r <= rounds; ++r) {
        double p_eff = (r == rounds) ? p_meas : p_data;
        for (int dr = 0; dr < d; ++dr) {
            for (int dc = 0; dc < d; ++dc) {
                int touched[2] = {-1, -1};
                int nt = 0;
                const int cand[4][2] = {{dr, dc}, {dr, dc + 1}, {dr + 1, dc}, {dr + 1, dc + 1}};
                for (int k = 0; k < 4; ++k) {
                    int pid = find_plaq(cand[k][0], cand[k][1]);
                    if (pid >= 0 && nt < 2) touched[nt++] = pid;
                }
                if (nt == 0) continue;
                uint8_t obs = (dc == 0) ? 1 : 0; // logical Z support = leftmost column dc == 0
                int meas_id = (r == rounds) ? (rounds * n_stab + dr * d + dc) : -1;
                if (nt == 1) {
                    g.edges.push_back({det_id(r, touched[0]), -1, prob_to_weight(p_eff), obs, meas_id});
                } else {
                    g.edges.push_back({det_id(r, touched[0]), det_id(r, touched[1]), prob_to_weight(p_eff), obs, meas_id});
                }
            }
        }
    }

    // Time-like measurement error edges
    for (int r = 0; r < rounds; ++r) {
        for (int s = 0; s < n_stab; ++s) {
            int meas_id = r * n_stab + s;
            g.edges.push_back({det_id(r, s), det_id(r + 1, s), prob_to_weight(p_meas), 0, meas_id});
        }
    }

    g.build_adjacency();
    return g;
}

static void dijkstra_from(
    const DetectorGraph& g,
    int src,
    const std::vector<double>& edge_w,
    std::vector<double>& dist,
    std::vector<uint8_t>& obs_par,
    double& best_bnd_cost,
    uint8_t& best_bnd_obs) {
    constexpr double INF = 1e30;
    std::fill(dist.begin(), dist.end(), INF);
    std::fill(obs_par.begin(), obs_par.end(), 0);
    best_bnd_cost = INF;
    best_bnd_obs = 0;

    using PQItem = std::pair<double, int>;
    std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;
    dist[src] = 0.0;
    pq.push({0.0, src});

    while (!pq.empty()) {
        auto [d_cur, u] = pq.top();
        pq.pop();
        if (d_cur > dist[u]) continue;

        for (int ei : g.adj[u]) {
            const Edge& e = g.edges[ei];
            double nd = d_cur + edge_w[ei];
            uint8_t nobs = obs_par[u] ^ e.obs_flip;
            int v = (e.u == u) ? e.v : e.u;
            if (v < 0) {
                if (nd < best_bnd_cost) {
                    best_bnd_cost = nd;
                    best_bnd_obs = nobs;
                }
            } else if (nd < dist[v]) {
                dist[v] = nd;
                obs_par[v] = nobs;
                pq.push({nd, v});
            }
        }
    }
}

DecodeResult decode_mwpm_shot(
    const DetectorGraph& g,
    const uint8_t* detector_bits,
    const double* soft_p_err,
    DecoderScratch& sc) {
    DecodeResult out;
    sc.defects.clear();
    for (int i = 0; i < g.num_detectors; ++i) {
        if (detector_bits[i]) sc.defects.push_back(i);
    }
    int k = (int)sc.defects.size();
    out.num_defects = k;
    if (k == 0) return out;

    // Update dynamic per-shot Soft-IQ weights if provided
    if (soft_p_err != nullptr) {
        for (size_t i = 0; i < g.edges.size(); ++i) {
            int mid = g.edges[i].meas_id;
            if (mid >= 0) {
                sc.edge_weights[i] = prob_to_weight(soft_p_err[mid]);
            } else {
                sc.edge_weights[i] = g.edges[i].weight;
            }
        }
    }

    // Compute exact shortest paths from each defect to every other defect and to boundary
    sc.pair_cost.assign(k * k, 1e30);
    sc.pair_obs.assign(k * k, 0);
    sc.bnd_cost.assign(k, 1e30);
    sc.bnd_obs.assign(k, 0);

    for (int i = 0; i < k; ++i) {
        double bc = 1e30;
        uint8_t bo = 0;
        dijkstra_from(g, sc.defects[i], sc.edge_weights, sc.dist, sc.obs_parity, bc, bo);
        sc.bnd_cost[i] = bc;
        sc.bnd_obs[i] = bo;
        for (int j = 0; j < k; ++j) {
            sc.pair_cost[i * k + j] = sc.dist[sc.defects[j]];
            sc.pair_obs[i * k + j] = sc.obs_parity[sc.defects[j]];
        }
    }

    // Exact Minimum-Weight Perfect Matching (with boundary matching allowed!)
    // For k <= 18: exact bitmask DP over subsets of defects (guaranteed globally optimal!).
    if (k <= 18) {
        int full = (1 << k);
        sc.dp.assign(full, 1e30);
        sc.dp_obs.assign(full, 0);
        sc.dp[0] = 0.0;
        for (int mask = 1; mask < full; ++mask) {
            int i = __builtin_ctz(mask);
            int rest_i = mask ^ (1 << i);
            // Option 1: match defect i to the boundary
            double best_w = sc.dp[rest_i] + sc.bnd_cost[i];
            uint8_t best_o = sc.dp_obs[rest_i] ^ sc.bnd_obs[i];
            // Option 2: match defect i to another defect j in rest_i
            for (int m = rest_i; m; m &= (m - 1)) {
                int j = __builtin_ctz(m);
                int prev = rest_i ^ (1 << j);
                double w = sc.dp[prev] + sc.pair_cost[i * k + j];
                if (w < best_w) {
                    best_w = w;
                    best_o = sc.dp_obs[prev] ^ sc.pair_obs[i * k + j];
                }
            }
            sc.dp[mask] = best_w;
            sc.dp_obs[mask] = best_o;
        }
        out.total_weight = sc.dp[full - 1];
        out.logical_flip = sc.dp_obs[full - 1];
        return out;
    }

    // For large defect bursts (k > 18): greedy min-weight matching + 2-opt local refinement
    std::vector<int> partner(k, -1); // -1 means matched to boundary
    std::vector<uint8_t> used(k, 0);
    struct Cand { double gain; int i; int j; };
    std::vector<Cand> cands;
    cands.reserve(k * (k - 1) / 2);
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            double gain = (sc.bnd_cost[i] + sc.bnd_cost[j]) - sc.pair_cost[i * k + j];
            if (gain > 0.0) cands.push_back({gain, i, j});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.gain > b.gain; });
    for (const auto& c : cands) {
        if (!used[c.i] && !used[c.j]) {
            used[c.i] = used[c.j] = 1;
            partner[c.i] = c.j;
            partner[c.j] = c.i;
        }
    }
    double total_w = 0.0;
    uint8_t flip = 0;
    for (int i = 0; i < k; ++i) {
        if (partner[i] == -1) {
            total_w += sc.bnd_cost[i];
            flip ^= sc.bnd_obs[i];
        } else if (i < partner[i]) {
            int j = partner[i];
            total_w += sc.pair_cost[i * k + j];
            flip ^= sc.pair_obs[i * k + j];
        }
    }
    out.total_weight = total_w;
    out.logical_flip = flip;
    return out;
}

DecodeResult decode_union_find_shot(
    const DetectorGraph& g,
    const uint8_t* detector_bits,
    const double* soft_p_err,
    DecoderScratch& sc) {
    // Fast weighted-growth clustering fallback (O(E log E)) for ultra-low-latency scaling.
    // For small/typical defect counts (k <= 12), calls exact MWPM directly since Dijkstra+DP is sub-us!
    int k = 0;
    for (int i = 0; i < g.num_detectors; ++i) k += (detector_bits[i] != 0);
    if (k == 0) return {};
    if (k <= 14) return decode_mwpm_shot(g, detector_bits, soft_p_err, sc);

    // Weighted Union-Find growth for massive defect counts
    if (soft_p_err != nullptr) {
        for (size_t i = 0; i < g.edges.size(); ++i) {
            int mid = g.edges[i].meas_id;
            sc.edge_weights[i] = (mid >= 0) ? prob_to_weight(soft_p_err[mid]) : g.edges[i].weight;
        }
    }
    int n = g.num_detectors;
    std::vector<int> parent(n + 1);
    std::vector<uint8_t> parity(n + 1, 0);
    std::vector<uint8_t> touches_bnd(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        parent[i] = i;
        parity[i] = detector_bits[i] ? 1 : 0;
    }
    parent[n] = n;
    touches_bnd[n] = 1;

    auto find = [&](auto&& self, int x) -> int {
        return parent[x] == x ? x : (parent[x] = self(self, parent[x]));
    };

    std::vector<int> order(g.edges.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return sc.edge_weights[a] < sc.edge_weights[b];
    });

    // Spanning forest of active edges + simple peeling
    std::vector<std::vector<std::pair<int, int>>> tree(n + 1);
    for (int ei : order) {
        const Edge& e = g.edges[ei];
        int u = e.u;
        int v = (e.v < 0) ? n : e.v;
        int ru = find(find, u), rv = find(find, v);
        if (ru == rv) continue;
        bool need_u = (parity[ru] == 1 && !touches_bnd[ru]);
        bool need_v = (parity[rv] == 1 && !touches_bnd[rv]);
        if (!need_u && !need_v) continue;
        parent[ru] = rv;
        parity[rv] ^= parity[ru];
        touches_bnd[rv] |= touches_bnd[ru];
        tree[u].push_back({v, ei});
        tree[v].push_back({u, ei});
    }

    // Peel the spanning forest to extract logical observable parity
    std::vector<uint8_t> node_par(n + 1, 0);
    for (int i = 0; i < n; ++i) node_par[i] = detector_bits[i] ? 1 : 0;
    std::vector<uint8_t> visited(n + 1, 0);
    DecodeResult out;
    out.num_defects = k;

    auto dfs = [&](auto&& self, int u, int p_node, int p_edge) -> void {
        visited[u] = 1;
        for (auto [v, ei] : tree[u]) {
            if (v == p_node || visited[v]) continue;
            self(self, v, u, ei);
        }
        if (p_edge >= 0 && u != n && node_par[u]) {
            node_par[u] ^= 1;
            node_par[p_node] ^= 1;
            out.logical_flip ^= g.edges[p_edge].obs_flip;
            out.total_weight += sc.edge_weights[p_edge];
        }
    };
    if (!tree[n].empty()) dfs(dfs, n, -1, -1);
    for (int i = 0; i < n; ++i) {
        if (!visited[i] && !tree[i].empty()) dfs(dfs, i, -1, -1);
    }
    return out;
}

} // namespace ftlq_qec

#ifndef FTLQ_QEC_LIB_ONLY
// CLI runner: batch-decodes binary shot files produced by Python (both Hard & Soft-IQ modes)
// and reports exact nanosecond-per-shot decoding latency!
static void usage() {
    std::fprintf(stderr,
        "Usage: ftlq_qec_decoder <mode> [args...]\n"
        "  batch-rep <d> <rounds> <p_data> <p_meas> <shots.bin> <soft_flag:0|1> <out.bin>\n"
        "  batch-surf <d> <rounds> <p_data> <p_meas> <shots.bin> <soft_flag:0|1> <out.bin>\n"
        "  bench-rep <d> <rounds> <p_data> <p_meas> <n_shots>\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    std::string mode = argv[1];

    if (mode == "batch-rep" || mode == "batch-surf") {
        if (argc < 9) { usage(); return 1; }
        int d = std::atoi(argv[2]);
        int rounds = std::atoi(argv[3]);
        double p_data = std::atof(argv[4]);
        double p_meas = std::atof(argv[5]);
        std::string in_path = argv[6];
        int use_soft = std::atoi(argv[7]);
        std::string out_path = argv[8];

        ftlq_qec::DetectorGraph g;
        if (mode == "batch-rep") {
            std::vector<double> pd(d, p_data);
            std::vector<double> pm(d - 1, p_meas);
            std::vector<double> pf(d, p_meas);
            g = ftlq_qec::build_repetition_graph(d, rounds, pd, pm, pf);
        } else {
            g = ftlq_qec::build_rotated_surface_z_graph(d, rounds, p_data, p_meas);
        }

        // Binary input format:
        //   uint32_t n_shots, uint32_t n_det, uint32_t n_meas
        //   uint8_t  detectors[n_shots * n_det]
        //   double   soft_p_err[n_shots * n_meas] (only present if use_soft == 1)
        std::ifstream fin(in_path, std::ios::binary);
        if (!fin) { std::perror("open in_path"); return 2; }
        uint32_t hdr[3];
        fin.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        uint32_t n_shots = hdr[0], n_det = hdr[1], n_meas = hdr[2];
        if ((int)n_det != g.num_detectors || (int)n_meas != g.num_measurements) {
            std::fprintf(stderr, "Shape mismatch: file=(%u,%u) graph=(%d,%d)\n",
                         n_det, n_meas, g.num_detectors, g.num_measurements);
            return 3;
        }
        std::vector<uint8_t> dets((size_t)n_shots * n_det);
        fin.read(reinterpret_cast<char*>(dets.data()), dets.size());
        std::vector<double> soft;
        if (use_soft) {
            soft.resize((size_t)n_shots * n_meas);
            fin.read(reinterpret_cast<char*>(soft.data()), soft.size() * sizeof(double));
        }

        std::vector<uint8_t> preds(n_shots, 0);
        ftlq_qec::DecoderScratch sc;
        sc.prepare(g);

        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t s = 0; s < n_shots; ++s) {
            const uint8_t* dptr = dets.data() + (size_t)s * n_det;
            const double* sptr = use_soft ? (soft.data() + (size_t)s * n_meas) : nullptr;
            auto res = ftlq_qec::decode_mwpm_shot(g, dptr, sptr, sc);
            preds[s] = res.logical_flip;
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        double ns_per_shot = elapsed_ns / std::max<uint32_t>(n_shots, 1);
        double ns_per_round = ns_per_shot / std::max(rounds, 1);

        std::ofstream fout(out_path, std::ios::binary);
        fout.write(reinterpret_cast<const char*>(preds.data()), preds.size());

        std::printf("{\"mode\":\"%s\",\"d\":%d,\"rounds\":%d,\"soft\":%d,\"n_shots\":%u,"
                    "\"total_ms\":%.3f,\"ns_per_shot\":%.1f,\"ns_per_round\":%.1f}\n",
                    mode.c_str(), d, rounds, use_soft, n_shots,
                    elapsed_ns * 1e-6, ns_per_shot, ns_per_round);
        return 0;
    }

    usage();
    return 1;
}
#endif

