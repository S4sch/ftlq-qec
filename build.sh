#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$ROOT/build"

CXX="${CXX:-/home/deck/bin/ftlc}"
FLAGS=(-O3 -std=c++23 -march=native -I"$ROOT/src")

echo "[FTLQ-QEC] Compiling C++23 AVX-512 decoders with $CXX..."
T0=$(date +%s%N)
"$CXX" "${FLAGS[@]}" "$ROOT/src/decoder_engine.cpp" -o "$ROOT/build/ftlq_qec_decoder"
"$CXX" "${FLAGS[@]}" -DFTLQ_QEC_LIB_ONLY "$ROOT/src/decoder_engine.cpp" "$ROOT/src/aot_qec_codegen.cpp" -o "$ROOT/build/ftlq_qec_aot"
T1=$(date +%s%N)
ELAPSED=$(awk "BEGIN {printf \"%.3f\", ($T1 - $T0)/1e9}")
echo "[FTLQ-QEC] Built build/ftlq_qec_decoder and build/ftlq_qec_aot in ${ELAPSED}s"
