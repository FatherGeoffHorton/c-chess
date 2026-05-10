#pragma once
#include "chess.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

struct SearchResult {
    std::string move;    // best move in UCI; empty if position is terminal
    int         score;   // centipawns from White's perspective
    int         depth;   // depth actually completed
    uint64_t    nodes;   // nodes visited (including quiescence)
};

// Iterative-deepening negamax alpha-beta with quiescence search.
// max_depth: search until this depth is completed (0 = unlimited).
// time_ms:   stop after this many milliseconds (0 = no limit).
// At least one of max_depth / time_ms must be non-zero.
SearchResult search(chess::Board& board, int max_depth, int time_ms = 0);

// Register a Python-side leaf evaluator.  fn receives the 1152-float board
// tensor and returns a value in [-1, 1] from White's perspective.
// Clears automatically when clear_leaf_eval() is called.
void set_leaf_eval(std::function<float(const std::vector<float>&)> fn);
void clear_leaf_eval();

// ── Batch GPU leaf evaluation ──────────────────────────────────────────────────
//
// Two-pass protocol for efficient GPU utilisation during distillation:
//
//   Pass 1 (collect):
//     set_collect_mode(true)
//     search(board, depth)          ← runs with C++ heuristic; records leaf tensors
//     leaves = get_and_clear_leaf_batch()
//     set_collect_mode(false)
//
//   GPU batch eval (Python):
//     values = net(batch_of_tensors)   ← one GPU call for all leaves
//
//   Pass 2 (cache-backed search):
//     set_eval_cache({hash: value, ...})
//     search(board, depth)          ← depth-0 cache hits replace qsearch
//     clear_eval_cache()
//
// Values in the cache are in [-1, 1] from White's perspective (same convention
// as set_leaf_eval).  Uncached depth-0 nodes fall back to qsearch as normal.

void set_collect_mode(bool enabled);
std::vector<std::pair<uint64_t, std::vector<float>>> get_and_clear_leaf_batch();
void set_eval_cache(std::unordered_map<uint64_t, float> cache);
void clear_eval_cache();
void clear_tt();   // wipe transposition table between passes
