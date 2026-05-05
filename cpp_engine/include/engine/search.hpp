#pragma once
#include "chess.hpp"
#include <cstdint>
#include <functional>
#include <string>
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

// Register a Python-side leaf evaluator.
// fn receives the board tensor (1152 floats) and returns a value in [-1, 1]
// from White's perspective (same convention as the trained value head).
// The search inverts tanh(cp/600) to convert to centipawns internally.
// Call clear_leaf_eval() to revert to the built-in heuristic.
void set_leaf_eval(std::function<float(const std::vector<float>&)> fn);
void clear_leaf_eval();
