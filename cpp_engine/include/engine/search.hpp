#pragma once
#include "chess.hpp"
#include <cstdint>
#include <string>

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
