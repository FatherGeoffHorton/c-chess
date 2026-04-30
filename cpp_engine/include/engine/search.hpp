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
// max_depth is in plies (half-moves). Typical useful range: 1–6.
SearchResult search(chess::Board& board, int max_depth);
