#pragma once
#include "chess.hpp"

// Static evaluation of a chess position.
// Returns centipawns from White's perspective:
//   positive = White advantage
//   negative = Black advantage
//
// Components:
//   material balance  (dominant term)
//   piece-square tables for all 6 piece types
//   king safety  (pawn shield penalty)
//
// Does NOT include search or mobility; call before or after make/unmake.
int evaluate(const chess::Board& board);
