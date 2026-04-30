#pragma once
#include <vector>
#include "chess.hpp"

// Feature tensor layout: 18 planes × 8 × 8 = 1152 floats
//
//  Planes  0– 5: White P, N, B, R, Q, K
//  Planes  6–11: Black P, N, B, R, Q, K
//  Planes 12–15: Castling rights  WK, WQ, BK, BQ  (plane filled with 1s if right exists)
//  Plane  16:    Side to move  (1.0 = white, 0.0 = black)
//  Plane  17:    En-passant square  (1.0 on that square only)

static constexpr int FEATURE_PLANES = 18;
static constexpr int TENSOR_SIZE    = FEATURE_PLANES * 64;  // 1152

std::vector<float> board_to_tensor(const chess::Board& board);
