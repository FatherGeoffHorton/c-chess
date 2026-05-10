#include "engine/eval.hpp"
#include <algorithm>
#include <cstdint>

// ── Material values (centipawns) ──────────────────────────────────────────────

static constexpr int MAT[6] = {100, 320, 330, 500, 900, 20'000};
//                              P    N    B    R    Q    K

// ── Game-phase weights ────────────────────────────────────────────────────────

static constexpr int PHASE_WEIGHT[6] = {0, 1, 1, 2, 4, 0};
//                                       P  N  B  R  Q  K
static constexpr int TOTAL_PHASE = 24;  // 4N + 4B + 4R + 2Q (both sides)

// ── Piece-square tables ───────────────────────────────────────────────────────
// Indexed rank-8-first, a-file-left:
//   index 0  = a8 … index 7  = h8   (rank 8)
//   index 56 = a1 … index 63 = h1   (rank 1)
//
// Mapping from Disservin square sq (0=a1, 63=h8):
//   WHITE piece: pst_idx = (7 - sq/8)*8 + sq%8
//   BLACK piece: pst_idx = sq  (identity already mirrors correctly)

static constexpr int PAWN_PST[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
};

static constexpr int KNIGHT_PST[64] = {
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
};

static constexpr int BISHOP_PST[64] = {
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
};

static constexpr int ROOK_PST[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
};

static constexpr int QUEEN_PST[64] = {
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
};

// King: separate midgame (castled) and endgame (centralise) PSTs
static constexpr int KING_MG_PST[64] = {
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
};

static constexpr int KING_EG_PST[64] = {
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
};

static const chess::PieceType PTYPES[6] = {
    chess::PieceType::PAWN,   chess::PieceType::KNIGHT,
    chess::PieceType::BISHOP, chess::PieceType::ROOK,
    chess::PieceType::QUEEN,  chess::PieceType::KING,
};

// ── Bitboard file masks ───────────────────────────────────────────────────────

static constexpr std::uint64_t FILE_BB[8] = {
    0x0101010101010101ULL, 0x0202020202020202ULL,
    0x0404040404040404ULL, 0x0808080808080808ULL,
    0x1010101010101010ULL, 0x2020202020202020ULL,
    0x4040404040404040ULL, 0x8080808080808080ULL,
};

static constexpr std::uint64_t ADJ_FILES[8] = {
    FILE_BB[1],
    FILE_BB[0] | FILE_BB[2],
    FILE_BB[1] | FILE_BB[3],
    FILE_BB[2] | FILE_BB[4],
    FILE_BB[3] | FILE_BB[5],
    FILE_BB[4] | FILE_BB[6],
    FILE_BB[5] | FILE_BB[7],
    FILE_BB[6],
};

// All squares strictly above rank r (r in 0-7; rank 0 = rank-1 in chess notation)
static inline std::uint64_t ranks_above(int r) {
    return (r >= 7) ? 0ULL : ~((1ULL << ((r + 1) * 8)) - 1ULL);
}

// All squares strictly below rank r
static inline std::uint64_t ranks_below(int r) {
    return (r <= 0) ? 0ULL : (1ULL << (r * 8)) - 1ULL;
}

// ── Pawn structure ────────────────────────────────────────────────────────────

// Passed pawn bonus by rank (0-indexed; 0 and 7 are unreachable for pawns)
static constexpr int PASSED_BONUS[8] = {0, 10, 20, 30, 50, 75, 100, 0};

static int pawn_structure(const chess::Board& board, chess::Color color) {
    chess::Color enemy  = (color == chess::Color::WHITE) ? chess::Color::BLACK
                                                         : chess::Color::WHITE;
    std::uint64_t own   = board.pieces(chess::PieceType::PAWN, color).getBits();
    std::uint64_t foe   = board.pieces(chess::PieceType::PAWN, enemy).getBits();

    int score = 0;
    std::uint64_t tmp = own;
    while (tmp) {
        int sq   = __builtin_ctzll(tmp);
        tmp     &= tmp - 1;
        int file = sq % 8;
        int rank = sq / 8;

        // Doubled: more than one own pawn on this file
        if (__builtin_popcountll(own & FILE_BB[file]) > 1)
            score -= 15;

        // Isolated: no own pawn on adjacent files
        if (!(own & ADJ_FILES[file]))
            score -= 15;

        // Passed: no enemy pawn in forward cone (own file + adjacent, forward ranks)
        std::uint64_t cone = FILE_BB[file]
                           | (file > 0 ? FILE_BB[file - 1] : 0ULL)
                           | (file < 7 ? FILE_BB[file + 1] : 0ULL);
        if (color == chess::Color::WHITE) {
            if (!(foe & cone & ranks_above(rank)))
                score += PASSED_BONUS[rank];
        } else {
            if (!(foe & cone & ranks_below(rank)))
                score += PASSED_BONUS[7 - rank];
        }
    }
    return score;
}

// ── Rook on open / semi-open file ─────────────────────────────────────────────

static int rook_open_file_bonus(const chess::Board& board, chess::Color color) {
    chess::Color enemy = (color == chess::Color::WHITE) ? chess::Color::BLACK
                                                        : chess::Color::WHITE;
    std::uint64_t own_pawns = board.pieces(chess::PieceType::PAWN, color).getBits();
    std::uint64_t foe_pawns = board.pieces(chess::PieceType::PAWN, enemy).getBits();
    std::uint64_t rooks     = board.pieces(chess::PieceType::ROOK,  color).getBits();

    int score = 0;
    while (rooks) {
        int sq  = __builtin_ctzll(rooks);
        rooks  &= rooks - 1;
        std::uint64_t fbb = FILE_BB[sq % 8];
        if (!(own_pawns & fbb))
            score += (foe_pawns & fbb) ? 10 : 20;  // semi-open : open
    }
    return score;
}

// ── King safety ───────────────────────────────────────────────────────────────

static int king_safety_penalty(const chess::Board& board, chess::Color color) {
    auto king_bb = board.pieces(chess::PieceType::KING, color);
    if (!king_bb) return 0;
    int king_sq     = king_bb.lsb();
    int rank        = king_sq / 8;
    int file        = king_sq % 8;
    int shield_rank = (color == chess::Color::WHITE) ? rank + 1 : rank - 1;
    if (shield_rank < 0 || shield_rank > 7) return 0;

    std::uint64_t pawns = board.pieces(chess::PieceType::PAWN, color).getBits();
    int penalty = 0;
    for (int df = -1; df <= 1; ++df) {
        int f = file + df;
        if (f < 0 || f > 7) continue;
        if (!((pawns >> (shield_rank * 8 + f)) & 1u))
            penalty += 15;
    }
    return penalty;
}

// ── Main evaluation ───────────────────────────────────────────────────────────

int evaluate(const chess::Board& board) {
    // Game phase: 256 = full midgame, 0 = full endgame
    int phase = 0;
    for (int ti = 0; ti < 6; ++ti) {
        if (!PHASE_WEIGHT[ti]) continue;
        phase += PHASE_WEIGHT[ti] * board.pieces(PTYPES[ti], chess::Color::WHITE).count();
        phase += PHASE_WEIGHT[ti] * board.pieces(PTYPES[ti], chess::Color::BLACK).count();
    }
    phase = std::min(phase, TOTAL_PHASE);
    int mg_factor = (phase * 256 + TOTAL_PHASE / 2) / TOTAL_PHASE;
    int eg_factor = 256 - mg_factor;

    int score_mg = 0, score_eg = 0;

    // Material + PST for pawns through queens (same table for mg and eg)
    static const int* const NON_KING_PST[5] = {
        PAWN_PST, KNIGHT_PST, BISHOP_PST, ROOK_PST, QUEEN_PST
    };
    for (int ti = 0; ti < 5; ++ti) {
        const int* pst = NON_KING_PST[ti];
        const int  mat = MAT[ti];
        auto wbb = board.pieces(PTYPES[ti], chess::Color::WHITE);
        while (wbb) {
            int sq = wbb.pop();
            int v  = mat + pst[(7 - sq / 8) * 8 + sq % 8];
            score_mg += v;
            score_eg += v;
        }
        auto bbb = board.pieces(PTYPES[ti], chess::Color::BLACK);
        while (bbb) {
            int sq = bbb.pop();
            int v  = mat + pst[sq];
            score_mg -= v;
            score_eg -= v;
        }
    }

    // King: tapered between midgame (castled) and endgame (centralised) PSTs
    {
        auto wbb = board.pieces(chess::PieceType::KING, chess::Color::WHITE);
        while (wbb) {
            int sq  = wbb.pop();
            int idx = (7 - sq / 8) * 8 + sq % 8;
            score_mg += MAT[5] + KING_MG_PST[idx];
            score_eg += MAT[5] + KING_EG_PST[idx];
        }
        auto bbb = board.pieces(chess::PieceType::KING, chess::Color::BLACK);
        while (bbb) {
            int sq = bbb.pop();
            score_mg -= MAT[5] + KING_MG_PST[sq];
            score_eg -= MAT[5] + KING_EG_PST[sq];
        }
    }

    // Bishop pair bonus (same weight both phases)
    if (board.pieces(chess::PieceType::BISHOP, chess::Color::WHITE).count() >= 2) {
        score_mg += 30; score_eg += 30;
    }
    if (board.pieces(chess::PieceType::BISHOP, chess::Color::BLACK).count() >= 2) {
        score_mg -= 30; score_eg -= 30;
    }

    // Pawn structure: doubled, isolated, passed (same weight both phases)
    int ps = pawn_structure(board, chess::Color::WHITE)
           - pawn_structure(board, chess::Color::BLACK);
    score_mg += ps;
    score_eg += ps;

    // Rooks on open/semi-open files (mg only — fades via taper in endgame)
    score_mg += rook_open_file_bonus(board, chess::Color::WHITE);
    score_mg -= rook_open_file_bonus(board, chess::Color::BLACK);

    // King safety (mg only — fades via taper in endgame)
    score_mg -= king_safety_penalty(board, chess::Color::WHITE);
    score_mg += king_safety_penalty(board, chess::Color::BLACK);

    return (score_mg * mg_factor + score_eg * eg_factor) / 256;
}
