#include "engine/eval.hpp"

// ── Material values (centipawns) ──────────────────────────────────────────────

static constexpr int MAT[6] = {100, 320, 330, 500, 900, 20'000};
//                              P    N    B    R    Q    K

// ── Piece-square tables ───────────────────────────────────────────────────────
// Indexed rank-8-first, a-file-left:
//   index 0  = a8 … index 7  = h8   (rank 8)
//   index 8  = a7 … index 15 = h7   (rank 7)
//   …
//   index 56 = a1 … index 63 = h1   (rank 1)
//
// Mapping from Disservin square sq (0=a1, 63=h8):
//   WHITE piece: pst_idx = (7 - sq/8)*8 + sq%8
//   BLACK piece: pst_idx = sq  (identity already mirrors correctly)

static constexpr int PAWN_PST[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,   // rank 8 — impossible for pawns
    50, 50, 50, 50, 50, 50, 50, 50,   // rank 7 — one step from promotion
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,   // rank 2 — starting rank; penalise d/e to encourage advance
     0,  0,  0,  0,  0,  0,  0,  0,   // rank 1 — impossible for pawns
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

// Midgame king: stay castled, avoid centre
static constexpr int KING_PST[64] = {
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
};

static const int* const PIECE_PST[6] = {
    PAWN_PST, KNIGHT_PST, BISHOP_PST, ROOK_PST, QUEEN_PST, KING_PST
};

static const chess::PieceType PTYPES[6] = {
    chess::PieceType::PAWN,   chess::PieceType::KNIGHT,
    chess::PieceType::BISHOP, chess::PieceType::ROOK,
    chess::PieceType::QUEEN,  chess::PieceType::KING,
};

// ── King-safety helper ────────────────────────────────────────────────────────

static int king_safety_penalty(const chess::Board& board, chess::Color color) {
    auto king_bb = board.pieces(chess::PieceType::KING, color);
    if (!king_bb) return 0;
    int king_sq    = king_bb.lsb();
    int rank       = king_sq / 8;
    int file       = king_sq % 8;
    int shield_rank = (color == chess::Color::WHITE) ? rank + 1 : rank - 1;
    if (shield_rank < 0 || shield_rank > 7) return 0;

    std::uint64_t pawn_bits = board.pieces(chess::PieceType::PAWN, color).getBits();
    int penalty = 0;
    for (int df = -1; df <= 1; ++df) {
        int f = file + df;
        if (f < 0 || f > 7) continue;
        int sq = shield_rank * 8 + f;
        if (!((pawn_bits >> sq) & 1u))
            penalty += 15;   // 15 cp per missing shield pawn
    }
    return penalty;
}

// ── Main evaluation ───────────────────────────────────────────────────────────

int evaluate(const chess::Board& board) {
    int score = 0;

    for (int ti = 0; ti < 6; ++ti) {
        const int* pst = PIECE_PST[ti];
        const int  mat = MAT[ti];

        auto wbb = board.pieces(PTYPES[ti], chess::Color::WHITE);
        while (wbb) {
            int sq  = wbb.pop();
            score  += mat + pst[(7 - sq / 8) * 8 + sq % 8];
        }

        auto bbb = board.pieces(PTYPES[ti], chess::Color::BLACK);
        while (bbb) {
            int sq  = bbb.pop();
            score  -= mat + pst[sq];   // sq is already the mirrored index for black
        }
    }

    score -= king_safety_penalty(board, chess::Color::WHITE);
    score += king_safety_penalty(board, chess::Color::BLACK);

    return score;
}
