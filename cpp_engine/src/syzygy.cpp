#include "engine/syzygy.hpp"
#include <climits>
#include <string>

extern "C" {
#include "tbprobe.h"
}

static std::string g_tb_path;

static const chess::PieceType SYZY_PTYPES[6] = {
    chess::PieceType::PAWN,   chess::PieceType::KNIGHT,
    chess::PieceType::BISHOP, chess::PieceType::ROOK,
    chess::PieceType::QUEEN,  chess::PieceType::KING,
};

unsigned syzygy_init(const std::string& path) {
    if (path == g_tb_path) return TB_LARGEST;
    g_tb_path = path;
    tb_init(path.c_str());
    return TB_LARGEST;
}

int syzygy_probe_wdl(const chess::Board& board) {
    if (TB_LARGEST == 0) return INT_MIN;

    uint64_t white = 0, black = 0;
    uint64_t kings = 0, queens = 0, rooks = 0, bishops = 0, knights = 0, pawns = 0;
    int n = 0;

    for (int t = 0; t < 6; ++t) {
        uint64_t wb = board.pieces(SYZY_PTYPES[t], chess::Color::WHITE).getBits();
        uint64_t bb = board.pieces(SYZY_PTYPES[t], chess::Color::BLACK).getBits();
        n += __builtin_popcountll(wb) + __builtin_popcountll(bb);
        white |= wb;
        black |= bb;
        switch (t) {
            case 0: pawns   = wb | bb; break;
            case 1: knights = wb | bb; break;
            case 2: bishops = wb | bb; break;
            case 3: rooks   = wb | bb; break;
            case 4: queens  = wb | bb; break;
            case 5: kings   = wb | bb; break;
        }
    }

    if (n > static_cast<int>(TB_LARGEST)) return INT_MIN;

    chess::Square ep  = board.enpassantSq();
    unsigned      ep_sq = (ep != chess::Square::NO_SQ)
                          ? static_cast<unsigned>(ep.index()) : 0u;
    bool wtm = (board.sideToMove() == chess::Color::WHITE);

    unsigned result = tb_probe_wdl(
        white, black, kings, queens, rooks, bishops, knights, pawns,
        ep_sq, /*rule50=*/0u, /*castling=*/0u, wtm
    );

    if (result == TB_RESULT_FAILED) return INT_MIN;

    const int stm_sign = wtm ? 1 : -1;
    if (result == TB_WIN)  return  stm_sign;
    if (result == TB_LOSS) return -stm_sign;
    return 0;  // TB_DRAW, TB_BLESSED_LOSS, TB_CURSED_WIN
}
