#include "engine/features.hpp"

static const chess::PieceType PIECE_TYPES[6] = {
    chess::PieceType::PAWN,   chess::PieceType::KNIGHT,
    chess::PieceType::BISHOP, chess::PieceType::ROOK,
    chess::PieceType::QUEEN,  chess::PieceType::KING
};
static const chess::Color COLORS[2] = {
    chess::Color::WHITE, chess::Color::BLACK
};

std::vector<float> board_to_tensor(const chess::Board& board) {
    std::vector<float> t(TENSOR_SIZE, 0.0f);

    auto fill_plane = [&](int plane) {
        std::fill(t.begin() + plane * 64, t.begin() + (plane + 1) * 64, 1.0f);
    };

    // Piece planes 0-11
    for (int ci = 0; ci < 2; ++ci) {
        for (int ti = 0; ti < 6; ++ti) {
            int  plane = ci * 6 + ti;
            auto bb    = board.pieces(PIECE_TYPES[ti], COLORS[ci]);
            while (bb) {
                int sq = bb.pop();          // clears LSB in-place, returns its index
                t[plane * 64 + sq] = 1.0f;
            }
        }
    }

    // Castling rights planes 12-15
    using Side    = chess::Board::CastlingRights::Side;
    const auto cr = board.castlingRights();
    if (cr.has(chess::Color::WHITE, Side::KING_SIDE))  fill_plane(12);
    if (cr.has(chess::Color::WHITE, Side::QUEEN_SIDE)) fill_plane(13);
    if (cr.has(chess::Color::BLACK, Side::KING_SIDE))  fill_plane(14);
    if (cr.has(chess::Color::BLACK, Side::QUEEN_SIDE)) fill_plane(15);

    // Side to move plane 16
    if (board.sideToMove() == chess::Color::WHITE) fill_plane(16);

    // En-passant plane 17
    chess::Square ep = board.enpassantSq();
    if (ep != chess::Square::NO_SQ)
        t[17 * 64 + ep.index()] = 1.0f;

    return t;
}
