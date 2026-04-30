#include "engine/position.hpp"
#include "engine/features.hpp"
#include <limits>

static const char* STARTPOS_FEN =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static const chess::PieceType ALL_TYPES[6] = {
    chess::PieceType::PAWN,   chess::PieceType::KNIGHT,
    chess::PieceType::BISHOP, chess::PieceType::ROOK,
    chess::PieceType::QUEEN,  chess::PieceType::KING
};

// ── Construction ──────────────────────────────────────────────────────────────

Position::Position() {
    board_.setFen(STARTPOS_FEN);
}

Position::Position(const std::string& fen) {
    board_.setFen(fen);
}

// ── Queries ───────────────────────────────────────────────────────────────────

void Position::set_fen(const std::string& fen) {
    board_.setFen(fen);
    move_stack_.clear();
}

std::string Position::fen() const {
    return board_.getFen();
}

std::vector<std::string> Position::legal_moves() const {
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board_);
    std::vector<std::string> result;
    result.reserve(moves.size());
    for (const auto& m : moves)
        result.push_back(chess::uci::moveToUci(m));
    return result;
}

bool Position::is_terminal() const {
    auto [reason, result] = board_.isGameOver();
    return reason != chess::GameResultReason::NONE;
}

float Position::result() const {
    auto [reason, res] = board_.isGameOver();
    // LOSE means the side to move has been checkmated — they lose
    if (res == chess::GameResult::LOSE)
        return (board_.sideToMove() == chess::Color::WHITE) ? -1.0f : 1.0f;
    if (res == chess::GameResult::DRAW)
        return 0.0f;
    return std::numeric_limits<float>::quiet_NaN();
}

bool Position::is_endgame() const {
    int total = 0;
    for (const auto& pt : ALL_TYPES) {
        total += board_.pieces(pt, chess::Color::WHITE).count();
        total += board_.pieces(pt, chess::Color::BLACK).count();
    }
    return total < 9;
}

std::vector<float> Position::to_tensor() const {
    return board_to_tensor(board_);
}

// ── Moves ─────────────────────────────────────────────────────────────────────

void Position::make_move(const std::string& uci) {
    chess::Move m = chess::uci::uciToMove(board_, uci);
    move_stack_.push_back(m);
    board_.makeMove(m);
}

void Position::unmake_move() {
    if (!move_stack_.empty()) {
        board_.unmakeMove(move_stack_.back());
        move_stack_.pop_back();
    }
}
