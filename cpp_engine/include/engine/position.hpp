#pragma once
#include <limits>
#include <string>
#include <vector>
#include "chess.hpp"

class Position {
public:
    Position();
    explicit Position(const std::string& fen);

    void        set_fen(const std::string& fen);
    std::string fen() const;

    std::vector<std::string> legal_moves() const;
    void make_move(const std::string& uci);
    void unmake_move();

    bool  is_terminal() const;
    // 1.0 = white wins, -1.0 = black wins, 0.0 = draw, NaN if not terminal
    float result() const;

    std::vector<float> to_tensor() const;

    // True when fewer than 9 total pieces remain (endgame network boundary)
    bool is_endgame() const;

    const chess::Board& board() const { return board_; }

private:
    chess::Board              board_;
    std::vector<chess::Move>  move_stack_;
};
