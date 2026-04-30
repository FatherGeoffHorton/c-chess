#include <cassert>
#include <iostream>
#include "engine/position.hpp"

int main() {
    Position pos;

    auto moves = pos.legal_moves();
    assert(moves.size() == 20 && "Start position must have 20 legal moves");

    pos.make_move("e2e4");
    pos.make_move("e7e5");
    assert(!pos.is_terminal());

    pos.unmake_move();
    pos.unmake_move();
    assert(pos.legal_moves().size() == 20);

    auto t = pos.to_tensor();
    assert(t.size() == 1152);
    assert(!pos.is_endgame());

    std::cout << "test_position PASSED\n";
    return 0;
}
