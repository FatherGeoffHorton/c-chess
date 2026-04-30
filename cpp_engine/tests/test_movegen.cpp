#include <cassert>
#include <iostream>
#include "engine/position.hpp"

int main() {
    // Kiwipete — known complex position with many tactics
    Position pos("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    auto moves = pos.legal_moves();
    assert(moves.size() == 48 && "Kiwipete must have 48 legal moves");

    std::cout << "test_movegen PASSED\n";
    return 0;
}
