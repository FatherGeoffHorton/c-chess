#include <cassert>
#include <iostream>
#include "engine/position.hpp"

int main() {
    Position pos;
    auto t = pos.to_tensor();
    assert(t.size() == 1152);

    // White pawns on rank 2 (squares 8-15) → plane 0
    for (int sq = 8; sq < 16; ++sq)
        assert(t[0 * 64 + sq] == 1.0f && "White pawn plane mismatch");

    // White rooks on a1(0) and h1(7) → plane 3
    assert(t[3 * 64 + 0] == 1.0f);
    assert(t[3 * 64 + 7] == 1.0f);

    // Plane 16 (side to move) should be all 1s at start (white to move)
    for (int sq = 0; sq < 64; ++sq)
        assert(t[16 * 64 + sq] == 1.0f);

    std::cout << "test_features PASSED\n";
    return 0;
}
