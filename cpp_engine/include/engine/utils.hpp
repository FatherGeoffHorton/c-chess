#pragma once
#include <cstdint>
#include <bit>

// Portable least-significant-bit index for raw uint64_t bitboards.
inline int lsb_index(uint64_t bb) {
    return std::countr_zero(bb);   // C++20, works on GCC/Clang/MSVC
}
