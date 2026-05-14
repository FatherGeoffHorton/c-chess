#pragma once
#include <string>
#include "chess.hpp"

// Initialise Syzygy tablebases from directory path.
// Returns TB_LARGEST (max pieces supported), 0 on failure.
// Safe to call multiple times; re-initialises only if path changes.
unsigned syzygy_init(const std::string& path);

// Probe WDL from White's perspective.
// Returns +1 (White wins), 0 (draw / blessed-loss / cursed-win), -1 (Black wins).
// Returns INT_MIN if the position has too many pieces or the probe fails.
int syzygy_probe_wdl(const chess::Board& board);
