#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include "engine/position.hpp"
#include "engine/eval.hpp"
#include "engine/search.hpp"
#include "engine/syzygy.hpp"
#include <unordered_map>

namespace py = pybind11;

PYBIND11_MODULE(chess_engine, m) {
    m.doc() = "C++ chess engine bindings (Disservin chess-library + pybind11)";

    py::class_<Position>(m, "Position")
        .def(py::init<>(),               "Start position")
        .def(py::init<const std::string&>(), py::arg("fen"))
        .def("set_fen",     &Position::set_fen,    py::arg("fen"))
        .def("fen",         &Position::fen)
        .def("legal_moves", &Position::legal_moves)
        .def("make_move",   &Position::make_move,  py::arg("uci"))
        .def("unmake_move", &Position::unmake_move)
        .def("is_terminal", &Position::is_terminal)
        .def("result",      &Position::result,
             "1.0=white wins, -1.0=black wins, 0.0=draw, NaN if ongoing")
        .def("to_tensor",   &Position::to_tensor,
             "Returns flat float32 list of length 1152 (18×8×8)")
        .def("is_endgame",  &Position::is_endgame,
             "True when fewer than 9 total pieces remain")
        .def("hash", [](const Position& p) -> uint64_t { return p.board().hash(); },
             "Polyglot-compatible Zobrist hash of the current position")
        .def("evaluate", [](const Position& p) { return evaluate(p.board()); },
             "Static evaluation in centipawns (positive = White advantage)")
        .def("search",
             [](Position& p, int depth, int time_ms) {
                 chess::Board b = p.board();   // copy; search mutates via make/unmake
                 SearchResult r = search(b, depth, time_ms);
                 return py::make_tuple(r.move, r.score, r.depth, r.nodes);
             },
             py::arg("depth") = 4, py::arg("time_ms") = 0,
             "Search to given depth (or time_ms milliseconds if non-zero).\n"
             "Returns (uci_move, score_cp, depth_completed, nodes).\n"
             "score is centipawns from White's perspective.")
        .def("move_to_san",
             [](const Position& p, const std::string& uci) {
                 chess::Board b = p.board();
                 chess::Move  m = chess::uci::uciToMove(b, uci);
                 return chess::uci::moveToSan(b, m);
             },
             py::arg("uci"),
             "Convert a UCI move string to SAN notation (call before making the move).");

    m.def("set_leaf_eval",
          [](py::function fn) {
              set_leaf_eval([fn](const std::vector<float>& t) -> float {
                  return fn(t).cast<float>();
              });
          },
          py::arg("fn"),
          "Register a Python callable as the alpha-beta leaf evaluator.\n"
          "fn(tensor: list[float]) -> float, value in [-1,1] white's perspective.");

    m.def("clear_leaf_eval", &clear_leaf_eval,
          "Remove the registered leaf evaluator and restore the C++ heuristic.");

    // ── Batch GPU leaf evaluation ──────────────────────────────────────────────

    m.def("set_collect_mode", &set_collect_mode, py::arg("enabled"),
          "Enable/disable leaf tensor collection mode.\n"
          "While enabled, each depth-0 node adds (hash, tensor) to an internal\n"
          "buffer instead of (only) calling the leaf evaluator.");

    m.def("get_and_clear_leaf_batch",
          []() -> py::list {
              auto leaves = get_and_clear_leaf_batch();
              py::list result;
              for (auto& [hash, tensor] : leaves)
                  result.append(py::make_tuple(hash, tensor));
              return result;
          },
          "Return collected (hash: int, tensor: list[float]) pairs and clear\n"
          "the internal buffer.  Call after search() in collect mode.");

    m.def("set_eval_cache",
          [](const py::dict& d) {
              std::unordered_map<uint64_t, float> cache;
              cache.reserve(d.size());
              for (auto& item : d)
                  cache[item.first.cast<uint64_t>()] = item.second.cast<float>();
              set_eval_cache(std::move(cache));
          },
          py::arg("cache"),
          "Populate the depth-0 evaluation cache: {hash (int): value (float)}.\n"
          "Values in [-1, 1] from White's perspective.  Cache hits skip qsearch.");

    m.def("clear_eval_cache", &clear_eval_cache,
          "Clear the depth-0 evaluation cache.");

    m.def("clear_tt", &clear_tt,
          "Wipe the transposition table.  Call between pass-1 and pass-2 searches\n"
          "so heuristic TT entries do not cause wrong cut-offs in the cache-backed pass.");

    // ── Syzygy tablebase probing ───────────────────────────────────────────────

    m.def("syzygy_init",
          [](const std::string& path) -> unsigned {
              return syzygy_init(path);
          },
          py::arg("path"),
          "Initialise Syzygy tablebases from directory path.\n"
          "Returns TB_LARGEST (max pieces supported), 0 if path is invalid.");

    m.def("syzygy_probe_wdl",
          [](const Position& pos) -> py::object {
              int r = syzygy_probe_wdl(pos.board());
              if (r < -1 || r > 1) return py::none();
              return py::int_(r);
          },
          py::arg("pos"),
          "Probe WDL for pos.  Returns +1 (White wins), 0 (draw), -1 (Black wins),\n"
          "or None if position is outside the loaded tablebase.");
}
