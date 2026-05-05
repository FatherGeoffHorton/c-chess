#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>
#include "engine/position.hpp"
#include "engine/eval.hpp"
#include "engine/search.hpp"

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
}
