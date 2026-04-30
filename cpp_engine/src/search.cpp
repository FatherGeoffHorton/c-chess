#include "engine/search.hpp"
#include "engine/eval.hpp"
#include <algorithm>
#include <cstring>

static constexpr int      INF        = 2'000'000;
static constexpr int      MATE_SCORE = 1'000'000;
static constexpr int      MAX_PLY    = 64;

// ── Transposition table ───────────────────────────────────────────────────────

static constexpr uint8_t  BOUND_UPPER = 0;   // all moves failed low  (score ≤ alpha)
static constexpr uint8_t  BOUND_LOWER = 1;   // a move failed high    (score ≥ beta)
static constexpr uint8_t  BOUND_EXACT = 2;   // score is exact

static constexpr uint64_t TT_SIZE = 1u << 20;   // 1 M entries ≈ 20 MB
static constexpr uint64_t TT_MASK = TT_SIZE - 1;

struct TTEntry {
    uint64_t hash  = 0;
    uint16_t move  = 0;      // raw chess::Move bits; reconstruct with chess::Move(move)
    int8_t   depth = -1;
    uint8_t  bound = 0;
    int32_t  score = 0;
};
static_assert(sizeof(TTEntry) == 16);

static TTEntry tt[TT_SIZE];

// Mate scores are expressed as distance from the *current node*.
// Normalise them before storing so a mate-in-3 found at ply 2 and
// retrieved at ply 4 still reads as mate-in-3, not mate-in-1.
static int score_to_tt(int score, int ply) {
    if (score >  MATE_SCORE - MAX_PLY) return score + ply;
    if (score < -(MATE_SCORE - MAX_PLY)) return score - ply;
    return score;
}
static int score_from_tt(int score, int ply) {
    if (score >  MATE_SCORE - MAX_PLY) return score - ply;
    if (score < -(MATE_SCORE - MAX_PLY)) return score + ply;
    return score;
}

// ── Move ordering ─────────────────────────────────────────────────────────────

static constexpr int PT_VAL[7] = {100, 320, 330, 500, 900, 20'000, 0};

static int mvv_lva(const chess::Move& m, const chess::Board& board) {
    int victim   = PT_VAL[static_cast<int>(board.at<chess::PieceType>(m.to()))];
    int attacker = PT_VAL[static_cast<int>(board.at<chess::PieceType>(m.from()))];
    return victim * 10 - attacker;
}

static int stm_eval(const chess::Board& board) {
    int v = evaluate(board);
    return (board.sideToMove() == chess::Color::WHITE) ? v : -v;
}

// Priority (descending):
//   TT move      20 000
//   captures     10 000 + MVV-LVA
//   killer 0      9 000
//   killer 1      8 500
//   quiet check   8 000 + history
//   other quiet            history   (0 … large)
//
// killers/history may be nullptr (qsearch passes both as nullptr).
static void order_moves(chess::Movelist& moves, chess::Board& board,
                        const chess::Move* killers,
                        chess::Move tt_move,
                        const int (*history)[64]) {
    std::vector<int> scores(moves.size());
    for (int i = 0; i < (int)moves.size(); ++i) {
        const auto& m = moves[i];
        if (m == tt_move) {
            scores[i] = 20'000;
        } else if (board.isCapture(m)) {
            scores[i] = 10'000 + mvv_lva(m, board);
        } else if (killers && m == killers[0]) {
            scores[i] = 9'000;
        } else if (killers && m == killers[1]) {
            scores[i] = 8'500;
        } else {
            int h = history ? history[m.from().index()][m.to().index()] : 0;
            board.makeMove(m);
            scores[i] = (board.inCheck() ? 8'000 : 0) + h;
            board.unmakeMove(m);
        }
    }
    for (int i = 1; i < (int)moves.size(); ++i) {
        auto mv = moves[i];
        int  sc = scores[i];
        int  j  = i - 1;
        while (j >= 0 && scores[j] < sc) {
            moves[j + 1]  = moves[j];
            scores[j + 1] = scores[j];
            --j;
        }
        moves[j + 1]  = mv;
        scores[j + 1] = sc;
    }
}

// ── Quiescence search ─────────────────────────────────────────────────────────

static int qsearch(chess::Board& board, int alpha, int beta, uint64_t& nodes) {
    ++nodes;

    int stand_pat = stm_eval(board);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    chess::Movelist captures;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(captures, board);
    order_moves(captures, board, nullptr, chess::Move(0), nullptr);

    for (int i = 0; i < (int)captures.size(); ++i) {
        board.makeMove(captures[i]);
        int score = -qsearch(board, -beta, -alpha, nodes);
        board.unmakeMove(captures[i]);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

// ── Negamax alpha-beta ────────────────────────────────────────────────────────

static int negamax(chess::Board& board, int depth, int ply,
                   int alpha, int beta, uint64_t& nodes,
                   chess::Move killers[MAX_PLY][2],
                   int history[64][64]) {
    ++nodes;

    const int orig_alpha = alpha;

    // TT lookup
    const uint64_t hash = board.hash();
    TTEntry&       tte  = tt[hash & TT_MASK];
    chess::Move    tt_move(0);

    if (tte.hash == hash) {
        tt_move = chess::Move(tte.move);             // use for ordering regardless of depth
        if (tte.depth >= depth) {
            int tt_score = score_from_tt(tte.score, ply);
            if      (tte.bound == BOUND_EXACT) return tt_score;
            else if (tte.bound == BOUND_LOWER) alpha = std::max(alpha, tt_score);
            else if (tte.bound == BOUND_UPPER) beta  = std::min(beta,  tt_score);
            if (alpha >= beta) return tt_score;
        }
    }

    // Terminal / leaf
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);

    if (moves.empty())
        return board.inCheck() ? -(MATE_SCORE - ply) : 0;

    if (depth == 0) return qsearch(board, alpha, beta, nodes);

    order_moves(moves, board, killers[ply], tt_move, history);

    chess::Move best_move  = moves[0];
    int         best_score = -INF;

    for (int i = 0; i < (int)moves.size(); ++i) {
        board.makeMove(moves[i]);
        int score = -negamax(board, depth - 1, ply + 1, -beta, -alpha, nodes, killers, history);
        board.unmakeMove(moves[i]);

        if (score > best_score) {
            best_score = score;
            best_move  = moves[i];
        }
        if (score > alpha) alpha = score;
        if (score >= beta) {
            if (!board.isCapture(moves[i])) {
                if (moves[i] != killers[ply][0]) {
                    killers[ply][1] = killers[ply][0];
                    killers[ply][0] = moves[i];
                }
                history[moves[i].from().index()][moves[i].to().index()] += depth * depth;
            }
            break;
        }
    }

    // Store in TT — depth-preferred replacement
    if (tte.hash != hash || depth >= (int)tte.depth) {
        const uint8_t bound = (best_score <= orig_alpha) ? BOUND_UPPER :
                              (best_score >= beta)        ? BOUND_LOWER :
                                                            BOUND_EXACT;
        tte.hash  = hash;
        tte.move  = best_move.move();
        tte.score = score_to_tt(best_score, ply);
        tte.depth = static_cast<int8_t>(depth);
        tte.bound = bound;
    }

    return best_score;
}

// ── Root search ───────────────────────────────────────────────────────────────

SearchResult search(chess::Board& board, int max_depth) {
    SearchResult result{"", 0, 0, 0};

    chess::Movelist root_moves;
    chess::movegen::legalmoves(root_moves, board);
    if (root_moves.empty()) return result;

    const bool white_to_move = (board.sideToMove() == chess::Color::WHITE);

    chess::Move killers[MAX_PLY][2] = {};
    int         history[64][64]     = {};

    for (int d = 1; d <= max_depth; ++d) {
        int   best_score = -INF;
        int   alpha      = -INF;
        int   beta       =  INF;
        chess::Move best_move = root_moves[0];

        // Previous iteration's best move goes first at the root.
        if (d > 1 && !result.move.empty()) {
            chess::Move prev_best = chess::uci::uciToMove(board, result.move);
            for (int i = 0; i < (int)root_moves.size(); ++i) {
                if (root_moves[i] == prev_best) {
                    std::swap(root_moves[0], root_moves[i]);
                    break;
                }
            }
        }

        for (int i = 0; i < (int)root_moves.size(); ++i) {
            board.makeMove(root_moves[i]);
            int score = -negamax(board, d - 1, 1, -beta, -alpha, result.nodes, killers, history);
            board.unmakeMove(root_moves[i]);
            if (score > best_score) {
                best_score = score;
                best_move  = root_moves[i];
            }
            if (score > alpha) alpha = score;
        }

        result.score = white_to_move ? best_score : -best_score;
        result.move  = chess::uci::moveToUci(best_move);
        result.depth = d;
    }

    return result;
}
