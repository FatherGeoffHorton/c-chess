#include "engine/search.hpp"
#include "engine/eval.hpp"
#include "engine/features.hpp"
#include "engine/syzygy.hpp"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <vector>

static constexpr int INF        = 2'000'000;
static constexpr int MATE_SCORE = 1'000'000;
static constexpr int TB_SCORE   =   900'000;   // below MATE, above any normal eval
static constexpr int MAX_PLY    = 64;
static constexpr int ASP_DELTA  = 25;

// ── ML leaf evaluator (Python callback) ───────────────────────────────────────

static std::function<float(const std::vector<float>&)> g_leaf_eval;
static int g_asp_delta = ASP_DELTA;

void set_leaf_eval(std::function<float(const std::vector<float>&)> fn) {
    g_leaf_eval = std::move(fn);
    g_asp_delta = 150;   // ML scores swing wider between depths than the heuristic
}
void clear_leaf_eval() {
    g_leaf_eval = {};
    g_asp_delta = ASP_DELTA;
}

// ── Batch GPU leaf evaluation ──────────────────────────────────────────────────

static bool g_collect_mode = false;
static std::vector<std::pair<uint64_t, std::vector<float>>> g_leaf_batch;
static std::unordered_map<uint64_t, float> g_eval_cache;

void set_collect_mode(bool enabled) {
    g_collect_mode = enabled;
}

std::vector<std::pair<uint64_t, std::vector<float>>> get_and_clear_leaf_batch() {
    std::vector<std::pair<uint64_t, std::vector<float>>> out;
    out.swap(g_leaf_batch);
    return out;
}

void set_eval_cache(std::unordered_map<uint64_t, float> cache) {
    g_eval_cache = std::move(cache);
}

void clear_eval_cache() {
    g_eval_cache.clear();
}

// ── Transposition table ───────────────────────────────────────────────────────

static constexpr uint8_t  BOUND_UPPER = 0;
static constexpr uint8_t  BOUND_LOWER = 1;
static constexpr uint8_t  BOUND_EXACT = 2;

static constexpr uint64_t TT_SIZE = 1u << 20;
static constexpr uint64_t TT_MASK = TT_SIZE - 1;

struct TTEntry {
    uint64_t hash  = 0;
    uint16_t move  = 0;
    int8_t   depth = -1;
    uint8_t  bound = 0;
    int32_t  score = 0;
};
static_assert(sizeof(TTEntry) == 16);

static TTEntry tt[TT_SIZE];

void clear_tt() {
    std::memset(tt, 0, sizeof(tt));
}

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

// ── Search context ────────────────────────────────────────────────────────────

using Clock = std::chrono::steady_clock;

struct SearchCtx {
    uint64_t          nodes    = 0;
    bool              abort    = false;
    Clock::time_point deadline = Clock::time_point::max();
    chess::Move       killers[MAX_PLY][2] = {};
    int               history[64][64]     = {};
};

// ── Helpers ───────────────────────────────────────────────────────────────────

static constexpr int PT_VAL[7] = {100, 320, 330, 500, 900, 20'000, 0};

static int mvv_lva(const chess::Move& m, const chess::Board& board) {
    int victim   = PT_VAL[static_cast<int>(board.at<chess::PieceType>(m.to()))];
    int attacker = PT_VAL[static_cast<int>(board.at<chess::PieceType>(m.from()))];
    return victim * 10 - attacker;
}

static int stm_eval(const chess::Board& board) {
    if (g_leaf_eval) {
        std::vector<float> tensor = board_to_tensor(board);
        float raw    = g_leaf_eval(tensor);
        float stm    = (board.sideToMove() == chess::Color::WHITE) ? raw : -raw;
        stm = std::max(-0.9999f, std::min(0.9999f, stm));
        return static_cast<int>(std::atanh(stm) * 600.0f);
    }
    int v = evaluate(board);
    return (board.sideToMove() == chess::Color::WHITE) ? v : -v;
}

// True when the side to move has at least one non-pawn, non-king piece.
// Used to guard NMP against zugzwang-prone king-and-pawn endings.
static bool has_non_pawn_material(const chess::Board& board) {
    chess::Color stm = board.sideToMove();
    return (board.pieces(chess::PieceType::KNIGHT, stm)
          | board.pieces(chess::PieceType::BISHOP, stm)
          | board.pieces(chess::PieceType::ROOK,   stm)
          | board.pieces(chess::PieceType::QUEEN,  stm)).count() > 0;
}

// ── Move ordering ─────────────────────────────────────────────────────────────
//
// Priority (descending):
//   TT move      20 000
//   captures     10 000 + MVV-LVA
//   killer 0      9 000
//   killer 1      8 500
//   quiet check   8 000 + history
//   other quiet            history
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

static int qsearch(chess::Board& board, int alpha, int beta, SearchCtx& ctx) {
    ++ctx.nodes;
    if ((ctx.nodes & 1023) == 0 && Clock::now() >= ctx.deadline)
        ctx.abort = true;
    if (ctx.abort) return 0;

    int stand_pat = stm_eval(board);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    chess::Movelist captures;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(captures, board);
    order_moves(captures, board, nullptr, chess::Move(0), nullptr);

    for (int i = 0; i < (int)captures.size(); ++i) {
        board.makeMove(captures[i]);
        int score = -qsearch(board, -beta, -alpha, ctx);
        board.unmakeMove(captures[i]);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

// ── Negamax alpha-beta ────────────────────────────────────────────────────────

static constexpr int NMP_MIN_DEPTH = 3;
static constexpr int LMR_MIN_DEPTH = 3;
static constexpr int LMR_MIN_INDEX = 3;   // start reducing from the 4th move (0-indexed)

static int negamax(chess::Board& board, int depth, int ply,
                   int alpha, int beta, SearchCtx& ctx,
                   bool last_was_null = false) {
    ++ctx.nodes;
    if ((ctx.nodes & 1023) == 0 && Clock::now() >= ctx.deadline)
        ctx.abort = true;
    if (ctx.abort) return 0;

    const int orig_alpha = alpha;

    // TT lookup
    const uint64_t hash = board.hash();
    TTEntry&       tte  = tt[hash & TT_MASK];
    chess::Move    tt_move(0);

    if (tte.hash == hash) {
        tt_move = chess::Move(tte.move);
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

    // Syzygy WDL probe: exact result for positions within tablebase range.
    // wdl is White-perspective (+1 win / 0 draw / -1 loss); convert to STM.
    // Depth adjustment (TB_SCORE - ply) makes the engine prefer faster wins
    // and slower losses when multiple TB paths exist.
    {
        int wdl = syzygy_probe_wdl(board);
        if (wdl != INT_MIN) {
            bool wtm = (board.sideToMove() == chess::Color::WHITE);
            int  stm = wtm ? wdl : -wdl;
            return stm * (TB_SCORE - ply);
        }
    }

    if (depth == 0) {
        if (g_collect_mode) {
            // Pass 1: record this leaf for the upcoming GPU batch eval.
            // Fall through to qsearch so the C++ heuristic value is returned
            // for move ordering / aspiration in this pass.
            g_leaf_batch.emplace_back(board.hash(), board_to_tensor(board));
        } else if (!g_eval_cache.empty()) {
            // Pass 2: if the GPU batch already evaluated this position, use
            // that value and skip qsearch entirely.
            auto it = g_eval_cache.find(board.hash());
            if (it != g_eval_cache.end()) {
                float raw = it->second;
                float stm = (board.sideToMove() == chess::Color::WHITE) ? raw : -raw;
                stm = std::max(-0.9999f, std::min(0.9999f, stm));
                return static_cast<int>(std::atanh(stm) * 600.0f);
            }
        }
        return qsearch(board, alpha, beta, ctx);
    }

    const bool in_check = board.inCheck();

    // ── Null move pruning ─────────────────────────────────────────────────────
    // Guards: not after a null move, minimum depth, not in check,
    //         not near mate, side has non-pawn material (no zugzwang),
    //         static eval already at least as good as beta (position is strong).
    if (!last_was_null
        && depth >= NMP_MIN_DEPTH
        && !in_check
        && beta < MATE_SCORE - MAX_PLY
        && has_non_pawn_material(board)
        && stm_eval(board) >= beta) {

        const int R = (depth > 6) ? 3 : 2;
        board.makeNullMove();
        int null_score = -negamax(board, depth - 1 - R, ply + 1,
                                  -beta, -beta + 1, ctx, /*last_was_null=*/true);
        board.unmakeNullMove();

        if (ctx.abort) return 0;

        if (null_score >= beta) {
            // Avoid returning a false mate claim from a null search.
            if (null_score >= MATE_SCORE - MAX_PLY) null_score = beta;
            return null_score;
        }
    }

    order_moves(moves, board, ctx.killers[ply], tt_move, ctx.history);

    chess::Move best_move  = moves[0];
    int         best_score = -INF;

    for (int i = 0; i < (int)moves.size(); ++i) {
        const bool is_capture = board.isCapture(moves[i]);
        const bool is_killer  = (moves[i] == ctx.killers[ply][0] ||
                                 moves[i] == ctx.killers[ply][1]);

        board.makeMove(moves[i]);

        int score;

        if (i == 0) {
            // PV move: full window, full depth.
            score = -negamax(board, depth - 1, ply + 1, -beta, -alpha, ctx);
        } else {
            // ── Late move reductions ──────────────────────────────────────────
            // Reduce quiet non-killer moves ordered late in the list.
            // The reduced search uses a null window; if it exceeds alpha we
            // re-search at full depth (still null window first via PVS below).
            int search_depth = depth - 1;
            bool reduced = false;

            if (i >= LMR_MIN_INDEX
                && depth >= LMR_MIN_DEPTH
                && !is_capture
                && !is_killer
                && !in_check) {
                int R = 1 + (depth >= 6 && i >= 6 ? 1 : 0);
                search_depth -= R;
                reduced = true;
            }

            // ── PVS null-window probe ─────────────────────────────────────────
            score = -negamax(board, search_depth, ply + 1, -alpha - 1, -alpha, ctx);

            // LMR failed high: re-search at full depth with null window.
            if (!ctx.abort && reduced && score > alpha)
                score = -negamax(board, depth - 1, ply + 1, -alpha - 1, -alpha, ctx);

            // PVS fail: score is better than alpha; full-window re-search.
            if (!ctx.abort && score > alpha && score < beta)
                score = -negamax(board, depth - 1, ply + 1, -beta, -alpha, ctx);
        }

        board.unmakeMove(moves[i]);

        if (ctx.abort) return 0;

        if (score > best_score) {
            best_score = score;
            best_move  = moves[i];
        }
        if (score > alpha) alpha = score;
        if (score >= beta) {
            if (!is_capture) {
                if (moves[i] != ctx.killers[ply][0]) {
                    ctx.killers[ply][1] = ctx.killers[ply][0];
                    ctx.killers[ply][0] = moves[i];
                }
                ctx.history[moves[i].from().index()][moves[i].to().index()] += depth * depth;
            }
            break;
        }
    }

    if (!ctx.abort && (tte.hash != hash || depth >= (int)tte.depth)) {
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

// ── Root search (one depth iteration) ────────────────────────────────────────

struct RootResult { int score; chess::Move move; };

// PVS at the root: first move gets full window; subsequent moves get a null-window
// probe and only earn a full re-search if they beat alpha.
static RootResult search_root(chess::Board& board,
                               chess::Movelist& root_moves,
                               int depth, int alpha, int beta,
                               SearchCtx& ctx) {
    int         best_score = -INF;
    chess::Move best_move  = root_moves[0];

    for (int i = 0; i < (int)root_moves.size(); ++i) {
        board.makeMove(root_moves[i]);

        int score;
        if (i == 0) {
            score = -negamax(board, depth - 1, 1, -beta, -alpha, ctx);
        } else {
            score = -negamax(board, depth - 1, 1, -alpha - 1, -alpha, ctx);
            if (!ctx.abort && score > alpha && score < beta)
                score = -negamax(board, depth - 1, 1, -beta, -alpha, ctx);
        }

        board.unmakeMove(root_moves[i]);

        if (ctx.abort) return {best_score, best_move};

        if (score > best_score) {
            best_score = score;
            best_move  = root_moves[i];
        }
        if (score > alpha) alpha = score;
    }
    return {best_score, best_move};
}

// ── Public search entry point ─────────────────────────────────────────────────

SearchResult search(chess::Board& board, int max_depth, int time_ms) {
    SearchResult result{"", 0, 0, 0};

    chess::Movelist root_moves;
    chess::movegen::legalmoves(root_moves, board);
    if (root_moves.empty()) return result;

    const bool white_to_move = (board.sideToMove() == chess::Color::WHITE);
    const int  depth_limit   = (max_depth > 0) ? max_depth : MAX_PLY;

    SearchCtx ctx;
    if (time_ms > 0)
        ctx.deadline = Clock::now() + std::chrono::milliseconds(time_ms);

    int prev_score = 0;

    for (int d = 1; d <= depth_limit && !ctx.abort; ++d) {

        int delta  = g_asp_delta;
        int asp_lo = (d >= 3) ? prev_score - delta : -INF;
        int asp_hi = (d >= 3) ? prev_score + delta :  INF;

        RootResult iter{prev_score, root_moves[0]};

        for (;;) {
            iter = search_root(board, root_moves, d, asp_lo, asp_hi, ctx);
            if (ctx.abort) break;

            if (iter.score <= asp_lo) {
                asp_hi = (asp_lo + asp_hi + 1) / 2;
                asp_lo = std::max(iter.score - delta, -INF);
                delta  = std::min(delta * 2, INF / 2);
            } else if (iter.score >= asp_hi) {
                asp_hi = std::min(iter.score + delta, INF);
                delta  = std::min(delta * 2, INF / 2);
            } else {
                break;
            }
        }

        if (ctx.abort) break;

        result.score = white_to_move ? iter.score : -iter.score;
        result.move  = chess::uci::moveToUci(iter.move);
        result.depth = d;
        result.nodes = ctx.nodes;
        prev_score   = iter.score;

        for (int i = 0; i < (int)root_moves.size(); ++i) {
            if (root_moves[i] == iter.move) {
                std::swap(root_moves[0], root_moves[i]);
                break;
            }
        }

        if (std::abs(iter.score) >= MATE_SCORE - MAX_PLY) break;
    }

    return result;
}
