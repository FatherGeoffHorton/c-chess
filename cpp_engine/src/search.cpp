#include "engine/search.hpp"
#include "engine/eval.hpp"

static constexpr int INF        = 2'000'000;
static constexpr int MATE_SCORE = 1'000'000;

// Centipawn values indexed by PieceType ordinal (PAWN=0 … KING=5, NONE=6)
static constexpr int PT_VAL[7] = {100, 320, 330, 500, 900, 20'000, 0};

static int stm_eval(const chess::Board& board) {
    int v = evaluate(board);
    return (board.sideToMove() == chess::Color::WHITE) ? v : -v;
}

// MVV-LVA score for a capture move (higher = search first)
static int mvv_lva(const chess::Move& m, const chess::Board& board) {
    int victim   = PT_VAL[static_cast<int>(board.at<chess::PieceType>(m.to()))];
    int attacker = PT_VAL[static_cast<int>(board.at<chess::PieceType>(m.from()))];
    return victim * 10 - attacker;
}

static void order_moves(chess::Movelist& moves, const chess::Board& board) {
    // Score each move; sort descending
    std::vector<int> scores(moves.size());
    for (int i = 0; i < (int)moves.size(); ++i) {
        const auto& m = moves[i];
        if (board.isCapture(m))
            scores[i] = 10'000 + mvv_lva(m, board);
        else
            scores[i] = 0;
    }
    // Simple insertion sort (move lists are short)
    for (int i = 1; i < (int)moves.size(); ++i) {
        auto  mv  = moves[i];
        int   sc  = scores[i];
        int   j   = i - 1;
        while (j >= 0 && scores[j] < sc) {
            moves[j + 1]  = moves[j];
            scores[j + 1] = scores[j];
            --j;
        }
        moves[j + 1]  = mv;
        scores[j + 1] = sc;
    }
}

// Quiescence search — only examines captures to resolve tactical noise
static int qsearch(chess::Board& board, int alpha, int beta, uint64_t& nodes) {
    ++nodes;

    int stand_pat = stm_eval(board);
    if (stand_pat >= beta) return beta;
    if (stand_pat > alpha) alpha = stand_pat;

    chess::Movelist captures;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(captures, board);
    order_moves(captures, board);

    for (int i = 0; i < (int)captures.size(); ++i) {
        board.makeMove(captures[i]);
        int score = -qsearch(board, -beta, -alpha, nodes);
        board.unmakeMove(captures[i]);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

// Negamax alpha-beta; returns score from the perspective of the side to move
static int negamax(chess::Board& board, int depth, int ply,
                   int alpha, int beta, uint64_t& nodes) {
    ++nodes;

    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);

    if (moves.empty()) {
        // Checkmate or stalemate
        return board.inCheck() ? -(MATE_SCORE - ply) : 0;
    }

    if (depth == 0) return qsearch(board, alpha, beta, nodes);

    order_moves(moves, board);

    for (int i = 0; i < (int)moves.size(); ++i) {
        board.makeMove(moves[i]);
        int score = -negamax(board, depth - 1, ply + 1, -beta, -alpha, nodes);
        board.unmakeMove(moves[i]);
        if (score >= beta) return beta;
        if (score > alpha) alpha = score;
    }
    return alpha;
}

SearchResult search(chess::Board& board, int max_depth) {
    SearchResult result{"", 0, 0, 0};

    // Check for terminal position before we start
    chess::Movelist root_moves;
    chess::movegen::legalmoves(root_moves, board);
    if (root_moves.empty()) return result;

    bool white_to_move = (board.sideToMove() == chess::Color::WHITE);

    // Iterative deepening: complete each depth before going deeper
    for (int d = 1; d <= max_depth; ++d) {
        int   best_score = -INF;
        int   alpha      = -INF;
        int   beta       =  INF;
        chess::Move best_move = root_moves[0];

        // Re-order root moves: put previous best first
        if (d > 1 && result.move.size() > 0) {
            chess::Move prev_best = chess::uci::uciToMove(board, result.move);
            for (int i = 0; i < (int)root_moves.size(); ++i) {
                if (root_moves[i] == prev_best) {
                    // Swap to front
                    chess::Move tmp = root_moves[0];
                    root_moves[0]   = root_moves[i];
                    root_moves[i]   = tmp;
                    break;
                }
            }
        }

        for (int i = 0; i < (int)root_moves.size(); ++i) {
            board.makeMove(root_moves[i]);
            int score = -negamax(board, d - 1, 1, -beta, -alpha, result.nodes);
            board.unmakeMove(root_moves[i]);
            if (score > best_score) {
                best_score = score;
                best_move  = root_moves[i];
            }
            if (score > alpha) alpha = score;
        }

        // Convert to White's perspective
        result.score = white_to_move ? best_score : -best_score;
        result.move  = chess::uci::moveToUci(best_move);
        result.depth = d;
    }

    return result;
}
