import pygame
import chess
import random
import sys
import time

WIDTH = HEIGHT = 640
SQ_SIZE = WIDTH // 8
FPS = 15

LIGHT_COLOR     = (240, 217, 181)
DARK_COLOR      = (181, 136, 99)
HIGHLIGHT_COLOR = (186, 202, 68)

IMAGES = {}

PIECE_VALUES = {
    chess.PAWN:   100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK:   500,
    chess.QUEEN:  900,
    chess.KING:   20000,
}

PST_PAWN = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]

PST_KNIGHT = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

PST_BISHOP = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

PST_ROOK = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

PST_QUEEN = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

PST_KING = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
]

PST_MAP = {
    chess.PAWN:   PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK:   PST_ROOK,
    chess.QUEEN:  PST_QUEEN,
    chess.KING:   PST_KING,
}


def _pst_bonus(piece_type, color, square):
    table = PST_MAP.get(piece_type)
    if table is None:
        return 0
    rank = chess.square_rank(square)
    file = chess.square_file(square)
    idx = (7 - rank) * 8 + file if color == chess.WHITE else rank * 8 + file
    return table[idx]


def evaluate_board(board):
    if board.is_checkmate():
        return -100000 if board.turn == chess.WHITE else 100000
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for piece_type in PIECE_VALUES:
        for sq in board.pieces(piece_type, chess.WHITE):
            score += PIECE_VALUES[piece_type] + _pst_bonus(piece_type, chess.WHITE, sq)
        for sq in board.pieces(piece_type, chess.BLACK):
            score -= PIECE_VALUES[piece_type] + _pst_bonus(piece_type, chess.BLACK, sq)
    return score


def minimax(board, depth, alpha, beta, maximizing_player):
    if depth == 0 or board.is_game_over():
        return evaluate_board(board)

    moves = sorted(board.legal_moves, key=lambda m: board.is_capture(m), reverse=True)

    if maximizing_player:
        best = float('-inf')
        for move in moves:
            board.push(move)
            best = max(best, minimax(board, depth - 1, alpha, beta, False))
            board.pop()
            alpha = max(alpha, best)
            if beta <= alpha:
                break
        return best
    else:
        best = float('inf')
        for move in moves:
            board.push(move)
            best = min(best, minimax(board, depth - 1, alpha, beta, True))
            board.pop()
            beta = min(beta, best)
            if beta <= alpha:
                break
        return best


def get_best_move(board, depth):
    best_move = None

    if board.turn == chess.WHITE:
        best_score = float('-inf')
        for move in board.legal_moves:
            board.push(move)
            score = minimax(board, depth - 1, float('-inf'), float('inf'), False)
            board.pop()
            if score > best_score:
                best_score = score
                best_move = move
    else:
        best_score = float('inf')
        for move in board.legal_moves:
            board.push(move)
            score = minimax(board, depth - 1, float('-inf'), float('inf'), True)
            board.pop()
            if score < best_score:
                best_score = score
                best_move = move

    return best_move


def load_images():
    pieces = {
        "P": "white-pawn.png",   "N": "white-knight.png",
        "B": "white-bishop.png", "R": "white-rook.png",
        "Q": "white-queen.png",  "K": "white-king.png",
        "p": "black-pawn.png",   "n": "black-knight.png",
        "b": "black-bishop.png", "r": "black-rook.png",
        "q": "black-queen.png",  "k": "black-king.png",
    }
    for symbol, filename in pieces.items():
        path = "images/" + filename
        try:
            image = pygame.image.load(path)
        except pygame.error as e:
            print(f"Could not load image: {path}")
            raise e
        IMAGES[symbol] = pygame.transform.scale(image, (SQ_SIZE, SQ_SIZE))


def draw_board(screen, flip_board, selected_sq):
    for rank in range(8):
        for file in range(8):
            draw_file = file if not flip_board else 7 - file
            draw_rank = rank if not flip_board else 7 - rank

            x = draw_file * SQ_SIZE
            y = (7 - draw_rank) * SQ_SIZE

            color = LIGHT_COLOR if (file + rank) % 2 == 0 else DARK_COLOR
            rect = pygame.Rect(x, y, SQ_SIZE, SQ_SIZE)
            pygame.draw.rect(screen, color, rect)

            if selected_sq is not None:
                sel_file = chess.square_file(selected_sq)
                sel_rank = chess.square_rank(selected_sq)
                if flip_board:
                    sel_file = 7 - sel_file
                    sel_rank = 7 - sel_rank
                if sel_file == file and sel_rank == rank:
                    pygame.draw.rect(screen, HIGHLIGHT_COLOR, rect, 4)


def draw_pieces(screen, board, flip_board):
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            file = chess.square_file(square)
            rank = chess.square_rank(square)
            if flip_board:
                file = 7 - file
                rank = 7 - rank
            x = file * SQ_SIZE
            y = (7 - rank) * SQ_SIZE
            screen.blit(IMAGES[piece.symbol()], pygame.Rect(x, y, SQ_SIZE, SQ_SIZE))


def get_square_from_mouse(pos, flip_board):
    x, y = pos
    file = x // SQ_SIZE
    rank = 7 - (y // SQ_SIZE)
    if flip_board:
        file = 7 - file
        rank = 7 - rank
    return chess.square(file, rank)


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Chess Game: Human vs. Alpha-Beta AI")
    clock = pygame.time.Clock()
    load_images()

    board = chess.Board()

    player_color = input("Choose your color (white/black): ").strip().lower()
    if player_color not in ['white', 'black']:
        print("Invalid choice. Defaulting to white.")
        player_color = 'white'

    human_is_white = (player_color == 'white')
    flip_board = not human_is_white

    selected_sq = None

    running = True
    while running:
        human_turn = (
            (board.turn == chess.WHITE and human_is_white) or
            (board.turn == chess.BLACK and not human_is_white)
        )

        if human_turn:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    pos = pygame.mouse.get_pos()
                    sq = get_square_from_mouse(pos, flip_board)

                    if selected_sq is None:
                        piece = board.piece_at(sq)
                        if piece and (
                            (piece.color == chess.WHITE and human_is_white) or
                            (piece.color == chess.BLACK and not human_is_white)
                        ):
                            selected_sq = sq
                    else:
                        piece = board.piece_at(selected_sq)
                        promotion = None
                        if piece and piece.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7):
                            promotion = chess.QUEEN
                        move = chess.Move(selected_sq, sq, promotion=promotion)
                        if move in board.legal_moves:
                            board.push(move)
                        else:
                            print("Illegal move, try again.")
                        selected_sq = None
        else:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    pygame.quit()
                    sys.exit()
            time.sleep(0.5)
            ai_move = get_best_move(board, 3)
            board.push(ai_move)
            print("AI played:", ai_move.uci())

        draw_board(screen, flip_board, selected_sq)
        draw_pieces(screen, board, flip_board)
        pygame.display.flip()

        if board.is_game_over():
            print("Game over. Result:", board.result())
            time.sleep(3)
            running = False

        clock.tick(FPS)


if __name__ == "__main__":
    main()
