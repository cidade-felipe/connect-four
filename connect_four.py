"""
Connect Four — Minimax com Alpha-Beta Pruning
=============================================
Jogador (vermelho) vs IA (amarelo).
Conecte 4 peças em linha antes da IA!

Algoritmo: Minimax com Alpha-Beta Pruning
    - Profundidade: 5 (ajustável via DEPTH)
    - Avaliação heurística por janelas de 4 células
    - Bônus para controle do centro do tabuleiro
"""

import sys
import math
import numpy as np
import pygame

# ─────────────────────────────────────────
#  CONSTANTES DO JOGO
# ─────────────────────────────────────────

ROWS = 6          # linhas do tabuleiro
COLS = 7          # colunas do tabuleiro
DEPTH = 5         # profundidade do Minimax (maior = mais difícil e lento)

PLAYER = 1        # peça do jogador humano
AI = 2            # peça da IA
EMPTY = 0

WINDOW = 4        # tamanho da janela de avaliação (Connect FOUR)

# ─────────────────────────────────────────
#  CONSTANTES VISUAIS
# ─────────────────────────────────────────

CELL_SIZE   = 100
RADIUS      = CELL_SIZE // 2 - 8
HEADER_H    = CELL_SIZE          # área no topo onde a peça flutua antes de cair
WIDTH       = COLS * CELL_SIZE
HEIGHT      = (ROWS + 1) * CELL_SIZE  # +1 para o header

# Paleta de cores (R, G, B)
C_BG        = (15,  20,  40)    # fundo geral — azul muito escuro
C_BOARD     = (20,  60, 130)    # cor do tabuleiro
C_BOARD_2   = (15,  45, 100)    # borda interna dos slots
C_EMPTY     = (10,  15,  30)    # slot vazio
C_PLAYER    = (230,  60,  60)   # vermelho vibrante
C_PLAYER_S  = (160,  30,  30)   # sombra do jogador
C_AI        = (250, 200,  40)   # amarelo dourado
C_AI_S      = (180, 130,  10)   # sombra da IA
C_TEXT      = (220, 230, 255)   # texto principal
C_WIN_BG    = (10,  10,  20)    # fundo da tela de vitória
C_TIE       = (150, 150, 200)   # empate

FPS = 60


# ─────────────────────────────────────────
#  LÓGICA DO TABULEIRO
# ─────────────────────────────────────────

def create_board():
    """Cria o tabuleiro vazio como matriz numpy (6x7 de zeros)."""
    return np.zeros((ROWS, COLS), dtype=int)


def drop_piece(board, row, col, piece):
    """Coloca uma peça na posição (row, col) do tabuleiro."""
    board[row][col] = piece


def is_valid_location(board, col):
    """Verifica se a coluna tem pelo menos uma célula vazia (linha topo)."""
    return board[0][col] == EMPTY


def get_next_open_row(board, col):
    """Retorna a linha mais baixa disponível em uma coluna (gravidade!)."""
    for row in range(ROWS - 1, -1, -1):
        if board[row][col] == EMPTY:
            return row
    return None


def get_valid_columns(board):
    """Retorna lista de colunas onde ainda é possível jogar."""
    return [col for col in range(COLS) if is_valid_location(board, col)]


def is_terminal_node(board):
    """Tabuleiro terminal = alguém venceu ou não há jogadas possíveis."""
    return (winning_move(board, PLAYER) or
            winning_move(board, AI) or
            len(get_valid_columns(board)) == 0)


def winning_move(board, piece):
    """
    Verifica se 'piece' tem 4 em linha em qualquer direção:
    horizontal, vertical ou qualquer uma das duas diagonais.
    """
    # Horizontal
    for r in range(ROWS):
        for c in range(COLS - 3):
            if all(board[r][c + i] == piece for i in range(4)):
                return True

    # Vertical
    for r in range(ROWS - 3):
        for c in range(COLS):
            if all(board[r + i][c] == piece for i in range(4)):
                return True

    # Diagonal ↗
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            if all(board[r + i][c + i] == piece for i in range(4)):
                return True

    # Diagonal ↘ (\ invertido)
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            if all(board[r - i][c + i] == piece for i in range(4)):
                return True

    return False


# ─────────────────────────────────────────
#  HEURÍSTICA (função de avaliação)
# ─────────────────────────────────────────

def score_window(window, piece):
    """
    Pontua uma janela de 4 células do ponto de vista de 'piece'.

    Lógica:
        +100  → 4 próprias (vitória iminente)
        +5    → 3 próprias + 1 vazia
        +2    → 2 próprias + 2 vazias
        -4    → 3 do oponente + 1 vazia (ameaça a bloquear)
    """
    opp = PLAYER if piece == AI else AI
    score = 0
    own_count  = np.count_nonzero(window == piece)
    opp_count  = np.count_nonzero(window == opp)
    empty_count = np.count_nonzero(window == EMPTY)

    if own_count == 4:
        score += 100
    elif own_count == 3 and empty_count == 1:
        score += 5
    elif own_count == 2 and empty_count == 2:
        score += 2

    if opp_count == 3 and empty_count == 1:
        score -= 4   # penaliza não bloquear ameaça

    return score


def score_position(board, piece):
    """
    Avalia o tabuleiro inteiro para 'piece' somando scores de cada janela.

    Estratégia extra: bônus para peças na coluna central
    (controlar o centro é vantajoso no Connect Four real).
    """
    score = 0

    # Bônus coluna central
    center_col = [board[r][COLS // 2] for r in range(ROWS)]
    center_count = center_col.count(piece)
    score += center_count * 3

    # Janelas horizontais
    for r in range(ROWS):
        for c in range(COLS - 3):
            window = board[r, c:c + WINDOW]
            score += score_window(window, piece)

    # Janelas verticais
    for c in range(COLS):
        for r in range(ROWS - 3):
            window = board[r:r + WINDOW, c]
            score += score_window(window, piece)

    # Janelas diagonais ↗
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            window = np.array([board[r + i][c + i] for i in range(WINDOW)])
            score += score_window(window, piece)

    # Janelas diagonais ↘
    for r in range(3, ROWS):
        for c in range(COLS - 3):
            window = np.array([board[r - i][c + i] for i in range(WINDOW)])
            score += score_window(window, piece)

    return score


# ─────────────────────────────────────────
#  MINIMAX COM ALPHA-BETA PRUNING
# ─────────────────────────────────────────

def minimax(board, depth, alpha, beta, maximizing_player):
    """
    Algoritmo Minimax com poda Alpha-Beta.

    Parâmetros:
        board             — estado atual do tabuleiro
        depth             — profundidade restante (0 = avalia heurística)
        alpha             — melhor valor já garantido para MAX (-inf no início)
        beta              — melhor valor já garantido para MIN (+inf no início)
        maximizing_player — True se é a vez da IA (MAX), False para o jogador (MIN)

    Retorna:
        (melhor_coluna, melhor_score)

    Por que Alpha-Beta funciona?
        Quando beta <= alpha, sabemos que o adversário nunca escolheria
        este caminho (ele já tem uma opção melhor), então podamos a busca.
    """
    valid_cols = get_valid_columns(board)
    terminal   = is_terminal_node(board)

    # ── Casos base ──────────────────────────────────────────────────────────
    if terminal:
        if winning_move(board, AI):
            return (None, 1_000_000)    # IA venceu
        elif winning_move(board, PLAYER):
            return (None, -1_000_000)   # Jogador venceu
        else:
            return (None, 0)            # Empate

    if depth == 0:
        # Folha da árvore: retorna avaliação heurística
        return (None, score_position(board, AI))

    # ── Nó MAX (vez da IA — quer maximizar o score) ──────────────────────────
    if maximizing_player:
        best_score = -math.inf
        best_col   = valid_cols[len(valid_cols) // 2]  # começa pelo centro

        for col in valid_cols:
            row = get_next_open_row(board, col)
            temp_board = board.copy()
            drop_piece(temp_board, row, col, AI)

            _, score = minimax(temp_board, depth - 1, alpha, beta, False)

            if score > best_score:
                best_score = score
                best_col   = col

            alpha = max(alpha, score)
            if alpha >= beta:
                break  # ✂️ Poda Beta — o MIN nunca escolheria este ramo

        return (best_col, best_score)

    # ── Nó MIN (vez do jogador — IA assume que ele minimiza o score) ─────────
    else:
        best_score = math.inf
        best_col   = valid_cols[len(valid_cols) // 2]

        for col in valid_cols:
            row = get_next_open_row(board, col)
            temp_board = board.copy()
            drop_piece(temp_board, row, col, PLAYER)

            _, score = minimax(temp_board, depth - 1, alpha, beta, True)

            if score < best_score:
                best_score = score
                best_col   = col

            beta = min(beta, score)
            if alpha >= beta:
                break  # ✂️ Poda Alpha — o MAX nunca escolheria este ramo

        return (best_col, best_score)


# ─────────────────────────────────────────
#  RENDERIZAÇÃO (pygame)
# ─────────────────────────────────────────

def draw_piece(screen, x, y, piece, alpha_val=255):
    """Desenha uma peça circular com sombra e brilho para visual 3D."""
    color  = C_PLAYER if piece == PLAYER else C_AI
    shadow = C_PLAYER_S if piece == PLAYER else C_AI_S

    # Sombra (deslocada e mais escura)
    pygame.draw.circle(screen, shadow, (x + 4, y + 4), RADIUS)
    # Peça principal
    pygame.draw.circle(screen, color, (x, y), RADIUS)
    # Brilho (pequeno círculo claro no canto superior esquerdo)
    highlight = (
        min(255, color[0] + 80),
        min(255, color[1] + 80),
        min(255, color[2] + 80),
    )
    pygame.draw.circle(screen, highlight, (x - RADIUS // 4, y - RADIUS // 4), RADIUS // 5)


def draw_board(board, screen, font_small):
    """
    Renderiza o tabuleiro completo:
        - Fundo do board (retângulo azul)
        - Slots vazios (círculos escuros)
        - Peças colocadas
        - Mini-índice das colunas
    """
    # Fundo do board
    pygame.draw.rect(screen, C_BOARD, (0, HEADER_H, WIDTH, ROWS * CELL_SIZE), border_radius=12)

    for r in range(ROWS):
        for c in range(COLS):
            cx = c * CELL_SIZE + CELL_SIZE // 2
            cy = HEADER_H + r * CELL_SIZE + CELL_SIZE // 2

            # Slot vazio (círculo escuro)
            pygame.draw.circle(screen, C_EMPTY, (cx, cy), RADIUS)
            pygame.draw.circle(screen, C_BOARD_2, (cx, cy), RADIUS, 3)

            piece = board[r][c]
            if piece != EMPTY:
                draw_piece(screen, cx, cy, piece)

    # Números das colunas (índice 1-7 para o usuário)
    for c in range(COLS):
        cx = c * CELL_SIZE + CELL_SIZE // 2
        label = font_small.render(str(c + 1), True, (100, 130, 200))
        screen.blit(label, label.get_rect(center=(cx, HEADER_H + ROWS * CELL_SIZE + 20)))


def draw_header(screen, hover_col, turn, font_main, font_small):
    """
    Área superior: mostra de quem é o turno e a peça flutuante
    seguindo o mouse para indicar onde vai cair.
    """
    # Fundo do header
    pygame.draw.rect(screen, C_BG, (0, 0, WIDTH, HEADER_H))

    piece = PLAYER if turn == PLAYER else AI
    label_text = "Seu turno" if turn == PLAYER else "IA pensando..."
    label_color = C_PLAYER if turn == PLAYER else C_AI

    # Texto de turno (direita)
    label = font_small.render(label_text, True, label_color)
    screen.blit(label, (WIDTH - label.get_width() - 20, HEADER_H // 2 - label.get_height() // 2))

    # Peça flutuante sobre a coluna do hover (só no turno do jogador)
    if turn == PLAYER and hover_col is not None:
        cx = hover_col * CELL_SIZE + CELL_SIZE // 2
        cy = HEADER_H // 2
        draw_piece(screen, cx, cy, PLAYER)


def draw_title(screen, font_big):
    """Exibe o título 'CONNECT FOUR' no topo."""
    title = font_big.render("CONNECT FOUR", True, C_TEXT)
    screen.blit(title, (20, HEADER_H // 2 - title.get_height() // 2))


def show_end_screen(screen, winner, font_big, font_small, clock):
    """
    Tela de final com mensagem de vitória/derrota/empate.
    Aguarda o jogador pressionar R para reiniciar ou Q para sair.
    """
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 180))
    screen.blit(overlay, (0, 0))

    if winner == PLAYER:
        msg   = "🎉 VOCÊ VENCEU!"
        color = C_PLAYER
    elif winner == AI:
        msg   = "🤖 A IA VENCEU!"
        color = C_AI
    else:
        msg   = "EMPATE!"
        color = C_TIE

    text = font_big.render(msg, True, color)
    sub  = font_small.render("Pressione R para jogar novamente  |  Q para sair", True, C_TEXT)

    screen.blit(text, text.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 30)))
    screen.blit(sub,  sub.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 40)))
    pygame.display.flip()

    # Aguarda input
    waiting = True
    while waiting:
        clock.tick(30)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    return True   # reinicia
                if event.key == pygame.K_q:
                    pygame.quit()
                    sys.exit()
    return False


def animate_drop(screen, board, col, piece, font_main, font_small, font_big, clock):
    """
    Anima a queda da peça na coluna escolhida.
    A peça desce frame a frame até a linha de destino.
    """
    target_row = get_next_open_row(board, col)
    cx = col * CELL_SIZE + CELL_SIZE // 2
    target_cy = HEADER_H + target_row * CELL_SIZE + CELL_SIZE // 2
    start_cy = HEADER_H // 2

    current_cy = float(start_cy)
    speed = 20.0  # pixels por frame (ajuste para animar mais rápido/lento)

    while current_cy < target_cy:
        current_cy = min(current_cy + speed, target_cy)
        speed *= 1.08  # aceleração (simula gravidade)

        screen.fill(C_BG)
        draw_board(board, screen, font_small)
        draw_title(screen, font_big)
        draw_piece(screen, cx, int(current_cy), piece)
        pygame.display.flip()
        clock.tick(FPS)


# ─────────────────────────────────────────
#  LOOP PRINCIPAL
# ─────────────────────────────────────────

def main():
    pygame.init()

    total_height = HEIGHT + 40  # +40 para índice das colunas embaixo
    screen = pygame.display.set_mode((WIDTH, total_height))
    pygame.display.set_caption("Connect Four — Minimax IA")

    clock    = pygame.font.SysFont(None, 10)  # dummy, init clock abaixo
    clock    = pygame.time.Clock()

    # Fontes
    font_big   = pygame.font.SysFont("Arial", 32, bold=True)
    font_main  = pygame.font.SysFont("Arial", 24)
    font_small = pygame.font.SysFont("Arial", 18)

    while True:  # loop de reinício
        board     = create_board()
        game_over = False
        turn      = PLAYER       # jogador começa
        hover_col = None

        screen.fill(C_BG)
        draw_board(board, screen, font_small)
        draw_title(screen, font_big)
        pygame.display.flip()

        while not game_over:
            clock.tick(FPS)
            screen.fill(C_BG)

            # ── Eventos ──────────────────────────────────────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()

                if event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                    pygame.quit()
                    sys.exit()

                # Rastreia coluna sob o mouse (só no turno do jogador)
                if event.type == pygame.MOUSEMOTION and turn == PLAYER:
                    mx = event.pos[0]
                    hover_col = mx // CELL_SIZE

                # Clique para jogar
                if event.type == pygame.MOUSEBUTTONDOWN and turn == PLAYER:
                    mx = event.pos[0]
                    col = mx // CELL_SIZE

                    if 0 <= col < COLS and is_valid_location(board, col):
                        # Animação de queda
                        animate_drop(screen, board, col, PLAYER,
                                     font_main, font_small, font_big, clock)

                        row = get_next_open_row(board, col)
                        drop_piece(board, row, col, PLAYER)

                        if winning_move(board, PLAYER):
                            game_over = True
                            winner = PLAYER
                        elif not get_valid_columns(board):
                            game_over = True
                            winner = 0  # empate
                        else:
                            turn = AI

            # ── Turno da IA ──────────────────────────────────────────
            if turn == AI and not game_over:
                # Renderiza estado antes da IA jogar
                draw_board(board, screen, font_small)
                draw_title(screen, font_big)
                draw_header(screen, None, AI, font_main, font_small)
                pygame.display.flip()
                pygame.time.wait(300)  # pequena pausa dramática

                col, score = minimax(board, DEPTH, -math.inf, math.inf, True)

                if col is not None and is_valid_location(board, col):
                    animate_drop(screen, board, col, AI,
                                 font_main, font_small, font_big, clock)

                    row = get_next_open_row(board, col)
                    drop_piece(board, row, col, AI)

                    if winning_move(board, AI):
                        game_over = True
                        winner = AI
                    elif not get_valid_columns(board):
                        game_over = True
                        winner = 0
                    else:
                        turn = PLAYER
                        hover_col = None

            # ── Renderização do frame ─────────────────────────────────
            if not game_over:
                draw_board(board, screen, font_small)
                draw_title(screen, font_big)
                draw_header(screen, hover_col if turn == PLAYER else None,
                            turn, font_main, font_small)
                pygame.display.flip()

        # Fim de jogo
        draw_board(board, screen, font_small)
        draw_title(screen, font_big)
        pygame.display.flip()
        pygame.time.wait(500)

        restart = show_end_screen(screen, winner, font_big, font_small, clock)
        if not restart:
            break


if __name__ == "__main__":
    main()
