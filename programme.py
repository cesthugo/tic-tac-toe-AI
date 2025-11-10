import tkinter as tk
from tkinter import messagebox, ttk
import random
import math
import time
from tkinter import font as tkfont

# ================ CONSTANTS ================
COLORS = {
    'X': "#d32f2f",       # Red
    'O': "#1976d2",       # Blue
    'BG': "#f5f5f5",      # Light gray background
    'BOARD': "#ffffff",   # Board (white)
    'WIN': "#388e3c",     # Green for winning line
    'TEXT': "#212121",    # Text (near black)
    'BUTTON': "#616161"   # Gray buttons
}

BOARD_SIZES = {
    "3x3 (Standard)": 3,
    "4x4 (Advanced)": 4,
    "5x5 (Expert)": 5
}

DIFFICULTIES = {
    "Easy":   {"depth": 2, "iterations": 500},
    "Medium": {"depth": 3, "iterations": 1000},
    "Hard":   {"depth": 4, "iterations": 2000}
}

class TicTacToe:
    def __init__(self, root):
        self.root = root
        self.setup_ui()
        self.create_main_menu()
        
    def setup_ui(self):
        """Configure the main window and base UI elements."""
        self.root.title("Tic-Tac-Toe AI - Artificial Intelligence Project")
        self.root.configure(bg=COLORS['BG'])
        
        # Fonts
        self.title_font = tkfont.Font(family="Helvetica", size=24, weight="bold")
        self.text_font  = tkfont.Font(family="Helvetica", size=12)
        self.button_font = tkfont.Font(family="Helvetica", size=14)
        
        # Config variables
        self.game_mode = tk.StringVar(value="Player vs AI")
        self.ai_algo = tk.StringVar(value="Alpha-Beta")
        self.ai_algo_p1 = tk.StringVar(value="Alpha-Beta")
        self.ai_algo_p2 = tk.StringVar(value="MCTS")
        self.difficulty = tk.StringVar(value="Hard")
        self.difficulty_p1 = tk.StringVar(value="Hard")
        self.difficulty_p2 = tk.StringVar(value="Hard")
        self.board_size_label = tk.StringVar(value="3x3 (Standard)")
        
        self.reset_game()

    def reset_game(self):
        """Reset game state (board, player, winning lines, etc.)."""
        self.size = BOARD_SIZES[self.board_size_label.get()]
        self.board = [" "] * (self.size * self.size)
        self.buttons = []
        self.current_player = "X"
        self.game_active = False
        self.ai_task = None
        self.winning_lines = self.generate_winning_lines()

    def generate_winning_lines(self):
        """Generate all winning combinations based on current board size."""
        n = self.size
        lines = []
        
        # Rows
        for i in range(n):
            lines.append([i*n + j for j in range(n)])
        # Cols
        for i in range(n):
            lines.append([j*n + i for j in range(n)])
        # Diagonals
        lines.append([i*n + i for i in range(n)])
        lines.append([i*n + (n-1-i) for i in range(n)])
        return lines

    # ================ AI ALGORITHMS ================
    def evaluate_position(self, board):
        """
        Heuristic evaluation for the board from O's perspective.
        Positive scores favor O; negative scores favor X.
        """
        score = 0
        need = self.size
        
        for line in self.winning_lines:
            vals = [board[i] for i in line]
            
            # Favor O
            if vals.count("O") == need:
                score += 100
            elif vals.count("O") == need-1 and " " in vals:
                score += 10
            elif vals.count("O") == need-2 and vals.count(" ") >= 2:
                score += 1
            
            # Penalize X
            if vals.count("X") == need:
                score -= 100
            elif vals.count("X") == need-1 and " " in vals:
                score -= 10
            elif vals.count("X") == need-2 and vals.count(" ") >= 2:
                score -= 1
        
        # Center bonus for odd sizes
        if self.size % 2 == 1:
            center = (self.size ** 2) // 2
            if board[center] == "O":
                score += 3
        return score

    def minimax(self, board, depth, maximizing):
        """
        Minimax (depth-limited) with heuristic evaluation.

        How it works:
        - Recursively explores the game tree up to 'depth'.
        - 'maximizing' indicates whose turn we evaluate for: True for O (AI), False for X.
        - Terminal states (win/loss/draw) get large +/- scores; else use 'evaluate_position'.
        - Returns a scalar score: higher is better for O, lower is better for X.
        """
        if self.check_win(board, "O"):
            return 100 + depth   # encourage faster wins
        if self.check_win(board, "X"):
            return -100 - depth  # penalize slower losses
        if depth == 0 or not self.empty_cells(board):
            return self.evaluate_position(board)
            
        if maximizing:
            best = -math.inf
            for move in self.empty_cells(board):
                board[move] = "O"
                val = self.minimax(board, depth-1, False)
                board[move] = " "
                best = max(best, val)
            return best
        else:
            best = math.inf
            for move in self.empty_cells(board):
                board[move] = "X"
                val = self.minimax(board, depth-1, True)
                board[move] = " "
                best = min(best, val)
            return best

    def alpha_beta(self, board, depth, alpha, beta, maximizing):
        """
        Alpha-Beta pruning (depth-limited) with heuristic evaluation.

        How it works:
        - Same objective as Minimax but prunes branches that cannot affect the final decision.
        - 'alpha' = best value for the maximizer found so far; 'beta' = best for the minimizer.
        - Reduces nodes explored without changing the optimal result.
        """
        if self.check_win(board, "O"):
            return 100 + depth
        if self.check_win(board, "X"):
            return -100 - depth
        if depth == 0 or not self.empty_cells(board):
            return self.evaluate_position(board)
            
        if maximizing:
            value = -math.inf
            for move in self.empty_cells(board):
                board[move] = "O"
                value = max(value, self.alpha_beta(board, depth-1, alpha, beta, False))
                board[move] = " "
                alpha = max(alpha, value)
                if alpha >= beta:
                    break  # beta cut
            return value
        else:
            value = math.inf
            for move in self.empty_cells(board):
                board[move] = "X"
                value = min(value, self.alpha_beta(board, depth-1, alpha, beta, True))
                board[move] = " "
                beta = min(beta, value)
                if beta <= alpha:
                    break  # alpha cut
            return value

    class MCTSNode:
        """Node structure for the MCTS search tree."""
        def __init__(self, parent=None, move=None, board=None):
            self.parent = parent
            self.move = move
            self.board = board.copy() if board else None
            self.children = []
            self.wins = 0
            self.visits = 0
            self.untried_moves = []
            self.depth = 0 if parent is None else parent.depth + 1
            
        def ucb(self, c=1.41):
            """Upper Confidence Bound score for selection step in MCTS."""
            if self.visits == 0:
                return float('inf')
            return (self.wins / self.visits) + c * math.sqrt(math.log(self.parent.visits) / self.visits)

    def mcts(self, board, player, iterations=None):
        """
        Monte Carlo Tree Search (MCTS).

        How it works:
        - Repeats four phases: Selection (UCB), Expansion (add a child), Simulation (random rollout),
          Backpropagation (update visit/win counts).
        - Returns the move of the child with the highest visit count from the root.
        - Stochastic & anytime: more iterations => better estimates.
        """
        if iterations is None:
            diff = self.difficulty_p1.get() if player == "X" else self.difficulty_p2.get()
            iterations = DIFFICULTIES[diff]["iterations"]
        
        root = self.MCTSNode(board=board)
        root.untried_moves = self.empty_cells(board)
        
        for _ in range(iterations):
            node = root
            cur = board.copy()
            
            # Selection
            while not node.untried_moves and node.children:
                node = max(node.children, key=lambda c: c.ucb())
                cur[node.move] = self.next_player(cur)
            
            # Expansion
            if node.untried_moves:
                move = random.choice(node.untried_moves)
                cur[move] = self.next_player(cur)
                node.untried_moves.remove(move)
                child = self.MCTSNode(parent=node, move=move, board=cur)
                node.children.append(child)
                node = child
            
            # Simulation
            sim = cur.copy()
            while True:
                empties = self.empty_cells(sim)
                if not empties or self.check_win(sim, "X") or self.check_win(sim, "O"):
                    break
                mv = random.choice(empties)
                sim[mv] = self.next_player(sim)
            
            # Backpropagation
            result = 1 if self.check_win(sim, "O") else (-1 if self.check_win(sim, "X") else 0)
            while node:
                node.visits += 1
                node.wins += result
                node = node.parent
        
        if not root.children:
            return random.choice(self.empty_cells(board))
        
        return max(root.children, key=lambda c: c.visits).move

    # ================ GAME LOGIC ================
    def empty_cells(self, board):
        """Return indices of empty cells."""
        return [i for i, cell in enumerate(board) if cell == " "]
    
    def check_win(self, board, player):
        """Return True if 'player' has a winning line on the board."""
        return any(all(board[i] == player for i in line) for line in self.winning_lines)
    
    def next_player(self, board):
        """Return next player to move (keeps turns balanced)."""
        return "O" if sum(1 for c in board if c == "X") > sum(1 for c in board if c == "O") else "X"
    
    def get_depth(self, player):
        """Return search depth from selected difficulty (capped by board size)."""
        if self.game_mode.get() == "Player vs AI":
            diff = self.difficulty.get()
        else:
            diff = self.difficulty_p1.get() if player == "X" else self.difficulty_p2.get()
        base = DIFFICULTIES[diff]["depth"]
        return min(base, self.size)

    def play_move(self, pos, player):
        """Play a move if valid, then check end-of-game and possibly trigger AI."""
        if not self.game_active or self.board[pos] != " ":
            return
            
        # Small placement animation
        self.buttons[pos].config(text="", bg=COLORS['BG'])
        self.root.update()
        time.sleep(0.1)
        
        # Update board
        self.board[pos] = player
        self.buttons[pos].config(
            text=player,
            fg=COLORS[player],
            bg=COLORS['BOARD'],
            state="disabled"
        )
        
        # End checks
        if self.check_win(self.board, player):
            self.end_game(player)
        elif not self.empty_cells(self.board):
            self.end_game(None)
        else:
            self.current_player = "O" if player == "X" else "X"
            if (self.game_mode.get() == "AI vs AI") or (self.game_mode.get() == "Player vs AI" and self.current_player == "O"):
                self.schedule_ai_move()

    def schedule_ai_move(self):
        """Schedule AI move shortly for smoother UX."""
        if self.ai_task is not None:
            self.root.after_cancel(self.ai_task)
        self.ai_task = self.root.after(300, self.play_ai_move)

    def play_ai_move(self):
        """Compute and play AI move based on selected algorithm and difficulty."""
        if not self.game_active:
            return
            
        player = self.current_player
        algo = self.get_algorithm(player)
        move = None
        board_copy = self.board.copy()
        free = self.empty_cells(board_copy)
        
        if not free:
            return
            
        depth = self.get_depth(player)
        
        if algo == "Minimax":
            maximizing = (player == "O")
            best_score = -math.inf if maximizing else math.inf
            for mv in free:
                board_copy[mv] = player
                val = self.minimax(board_copy, depth, not maximizing)
                board_copy[mv] = " "
                if (maximizing and val > best_score) or (not maximizing and val < best_score):
                    best_score = val
                    move = mv
                    
        elif algo == "Alpha-Beta":
            maximizing = (player == "O")
            best_score = -math.inf if maximizing else math.inf
            for mv in free:
                board_copy[mv] = player
                val = self.alpha_beta(board_copy, depth, -math.inf, math.inf, not maximizing)
                board_copy[mv] = " "
                if (maximizing and val > best_score) or (not maximizing and val < best_score):
                    best_score = val
                    move = mv
                    
        elif algo == "MCTS":
            move = self.mcts(board_copy, player)
        
        if move is None and free:
            move = random.choice(free)
        if move is not None:
            self.play_move(move, player)

    def get_algorithm(self, player):
        """Return which algorithm should be used for the given player."""
        if self.game_mode.get() == "Player vs AI":
            return self.ai_algo.get()
        return self.ai_algo_p1.get() if player == "X" else self.ai_algo_p2.get()

    def end_game(self, winner):
        """Handle end-of-game UI and highlight winning line if any."""
        self.game_active = False
        
        if winner:
            # Highlight winning line
            for line in self.winning_lines:
                if all(self.board[i] == winner for i in line):
                    for i in line:
                        self.buttons[i].config(
                            bg=COLORS['WIN'],
                            relief="raised",
                            borderwidth=3
                        )
                    break
            
            winner_text = "AI" if winner == "O" else "Player"
            if self.game_mode.get() == "AI vs AI":
                winner_text = f"AI {1 if winner == 'X' else 2}"
            
            # Winner popup
            win_win = tk.Toplevel(self.root)
            win_win.title("Game Over")
            win_win.configure(bg=COLORS['BG'])
            win_win.resizable(False, False)
            
            tk.Label(
                win_win,
                text=f"{winner_text} wins!",
                font=self.title_font,
                bg=COLORS['BG'],
                fg=COLORS['TEXT'],
                pady=20
            ).pack()
            
            tk.Button(
                win_win,
                text="Close",
                font=self.button_font,
                command=win_win.destroy,
                bg=COLORS['BUTTON'],
                fg="white",
                relief="raised",
                borderwidth=2,
                padx=20,
                pady=5
            ).pack(pady=20)
        else:
            # Draw popup
            draw_win = tk.Toplevel(self.root)
            draw_win.title("Game Over")
            draw_win.configure(bg=COLORS['BG'])
            draw_win.resizable(False, False)
            
            tk.Label(
                draw_win,
                text="Draw!",
                font=self.title_font,
                bg=COLORS['BG'],
                fg=COLORS['TEXT'],
                pady=20
            ).pack()
            
            tk.Button(
                draw_win,
                text="Close",
                font=self.button_font,
                command=draw_win.destroy,
                bg=COLORS['BUTTON'],
                fg="white",
                relief="raised",
                borderwidth=2,
                padx=20,
                pady=5
            ).pack(pady=20)

    # ================ USER INTERFACE ================
    def create_main_menu(self):
        """Create the main menu (mode selection, board size, AI settings)."""
        self.reset_game()
        self.clear_window()
        
        # Main frame
        main_frame = tk.Frame(self.root, bg=COLORS['BG'])
        main_frame.pack(expand=True, padx=20, pady=20)
        
        # Title
        tk.Label(
            main_frame,
            text="Tic-Tac-Toe AI",
            font=self.title_font,
            bg=COLORS['BG'],
            fg=COLORS['TEXT']
        ).pack(pady=(0, 20))
        
        # Options frame
        options = tk.Frame(main_frame, bg=COLORS['BG'])
        options.pack(pady=10)
        
        # Board size
        self.create_combobox_row(options, 0, "Board size:", self.board_size_label, list(BOARD_SIZES.keys()))
        
        # Game mode
        self.create_combobox_row(options, 1, "Game mode:", self.game_mode, ["Player vs AI", "AI vs AI"])
        
        # Dynamic options frame
        self.dynamic_frame = tk.Frame(main_frame, bg=COLORS['BG'])
        self.dynamic_frame.pack(pady=10)
        
        # Update dynamic options based on mode
        self.update_dynamic_options()
        self.game_mode.trace_add("write", lambda *_: self.update_dynamic_options())

        # Start button
        tk.Button(
            main_frame,
            text="Start game",
            font=self.button_font,
            command=self.start_game,
            bg=COLORS['BUTTON'],
            fg="white",
            relief="raised",
            borderwidth=3,
            padx=30,
            pady=10
        ).pack(pady=30)

    def update_dynamic_options(self):
        """Refresh dynamic options (AI algorithm/difficulty) depending on game mode."""
        for w in self.dynamic_frame.winfo_children():
            w.destroy()
            
        if self.game_mode.get() == "Player vs AI":
            self.create_combobox_row(
                self.dynamic_frame, 0, "AI algorithm:", 
                self.ai_algo, ["Minimax", "Alpha-Beta", "MCTS"]
            )
            self.create_combobox_row(
                self.dynamic_frame, 1, "AI difficulty:", 
                self.difficulty, list(DIFFICULTIES.keys())
            )
        else:
            self.create_combobox_row(
                self.dynamic_frame, 0, "AI 1 (X) algorithm:", 
                self.ai_algo_p1, ["Minimax", "Alpha-Beta", "MCTS"]
            )
            self.create_combobox_row(
                self.dynamic_frame, 1, "AI 1 (X) difficulty:", 
                self.difficulty_p1, list(DIFFICULTIES.keys())
            )
            self.create_combobox_row(
                self.dynamic_frame, 2, "AI 2 (O) algorithm:", 
                self.ai_algo_p2, ["Minimax", "Alpha-Beta", "MCTS"]
            )
            self.create_combobox_row(
                self.dynamic_frame, 3, "AI 2 (O) difficulty:", 
                self.difficulty_p2, list(DIFFICULTIES.keys())
            )

    def create_combobox_row(self, parent, row, text, variable, values):
        """Create a labeled combobox row."""
        tk.Label(
            parent,
            text=text,
            font=self.text_font,
            bg=COLORS['BG'],
            fg=COLORS['TEXT'],
            anchor="e",
            width=20
        ).grid(row=row, column=0, padx=5, pady=5, sticky="e")
        
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TCombobox', 
                      foreground=COLORS['TEXT'],
                      background="white",
                      fieldbackground="white",
                      selectbackground=COLORS['BUTTON'])
        
        cb = ttk.Combobox(
            parent,
            textvariable=variable,
            values=values,
            state="readonly",
            font=self.text_font,
            width=18,
            style='TCombobox'
        )
        cb.grid(row=row, column=1, padx=5, pady=5, sticky="w")
        return cb

    def clear_window(self):
        """Remove all widgets from the window."""
        for widget in self.root.winfo_children():
            widget.destroy()

    def start_game(self):
        """Start a new match: build the board and initialize states."""
        self.reset_game()
        self.clear_window()
        
        # Main frame
        main = tk.Frame(self.root, bg=COLORS['BG'])
        main.pack(fill="both", expand=True, padx=20, pady=20)
        
        # Header
        header = tk.Frame(main, bg=COLORS['BG'])
        header.pack(fill="x", pady=10)
        
        # Match info text
        info = f"Mode: {self.game_mode.get()} | Board: {self.size}x{self.size}"
        if self.game_mode.get() == "Player vs AI":
            info += f" | AI: {self.ai_algo.get()} ({self.difficulty.get()})"
        else:
            info += f" | X: {self.ai_algo_p1.get()} ({self.difficulty_p1.get()}) | O: {self.ai_algo_p2.get()} ({self.difficulty_p2.get()})"
            
        tk.Label(
            header,
            text=info,
            font=self.text_font,
            bg=COLORS['BG'],
            fg=COLORS['TEXT']
        ).pack(side="left", padx=10)
        
        # Back to menu
        tk.Button(
            header,
            text="Back to menu",
            font=self.text_font,
            command=self.create_main_menu,
            bg=COLORS['BUTTON'],
            fg="white",
            relief="raised",
            borderwidth=2,
            padx=10,
            pady=5
        ).pack(side="right", padx=10)
        
        # Board grid
        board_frame = tk.Frame(main, bg=COLORS['BG'])
        board_frame.pack(pady=20)
        
        # Adaptive button size
        btn_size = max(2, 6 - self.size)
        self.buttons = []
        for i in range(self.size * self.size):
            btn = tk.Button(
                board_frame,
                text=" ",
                font=("Helvetica", 24, "bold"),
                width=btn_size,
                height=btn_size//2,
                bg=COLORS['BOARD'],
                fg=COLORS['X'],
                relief="ridge",
                borderwidth=2,
                command=lambda idx=i: self.play_move(idx, "X") if self.game_mode.get() == "Player vs AI" else None
            )
            btn.grid(row=i//self.size, column=i%self.size, padx=2, pady=2)
            self.buttons.append(btn)
        
        self.game_active = True
        
        if self.game_mode.get() == "AI vs AI":
            self.schedule_ai_move()

# ================ ENTRY POINT ================
if __name__ == "__main__":
    root = tk.Tk()
    # Center the window
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    win_w = 700
    win_h = 600
    x = (screen_w // 2) - (win_w // 2)
    y = (screen_h // 2) - (win_h // 2)
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")
    
    game = TicTacToe(root)
    root.mainloop()
