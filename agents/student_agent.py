"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, random_move, LINES, check_move_validity)
from constants import *
import random
import time

# Tune these
DEFAULT_WEIGHTS = {
    "line1": 2.0, # line with 1 of my tops, no opponent tops
    "line2": 12.0, # 2 of mine
    "line3": 80.0, # 3 of mine (opponent's counterpart is subtracted)
    "threat": 3000.0, # my turn, and I can complete a 3-line right now
    "size_s": 1.0, # small top, times #lines through its cell
    "size_m": 2.0, # medium
    "size_l": 4.0, # large
    "bury": 2.0, # my piece under an opponent top (minus the reverse)
    "res_s": 0.5, # reserve pieces, mine minus opponent's (small)
    "res_m": 1.0, # reserve pieces, mine minus opponent's (med)
    "res_l": 2.0, # reserve pieces, mine minus opponent's (large)
    "tempo": 3.0, # bonus for being the side to move
}

TIME_BUDGET = STEP_TIME_LIMIT - 0.4 # seconds I give each move, with buffer

# alpha-beta bounds
WIN_SCORE = 100000
INFINITY = 10 ** 9
MAX_DEPTH = 60
TT_MAX_ENTRIES = 300000 # memory management starts with the size of this table

# board geometry
BOARD_SIZE = 4
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
NUM_SIZES = 3 # small, medium, large
NUM_SLOTS = NUM_CELLS * NUM_SIZES # one slot per (cell, size)
SMALL, MEDIUM, LARGE = 0, 1, 2

# values stored in the flattened stacks / top-owner arrays
EMPTY = 0
OBSTACLE_OWNER = 3 # owned by the game, i.e. by no-one

# values stored in the top-size array
NO_PIECE = -1 # empty cell: any piece fits
OBSTACLE_SIZE = 99 # nothing can ever go here

# a move is a tuple (source_cell, destination_cell, size)
FROM_RESERVE = -1 # source_cell value for "place a fresh piece"

# move-ordering priorities
TT_MOVE_PRIORITY = 10000 # TT best move: high cutoff chance
KILLER_PRIORITY = 500 # killer move: caused a cutoff at this ply before
COVER_OPPONENT_BONUS = 6 # covering an opponent piece is nice

# search-result flags stored in the transposition table
TT_EXACT = 0
TT_LOWER_BOUND = 1 # fail high
TT_UPPER_BOUND = 2 # fail low


class _TimeUp(Exception):
    """Raised inside search to unwind everything when we run out of clock."""
    pass


def _other(player):
    """The opponent of player (players are numbered 1 and 2)."""
    return 3 - player


@register_agent("student_agent") # don't change this string!
class StudentAgent(Agent):
    def __init__(self, weights=None, time_budget=None):
        """Runs once per game. Sets up Zobrist keys and the weight table."""
        super().__init__()
        self.name = "StudentAgent"
        merged_weights = dict(DEFAULT_WEIGHTS)
        if weights:
            merged_weights.update(weights)
        self.weights = merged_weights
        self.time_budget = TIME_BUDGET if time_budget is None else time_budget

        rng = random.Random(20261) # fixed seed => identical Zobrist keys every game
        self.zobrist_keys = [rng.getrandbits(62) for _ in range(NUM_SLOTS * 3)] # one key per (slot, owner)
        self.zobrist_side_key = rng.getrandbits(62) # XORed in when player 2 to move
        self.transposition_table = {} # key -> (depth, flag, value, best_move)
        self.moves_made = 0 # how many moves *this* agent has made in the current game
        self.last_depth = 0 # stats, handy to look at
        self.last_nodes = 0
        # winning lines as tuples of flat cell indices, computed once
        self._all_lines = [tuple(row * BOARD_SIZE + col for row, col in line)
                           for line in LINES[WIN_LENGTH]]

    # load a position, flattened for speed. called once per step()
    def _load_from_board(self, board, reserves):
        # the stacks: cell i owns three slots, stacks[3i], stacks[3i+1], stacks[3i+2], one per size.
        # 0 = empty slot, 1/2 = that player's piece, 3 = obstacle filler. This keeps make/unmake to a couple of list writes.
        stacks = [EMPTY] * NUM_SLOTS

        top_owner = [EMPTY] * NUM_CELLS # top owner per cell
        top_size = [NO_PIECE] * NUM_CELLS # top size per cell
        obstacle_cell = -1 # index of the obstacle

        # compute board
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                cell = row * BOARD_SIZE + col
                if int(board[row, col, 0]) == OBSTACLE:
                    obstacle_cell = cell
                    top_owner[cell] = OBSTACLE_OWNER
                    top_size[cell] = OBSTACLE_SIZE
                    for size in range(NUM_SIZES):
                        stacks[cell * NUM_SIZES + size] = OBSTACLE_OWNER
                    continue
                for size in range(NUM_SIZES): # build the stack for this cell
                    stacks[cell * NUM_SIZES + size] = int(board[row, col, size])

        self.stacks = stacks
        self.top_owner = top_owner
        self.top_size = top_size
        self.obstacle_cell = obstacle_cell

        for cell in range(NUM_CELLS): # recompute top owner/size for every real cell
            if cell != obstacle_cell:
                self._recompute_cell(cell)

        # self.reserves[player][size] = how many pieces of that size the player still has in hand;
        # index 0 (no player) is unused
        self.reserves = [None,
                         [int(count) for count in reserves[1]],
                         [int(count) for count in reserves[2]]]

        # Zobrist hash of the board (obstacle excluded: it never changes)
        board_hash = 0
        for cell in range(NUM_CELLS):
            if cell == obstacle_cell:
                continue
            for size in range(NUM_SIZES):
                slot = cell * NUM_SIZES + size
                owner = stacks[slot]
                if owner:
                    board_hash ^= self.zobrist_keys[slot * 3 + owner]
        self.hash = board_hash

        # winning lines that don't run through the obstacle
        self.live_lines = [line for line in self._all_lines if obstacle_cell not in line]

        # how many live lines pass through each cell (a measure of how "active" it is)
        lines_through_cell = [0] * NUM_CELLS
        for line in self.live_lines:
            for cell in line:
                lines_through_cell[cell] += 1
        self.lines_through_cell = lines_through_cell

        weights = self.weights
        # line weight indexed by #my tops in the line: line_weights[1], [2], [3]
        line_weights = [0.0, weights["line1"], weights["line2"], weights["line3"]]
        while len(line_weights) < WIN_LENGTH + 1: # pad in case WIN_LENGTH > 3
            line_weights.append(line_weights[-1])
        self.line_weights = line_weights
        self.top_size_weights = (weights["size_s"], weights["size_m"], weights["size_l"]) # indexed by top size 0/1/2
        self.reserve_weights = (weights["res_s"], weights["res_m"], weights["res_l"]) # indexed by reserve size 0/1/2

    def _recompute_cell(self, cell):
        """Recompute the top-of-stack owner and size for a cell (cheap, just 3 checks)."""
        stacks = self.stacks
        base = cell * NUM_SIZES
        if stacks[base + LARGE]: # a large piece is on top
            self.top_owner[cell] = stacks[base + LARGE]
            self.top_size[cell] = LARGE
        elif stacks[base + MEDIUM]: # else a medium
            self.top_owner[cell] = stacks[base + MEDIUM]
            self.top_size[cell] = MEDIUM
        elif stacks[base + SMALL]: # else a small
            self.top_owner[cell] = stacks[base + SMALL]
            self.top_size[cell] = SMALL
        else: # empty
            self.top_owner[cell] = EMPTY
            self.top_size[cell] = NO_PIECE

    # move generator + make/unmake

    def _generate_moves(self, player):
        """All legal moves for player as tuples (source, destination, size); source=FROM_RESERVE means from reserves."""
        top_size = self.top_size
        top_owner = self.top_owner
        my_reserves = self.reserves[player]
        moves = []

        # place a fresh piece from reserves
        for size in (SMALL, MEDIUM, LARGE):
            if my_reserves[size] > 0:
                for dest in range(NUM_CELLS):
                    if top_size[dest] < size: # NO_PIECE (empty) and OBSTACLE_SIZE both fall out naturally
                        moves.append((FROM_RESERVE, dest, size))

        # move a piece already on the board (uncovers whatever was underneath)
        if ALLOW_MOVES:
            for source in range(NUM_CELLS):
                if top_owner[source] == player:
                    size = top_size[source]
                    for dest in range(NUM_CELLS):
                        if dest != source and top_size[dest] < size:
                            moves.append((source, dest, size))
        return moves

    def _make_move(self, player, move):
        """Apply a move and update the hash."""
        source, dest, size = move
        stacks = self.stacks
        keys = self.zobrist_keys
        board_hash = self.hash

        if source != FROM_RESERVE:
            source_slot = source * NUM_SIZES + size
            stacks[source_slot] = EMPTY # remove piece from source
            board_hash ^= keys[source_slot * 3 + player] # and from hash
            self._recompute_cell(source) # uncovering may change source's top
        else:
            self.reserves[player][size] -= 1 # take from reserves

        dest_slot = dest * NUM_SIZES + size
        stacks[dest_slot] = player # place on destination
        board_hash ^= keys[dest_slot * 3 + player]
        self._recompute_cell(dest) # top changed
        self.hash = board_hash

    def _unmake_move(self, player, move, saved_hash):
        """Undo a move. Restore the saved hash rather than XOR-ing back."""
        source, dest, size = move
        stacks = self.stacks

        stacks[dest * NUM_SIZES + size] = EMPTY
        self._recompute_cell(dest)
        if source != FROM_RESERVE:
            stacks[source * NUM_SIZES + size] = player
            self._recompute_cell(source)
        else:
            self.reserves[player][size] += 1
        self.hash = saved_hash

    def _move_result(self, player):
        """+1 if player just won, -1 if the opponent did (uncover has priority), else 0."""
        top_owner = self.top_owner
        player_has_line = False
        opponent = _other(player)

        for line in self.live_lines:
            line_owner = top_owner[line[0]]
            if line_owner == 1 or line_owner == 2: # line can only be won by a real player
                for cell in line:
                    if top_owner[cell] != line_owner:
                        break
                else: # every cell of the line shares top owner line_owner
                    if line_owner == opponent:
                        return -1 # opponent's line: uncover priority overrides my win
                    player_has_line = True
        return 1 if player_has_line else 0

    # evaluation

    # evaluation function for given player
    def _eval_state(self, player):
        """Static value from player's point of view. Always called with player = side to move."""
        opponent = _other(player)
        top_owner = self.top_owner
        top_size = self.top_size
        line_weights = self.line_weights
        weights = self.weights

        score = weights["tempo"] # small bonus for the side to move
        can_complete_line = False

        # line score: only lines with a single colour alive count (mixed lines are dead)
        for line in self.live_lines:
            my_count = opponent_count = 0
            for cell in line:
                owner = top_owner[cell]
                if owner == player:
                    my_count += 1
                elif owner == opponent:
                    opponent_count += 1

            if opponent_count == 0:
                if my_count:
                    score += line_weights[my_count] # only my tops: +weight
                    if my_count == WIN_LENGTH - 1 and not can_complete_line:
                        can_complete_line = self._can_complete(player, line) # do I complete it right now?
            elif my_count == 0:
                score -= line_weights[opponent_count] # only opponent's tops: -weight

        if can_complete_line: # immediate threat: short-circuit the positional eval
            return weights["threat"] + score

        # positional score: size_weight * how active the cell is
        lines_through_cell = self.lines_through_cell
        top_size_weights = self.top_size_weights
        stacks = self.stacks
        bury_weight = weights["bury"]

        for cell in range(NUM_CELLS):
            owner = top_owner[cell]
            if owner == EMPTY or owner == OBSTACLE_OWNER:
                continue
            size = top_size[cell]
            cell_value = top_size_weights[size] * lines_through_cell[cell]
            if owner == player:
                score += cell_value
            else:
                score -= cell_value

            if size > SMALL: # something is buried under the top
                base = cell * NUM_SIZES
                for lower_size in range(size):
                    buried_owner = stacks[base + lower_size]
                    if buried_owner and buried_owner != owner:
                        # buried opponent: +; buried me: -
                        score += -bury_weight if owner == opponent else bury_weight

        # reserves: mine minus theirs, per size
        my_reserves = self.reserves[player]
        opponent_reserves = self.reserves[opponent]
        reserve_weights = self.reserve_weights
        for size in range(NUM_SIZES):
            score += reserve_weights[size] * (my_reserves[size] - opponent_reserves[size])
        return score

    def _can_complete(self, player, line):
        """player has WIN_LENGTH-1 tops in line. Can player fill/cover the missing cell right now?"""
        top_owner = self.top_owner
        top_size = self.top_size

        missing_cell = -1
        for cell in line: # find the one cell in the line that isn't mine
            if top_owner[cell] != player:
                missing_cell = cell
                break
        size_to_beat = top_size[missing_cell] # NO_PIECE if the cell is empty, else the opponent's top size

        my_reserves = self.reserves[player]
        for size in range(size_to_beat + 1, NUM_SIZES): # a reserve piece strictly larger than size_to_beat works
            if my_reserves[size] > 0:
                return True

        if ALLOW_MOVES:
            for cell in range(NUM_CELLS): # or a piece of mine elsewhere that's larger
                # 'cell not in line' matters: moving within the line would empty a cell in it
                if top_owner[cell] == player and top_size[cell] > size_to_beat and cell not in line:
                    return True
        return False

    # move ordering

    def _order_moves(self, player, moves, tt_move, ply):
        """Sort moves by rough promise so alpha-beta sees the good ones first."""
        top_owner = self.top_owner
        lines_through_cell = self.lines_through_cell
        opponent = _other(player)
        killer_moves = self.killer_moves[ply] if ply < len(self.killer_moves) else (None, None)

        scored_moves = []
        for move in moves:
            if move == tt_move:
                priority = TT_MOVE_PRIORITY
            elif move == killer_moves[0] or move == killer_moves[1]:
                priority = KILLER_PRIORITY
            else:
                source, dest, size = move
                priority = lines_through_cell[dest] * 2 + size # busy square, larger piece = better
                if top_owner[dest] == opponent:
                    priority += COVER_OPPONENT_BONUS # covering an opponent piece is nice
                if source != FROM_RESERVE:
                    priority -= lines_through_cell[source] + 1 # but abandoning a good square is not nice
            scored_moves.append((priority, move))

        scored_moves.sort(key=lambda entry: -entry[0])
        return [move for _, move in scored_moves]

    # search, alpha-beta, use negamax, identical to minimax, just more concise

    def _alpha_beta(self, player, depth, alpha, beta, ply):
        """Negamax with alpha-beta pruning and a transposition table."""
        self.node_count += 1
        if (self.node_count & 255) == 0 and time.perf_counter() > self.deadline:
            raise _TimeUp() # check the clock every 256 nodes

        tt_key = self.hash ^ (self.zobrist_side_key if player == 2 else 0) # board hash + side to move
        tt_entry = self.transposition_table.get(tt_key)
        tt_move = None
        if tt_entry is not None:
            entry_depth, entry_flag, entry_value, tt_move = tt_entry
            if entry_depth >= depth: # the entry is deep enough to be useful
                if entry_flag == TT_EXACT:
                    return entry_value
                if entry_flag == TT_LOWER_BOUND and entry_value > alpha:
                    alpha = entry_value
                elif entry_flag == TT_UPPER_BOUND and entry_value < beta:
                    beta = entry_value
                if alpha >= beta:
                    return entry_value

        if depth == 0:
            return self._eval_state(player) # leaf node!

        moves = self._generate_moves(player)
        if not moves:
            return -(WIN_SCORE - ply) # no legal moves = loss; -ply prefers shorter losses
        moves = self._order_moves(player, moves, tt_move, ply)

        original_alpha = alpha # remember window for the TT flag below
        best_value = -INFINITY
        best_move = None
        plies_played = self.plies_before_search + ply

        for move in moves:
            saved_hash = self.hash
            self._make_move(player, move)
            immediate_result = self._move_result(player) # did my move immediately win (or uncover a loss)?
            if immediate_result:
                value = immediate_result * (WIN_SCORE - ply - 1) # terminal: no recursion needed
            elif plies_played + 1 >= MAX_PLIES:
                value = 0 # game would hit the ply limit: score as draw
            else:
                value = -self._alpha_beta(_other(player), depth - 1, -beta, -alpha, ply + 1)
            self._unmake_move(player, move, saved_hash)

            if value > best_value:
                best_value = value
                best_move = move
                if value > alpha:
                    alpha = value
                    if alpha >= beta: # alpha-beta cutoff
                        if ply < len(self.killer_moves):
                            first_killer = self.killer_moves[ply][0]
                            if first_killer != move:
                                self.killer_moves[ply] = (move, first_killer)
                        break

        # store to Transposition Table
        flag = TT_EXACT
        if best_value <= original_alpha:
            flag = TT_UPPER_BOUND # fail low = upper bound
        elif best_value >= beta:
            flag = TT_LOWER_BOUND # fail high = lower bound
        self.transposition_table[tt_key] = (depth, flag, best_value, best_move)
        return best_value

    def _search_root(self, player, depth):
        """One iteration at the root: search every root move, update self.best_this_iteration."""
        alpha = -INFINITY
        scores = {}

        for move in self.root_moves: # ordered: previous iteration's best first
            saved_hash = self.hash
            self._make_move(player, move)
            immediate_result = self._move_result(player)
            if immediate_result:
                value = immediate_result * (WIN_SCORE - 1)
            elif self.plies_before_search + 1 >= MAX_PLIES:
                value = 0
            else:
                # first move searches (-INF, +INF) => exact; later moves search (-INF, -alpha)
                # non-improving moves still return a usable fail-low score for reordering
                value = -self._alpha_beta(_other(player), depth - 1, -INFINITY, -alpha, 1)
            self._unmake_move(player, move, saved_hash)

            scores[move] = value
            if value > alpha: # only improving moves get an exact value
                alpha = value
                self.best_this_iteration = (move, value)
                if value >= WIN_SCORE - 1: # proved a forced win: stop early
                    break

        best_move = self.best_this_iteration[0]
        # reorder root_moves so next iteration starts with the best move found
        searched_others = sorted((m for m in self.root_moves if m != best_move and m in scores),
                                 key=lambda m: -scores[m])
        unsearched = [m for m in self.root_moves if m != best_move and m not in scores]
        self.root_moves = [best_move] + searched_others + unsearched

    # entry points

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

                Takes: board, reserves - your own copies of the current position.
                       player, opponent - your player number (1 or 2) and the other one.
                Agent.step in agents/agent.py explains each argument and the time limit.
        """
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        start_time = time.perf_counter()
        self.deadline = start_time + self.time_budget
        plies_before_this_move = 2 * self.moves_made + player - 1 # #plies already played before this move
        self.moves_made += 1

        try:
            chosen = self._start_search(board, reserves, player, plies_before_this_move)
            if chosen is not None:
                source, dest, size = chosen
                move = Move(None if source == FROM_RESERVE else (source // BOARD_SIZE, source % BOARD_SIZE),
                            (dest // BOARD_SIZE, dest % BOARD_SIZE),
                            size)
                if check_move_validity(board, reserves, player, move):
                    return move
        except Exception:
            pass # bug or timeout: fall through to a random move
        return random_move(board, reserves, player)

    def _start_search(self, board, reserves, player, plies_before_search):
        """Iterative deepening from depth 1 until time runs out or a forced result is found."""
        if len(self.transposition_table) > TT_MAX_ENTRIES:
            self.transposition_table.clear() # crude but bounds memory

        self._load_from_board(board, reserves)
        self.plies_before_search = plies_before_search
        self.node_count = 0
        self.killer_moves = [(None, None)] * (MAX_DEPTH + 2)

        moves = self._generate_moves(player)
        if not moves:
            return None
        if len(moves) == 1:
            return moves[0] # forced move: don't waste time searching

        self.root_moves = self._order_moves(player, moves, None, 0)
        chosen_move = self.root_moves[0]

        # max depth for iterative deepening search
        depth = 1
        while depth <= MAX_DEPTH:
            self.best_this_iteration = None
            try:
                self._search_root(player, depth)
            except _TimeUp:
                # because the previous best is searched first, any value in best_this_iteration is proven
                # (depth>1 guard: at depth 1 we've barely ordered, no improvement is meaningful)
                if self.best_this_iteration is not None and depth > 1:
                    chosen_move = self.best_this_iteration[0]
                break
            chosen_move, value = self.best_this_iteration
            self.last_depth = depth
            if abs(value) >= WIN_SCORE - 1000: # forced result found, no point going deeper
                break
            depth += 1

        self.last_nodes = self.node_count
        return chosen_move