"""Reproducible HeuristicAgent evaluation. Run from the project root."""
import argparse
import csv
from pathlib import Path
import random
import statistics
import time

from _common import enterFramework


class MoveLimit(Exception):
    pass


def play(layout, seed, limit):
    import pacman
    import textDisplay
    from ghostAgents import RandomGhost
    from searchAgents import HeuristicAgent

    random.seed(seed)
    times = []

    class TimedAgent(HeuristicAgent):
        def getAction(self, state):
            if len(times) >= limit:
                raise MoveLimit
            start = time.perf_counter_ns()
            action = super().getAction(state)
            times.append((time.perf_counter_ns() - start) / 1e6)
            return action

    ghosts = [RandomGhost(i + 1) for i in range(layout.getNumGhosts())]
    rules = pacman.ClassicGameRules()
    game = rules.newGame(layout, TimedAgent(), ghosts, textDisplay.NullGraphics(), True, False)
    try:
        game.run()
        result = 'win' if game.state.isWin() else 'loss'
    except MoveLimit:
        result = 'limit'
    return [seed, result, int(game.state.getScore()), len(times), round(statistics.mean(times), 5)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layouts', nargs='+', default=['smallClassic', 'mediumClassic', 'trickyClassic'])
    parser.add_argument('--games', type=int, default=100)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('-o', default='results/seeds.csv')
    args = parser.parse_args()
    if min(args.limit, args.games) < 1:
        parser.error('games and limit must be positive')
    out = Path(args.o).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    enterFramework('p1')
    import layout

    with out.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['layout', 'seed', 'result', 'score', 'moves', 'avg_move_ms'])
        for name in args.layouts:
            board = layout.getLayout(name)
            if board is None:
                parser.error('Unknown layout ' + name)
            rows = []
            for seed in range(args.first, args.first + args.games):
                row = play(board, seed, args.limit)
                writer.writerow([name] + row)
                rows.append(row)
            stream.flush()
            print(name, 'wins', sum(r[1] == 'win' for r in rows), '/', args.games,
                  'limits', sum(r[1] == 'limit' for r in rows),
                  'avg score', statistics.mean(r[2] for r in rows), flush=True)


if __name__ == '__main__':
    main()
