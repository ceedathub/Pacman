"""Vẽ bản đồ nhiệt các ô được mở rộng của một thuật toán tìm kiếm.

    python tools/heatmap.py -l bigMaze -f bfs
    python tools/heatmap.py -l bigMaze -f astar -H manhattanHeuristic
    python tools/heatmap.py -l mediumCorners -p CornersProblem -f astar -H cornersHeuristic
    python tools/heatmap.py -l trickySearch -p FoodSearchProblem -f astar -H foodHeuristic -o results/tricky.png

Màu càng đậm = ô đó được mở rộng càng nhiều lần (với Corners/Food, một ô có thể
thuộc nhiều trạng thái khác nhau). Có matplotlib thì xuất PNG, không có thì in ASCII.
"""

import argparse
import inspect
import os
import sys

from _common import RESULTS_DIR, ROOT

ASCII_SHADES = ' .:-=+*#%@'


def renderAscii(walls, counts, path=None):
    """Chuỗi ASCII: '█' là tường, ký tự đậm dần theo số lần mở rộng, 'o' là đường đi."""
    path = set(path or [])
    peak = max(counts.values()) if counts else 1
    lines = []
    for y in range(walls.height - 1, -1, -1):          # framework: y = 0 ở dưới cùng
        row = []
        for x in range(walls.width):
            if walls[x][y]:
                row.append('█')
            elif (x, y) in path:
                row.append('o')
            else:
                c = counts.get((x, y), 0)
                idx = 0 if c == 0 else 1 + int((len(ASCII_SHADES) - 2) * (c - 1) / max(1, peak - 1))
                row.append(ASCII_SHADES[idx])
        lines.append(''.join(row))
    return '\n'.join(lines)


def renderPng(walls, counts, outPath, title='', path=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    data = np.full((walls.height, walls.width), np.nan)
    for x in range(walls.width):
        for y in range(walls.height):
            if not walls[x][y]:
                data[walls.height - 1 - y, x] = counts.get((x, y), 0)
    wallMask = np.array([[1.0 if walls[x][walls.height - 1 - r] else np.nan
                          for x in range(walls.width)] for r in range(walls.height)])

    fig, ax = plt.subplots(figsize=(max(4, walls.width * 0.28), max(3, walls.height * 0.28)))
    peak = max(counts.values()) if counts else 1
    im = ax.imshow(np.ma.masked_where(np.isnan(data) | (data == 0), data), cmap='Reds',
                   vmin=0, vmax=max(peak, 1), interpolation='nearest')
    ax.imshow(wallMask, cmap='Blues', vmin=0, vmax=1.4, interpolation='nearest')
    if path:
        xs = [p[0] for p in path]
        ys = [walls.height - 1 - p[1] for p in path]
        ax.plot(xs, ys, color='gold', linewidth=1.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='số lần mở rộng')
    os.makedirs(os.path.dirname(os.path.abspath(outPath)), exist_ok=True)
    fig.savefig(outPath, dpi=150, bbox_inches='tight')
    plt.close(fig)


def pathCells(start, actions):
    from game import Actions
    x, y = start
    cells = [(x, y)]
    for a in actions or []:
        dx, dy = Actions.directionToVector(a)
        x, y = int(x + dx), int(y + dy)
        cells.append((x, y))
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-l', '--layout', required=True)
    parser.add_argument('-p', '--problem', default='PositionSearchProblem')
    parser.add_argument('-f', '--fn', default='bfs', help='hàm tìm kiếm trong search.py (bfs, ucs, astar, ...)')
    parser.add_argument('-H', '--heuristic', help='tên heuristic (chỉ dùng khi hàm nhận heuristic)')
    parser.add_argument('-o', '--output', help='file PNG (mặc định results/heatmap_<layout>_<fn>.png)')
    parser.add_argument('--ascii', action='store_true', help='chỉ in ASCII, không vẽ PNG')
    opts = parser.parse_args(argv)

    from _framework import loadFunction, loadProblem
    sys.path.insert(0, os.path.join(ROOT, 'pacpilot'))
    from telemetry import instrumentProblem, positionOf

    gameState, problem = loadProblem(opts.layout, opts.problem)
    searchFn = loadFunction(opts.fn)
    stats = instrumentProblem(problem)
    if opts.heuristic:
        if 'heuristic' not in inspect.signature(searchFn).parameters:
            raise SystemExit('Hàm %s không nhận tham số heuristic' % opts.fn)
        actions = searchFn(problem, heuristic=loadFunction(opts.heuristic))
    else:
        actions = searchFn(problem)
    cost = problem.getCostOfActions(actions) if actions is not None else None
    path = pathCells(positionOf(problem.getStartState()), actions)

    title = '%s | %s%s | cost=%s | expanded=%d | %.2fs' % (
        opts.layout, opts.fn, '+' + opts.heuristic if opts.heuristic else '',
        cost, stats.expanded, stats.elapsed())
    print(title)
    walls = gameState.getWalls()
    counts = dict(stats.expandedByCell)
    if opts.ascii:
        print(renderAscii(walls, counts, path))
        return 0
    out = opts.output or os.path.join(
        RESULTS_DIR, 'heatmap_%s_%s%s.png' % (opts.layout, opts.fn, '_' + opts.heuristic if opts.heuristic else ''))
    try:
        renderPng(walls, counts, out, title, path)
        print('Đã ghi %s' % os.path.relpath(out, ROOT))
    except ImportError:
        print('(Chưa cài matplotlib — in ASCII thay thế)\n')
        print(renderAscii(walls, counts, path))
    return 0


if __name__ == '__main__':
    sys.exit(main())
