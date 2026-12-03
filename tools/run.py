"""Chạy pacman.py / autograder.py của một project với PYTHONPATH đã cấu hình sẵn.

Ví dụ:
    python tools/run.py p1 -- -l mediumMaze -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
    python tools/run.py p2 -- -p TelemetryAgent -a inner=AlphaBetaAgent,depth=3 -l smallClassic
    python tools/run.py p1 --autograder -- -q q4
"""

import argparse
import subprocess
import sys

from _common import frameworkEnv, requireFramework


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='Tham số cho pacman.py / autograder.py đặt sau dấu --')
    parser.add_argument('project', choices=['p1', 'p2'])
    parser.add_argument('--autograder', action='store_true', help='chạy autograder.py thay vì pacman.py')
    argv = list(sys.argv[1:] if argv is None else argv)
    # Mọi thứ sau '--' được chuyển nguyên cho pacman.py / autograder.py
    if '--' in argv:
        cut = argv.index('--')
        argv, args = argv[:cut], argv[cut + 1:]
    else:
        args = []
    opts = parser.parse_args(argv)
    cwd = requireFramework(opts.project)
    script = 'autograder.py' if opts.autograder else 'pacman.py'
    return subprocess.call([sys.executable, script] + args, cwd=cwd, env=frameworkEnv())


if __name__ == '__main__':
    sys.exit(main())
