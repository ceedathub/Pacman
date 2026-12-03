"""Kiểm tra một heuristic có admissible và consistent hay không, bằng thực nghiệm.

    python tools/heuristic_check.py -l mediumCorners -p CornersProblem -H cornersHeuristic
    python tools/heuristic_check.py -l trickySearch  -p FoodSearchProblem -H foodHeuristic --samples 50

Cách kiểm tra (độc lập với search.py của nhóm, tự có UCS riêng):
  * Consistency: duyệt BFS tối đa --max-states trạng thái; với mọi cạnh s -c-> s'
    phải có h(s) <= c + h(s').
  * Goal: h(goal) == 0 và h(s) >= 0.
  * Admissibility: lấy ngẫu nhiên --samples trạng thái, tính chi phí thật h*(s)
    bằng UCS và kiểm tra h(s) <= h*(s).
Không tìm thấy vi phạm KHÔNG phải là chứng minh — nhưng tìm thấy thì chắc chắn sai.
"""

import argparse
import heapq
import itertools
import random
import sys
from collections import deque

EPS = 1e-9


def exploreStates(problem, maxStates):
    """BFS từ trạng thái đầu; trả về (danh sách trạng thái, dict trạng thái -> [(succ, cost)])."""
    start = problem.getStartState()
    order, succs = [start], {}
    seen = {start}
    queue = deque([start])
    while queue and len(succs) < maxStates:
        s = queue.popleft()
        succs[s] = [(t, c) for t, _a, c in problem.getSuccessors(s)]
        for t, _c in succs[s]:
            if t not in seen:
                seen.add(t)
                order.append(t)
                queue.append(t)
    return order, succs


def trueCost(problem, start, limit):
    """Chi phí tối ưu từ `start` tới đích bằng UCS; None nếu vượt `limit` nút."""
    counter = itertools.count()
    frontier = [(0, next(counter), start)]
    best = {start: 0}
    expanded = 0
    while frontier:
        g, _, s = heapq.heappop(frontier)
        if g > best.get(s, float('inf')):
            continue
        if problem.isGoalState(s):
            return g
        expanded += 1
        if expanded > limit:
            return None
        for t, _a, c in problem.getSuccessors(s):
            ng = g + c
            if ng < best.get(t, float('inf')):
                best[t] = ng
                heapq.heappush(frontier, (ng, next(counter), t))
    return float('inf')


def checkHeuristic(problem, heuristic, maxStates=2000, samples=100, ucsLimit=200000, seed=0):
    states, succs = exploreStates(problem, maxStates)
    h = {}

    def H(s):
        if s not in h:
            h[s] = heuristic(s, problem)
        return h[s]

    report = {'states_checked': len(succs), 'edges_checked': 0,
              'negative': [], 'goal_nonzero': [], 'inconsistent': [],
              'inadmissible': [], 'admissibility_samples': 0, 'skipped_samples': 0}

    for s, edges in succs.items():
        hs = H(s)
        if hs < -EPS:
            report['negative'].append((s, hs))
        if problem.isGoalState(s) and abs(hs) > EPS:
            report['goal_nonzero'].append((s, hs))
        for t, c in edges:
            report['edges_checked'] += 1
            if hs > c + H(t) + EPS:
                report['inconsistent'].append((s, t, hs, c, H(t)))

    rng = random.Random(seed)
    pool = list(succs)
    for s in rng.sample(pool, min(samples, len(pool))):
        hstar = trueCost(problem, s, ucsLimit)
        if hstar is None:
            report['skipped_samples'] += 1
            continue
        report['admissibility_samples'] += 1
        if H(s) > hstar + EPS:
            report['inadmissible'].append((s, H(s), hstar))
    report['ok'] = not (report['negative'] or report['goal_nonzero']
                        or report['inconsistent'] or report['inadmissible'])
    return report


def _short(state):
    text = str(state).replace('\n', ' ')
    return text if len(text) <= 80 else text[:77] + '...'


def printReport(report, limit=5):
    print('Đã kiểm tra %d trạng thái, %d cạnh, %d mẫu admissibility (bỏ qua %d mẫu quá lớn).'
          % (report['states_checked'], report['edges_checked'],
             report['admissibility_samples'], report['skipped_samples']))
    sections = [('negative', 'h(s) < 0', lambda v: 'h=%s tại %s' % (v[1], _short(v[0]))),
                ('goal_nonzero', 'h(goal) != 0', lambda v: 'h=%s tại %s' % (v[1], _short(v[0]))),
                ('inconsistent', 'vi phạm consistency h(s) <= c + h(s\')',
                 lambda v: 'h(s)=%s > %s + %s   s=%s' % (v[2], v[3], v[4], _short(v[0]))),
                ('inadmissible', 'vi phạm admissibility h(s) <= h*(s)',
                 lambda v: 'h=%s > h*=%s   s=%s' % (v[1], v[2], _short(v[0])))]
    for key, title, fmt in sections:
        items = report[key]
        if items:
            print('\n[LỖI] %s: %d trường hợp' % (title, len(items)))
            for v in items[:limit]:
                print('   ' + fmt(v))
    print('\nKẾT QUẢ: %s' % ('KHÔNG phát hiện vi phạm' if report['ok'] else 'CÓ vi phạm'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-l', '--layout', required=True)
    parser.add_argument('-p', '--problem', default='PositionSearchProblem')
    parser.add_argument('-H', '--heuristic', required=True)
    parser.add_argument('--max-states', type=int, default=2000)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--ucs-limit', type=int, default=200000)
    parser.add_argument('--seed', type=int, default=0)
    opts = parser.parse_args(argv)

    from _framework import loadFunction, loadProblem
    _gs, problem = loadProblem(opts.layout, opts.problem)
    heuristic = loadFunction(opts.heuristic)
    report = checkHeuristic(problem, heuristic, opts.max_states, opts.samples, opts.ucs_limit, opts.seed)
    printReport(report)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
