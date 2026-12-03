"""Chạy hàng loạt thí nghiệm và xuất kết quả ra CSV (tái lập được nhờ seed cố định).

    python tools/benchmark.py                  # chạy toàn bộ tools/benchmarks.json
    python tools/benchmark.py --only Corners   # chỉ chạy các lượt có tên chứa "Corners"
    python tools/benchmark.py --list           # liệt kê các lượt
    python tools/benchmark.py --dry-run        # in lệnh, không chạy

Kết quả: results/benchmark_<thời gian>.csv (+ in bảng tóm tắt).
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time

from _common import RESULTS_DIR, ROOT, frameworkEnv, projectDir, requireFramework

sys.path.insert(0, os.path.join(ROOT, 'pacpilot'))
from telemetry import readJsonl  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmarks.json')
FIELDS = ['name', 'kind', 'layout', 'agent', 'args', 'status',
          'path_cost', 'expanded', 'search_seconds',
          'games', 'wins', 'win_rate', 'avg_score',
          'avg_move_ms', 'p95_move_ms', 'max_move_ms',
          'wall_seconds', 'error']

_RE_COST = re.compile(r'Path found with (?:total )?cost(?: of)? (\d+)(?: in ([\d.]+) seconds)?')
_RE_EXPANDED = re.compile(r'Search nodes expanded: (\d+)')
_RE_AVG = re.compile(r'Average Score:\s*(-?[\d.]+)')
_RE_WINRATE = re.compile(r'Win Rate:\s*(\d+)/(\d+)\s*\(([\d.]+)\)')


def parseOutput(text):
    """Trích số liệu từ stdout của pacman.py."""
    out = {}
    m = _RE_COST.search(text)
    if m:
        out['path_cost'] = int(m.group(1))
        if m.group(2) is not None:
            out['search_seconds'] = float(m.group(2))
    m = _RE_EXPANDED.search(text)
    if m:
        out['expanded'] = int(m.group(1))
    m = _RE_AVG.search(text)
    if m:
        out['avg_score'] = float(m.group(1))
    m = _RE_WINRATE.search(text)
    if m:
        out['wins'] = int(m.group(1))
        out['games'] = int(m.group(2))
        out['win_rate'] = float(m.group(3))
    return out


def summarizeTelemetry(records):
    if not records:
        return {}
    moves = sum(r['moves'] for r in records)
    avg = sum(r['avg_ms'] * r['moves'] for r in records) / moves if moves else 0.0
    return {'avg_move_ms': round(avg, 3),
            'p95_move_ms': max(r['p95_ms'] for r in records),
            'max_move_ms': max(r['max_ms'] for r in records)}


def errorSummary(proc):
    """Một dòng mô tả lỗi: ưu tiên thông báo 'Method not implemented' của framework."""
    for line in proc.stdout.splitlines():
        if 'Method not implemented' in line:
            return line.strip(' *')[:200]
    for text in (proc.stderr, proc.stdout):
        lines = [l for l in text.strip().splitlines() if l.strip()]
        if lines:
            return lines[-1][:200]
    return 'exit code %d' % proc.returncode


def buildCommand(run):
    cmd = [sys.executable, 'pacman.py', '-l', run['layout'], '-q']
    if run['kind'] == 'game':
        agentArgs = 'inner=%s' % run['agent'] + (',' + run['args'] if run.get('args') else '')
        cmd += ['-p', 'TelemetryAgent', '-a', agentArgs, '-n', str(run.get('n', 1)), '-f']
    else:
        cmd += ['-p', run['agent']]
        if run.get('args'):
            cmd += ['-a', run['args']]
    cmd += run.get('extra', [])
    return cmd


def runOne(run, timeout):
    row = {k: run.get(k, '') for k in ('name', 'kind', 'layout', 'agent', 'args')}
    cwd = requireFramework(run['project'])
    fd, logPath = tempfile.mkstemp(prefix='pacpilot_', suffix='.jsonl')
    os.close(fd)
    os.remove(logPath)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(buildCommand(run), cwd=cwd, capture_output=True, text=True,
                              timeout=run.get('timeout', timeout),
                              env=frameworkEnv({'PACPILOT_TELEMETRY': logPath}))
        text = proc.stdout + '\n' + proc.stderr
        row.update(parseOutput(text))
        row.update(summarizeTelemetry(readJsonl(logPath)))
        if proc.returncode != 0:
            row['status'] = 'error'
            row['error'] = errorSummary(proc)
        else:
            row['status'] = 'ok'
    except subprocess.TimeoutExpired:
        row['status'] = 'timeout'
    finally:
        if os.path.exists(logPath):
            os.remove(logPath)
    row['wall_seconds'] = round(time.perf_counter() - t0, 2)
    return row


def loadRuns(only=None, config=CONFIG):
    with open(config, encoding='utf-8') as f:
        runs = json.load(f)['runs']
    if only:
        runs = [r for r in runs if any(o.lower() in r['name'].lower() for o in only)]
    return runs


def printTable(rows):
    cols = ['name', 'status', 'path_cost', 'expanded', 'win_rate', 'avg_score', 'avg_move_ms', 'wall_seconds']
    widths = {c: max(len(c), *(len(str(r.get(c, ''))) for r in rows)) for c in cols}
    print('  '.join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print('  '.join(str(r.get(c, '')).ljust(widths[c]) for c in cols))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', nargs='*', help='chỉ chạy các lượt có tên chứa chuỗi này')
    parser.add_argument('--config', default=CONFIG, help='file JSON mô tả các lượt chạy')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--timeout', type=int, default=300, help='giây cho mỗi lượt (mặc định 300)')
    parser.add_argument('-o', '--output', help='đường dẫn CSV (mặc định results/benchmark_<time>.csv)')
    opts = parser.parse_args(argv)

    runs = loadRuns(opts.only, opts.config)
    if opts.list or opts.dry_run:
        for r in runs:
            line = r['name']
            if opts.dry_run:
                line += '\n    (cd %s) %s' % (os.path.relpath(projectDir(r['project']), ROOT),
                                             ' '.join(buildCommand(r)))
            print(line)
        return 0

    rows = []
    for i, run in enumerate(runs, 1):
        print('[%d/%d] %s ...' % (i, len(runs), run['name']), flush=True)
        rows.append(runOne(run, opts.timeout))
        print('    -> %s' % rows[-1]['status'] + (': ' + rows[-1]['error'] if rows[-1].get('error') else ''))

    out = opts.output or os.path.join(RESULTS_DIR, 'benchmark_%s.csv' % time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, '') for k in FIELDS})
    print()
    printTable(rows)
    print('\nĐã ghi %s' % os.path.relpath(out, ROOT))
    return 0 if all(r['status'] == 'ok' for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
