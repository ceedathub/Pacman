"""Vẽ biểu đồ từ CSV của benchmark.py để đưa vào báo cáo.

    python tools/plot_results.py results/benchmark_20261210_101500.csv

Xuất: <tên csv>_expanded.png (số nút mở rộng, thang log) và
<tên csv>_games.png (tỷ lệ thắng + điểm trung bình), nếu có dữ liệu tương ứng.
"""

import argparse
import csv
import os
import sys


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def loadRows(path):
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv')
    opts = parser.parse_args(argv)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = loadRows(opts.csv)
    base = os.path.splitext(opts.csv)[0]

    search = [r for r in rows if r['kind'] == 'search' and _num(r['expanded']) is not None]
    if search:
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(search) + 1.2))
        names = [r['name'] for r in search]
        vals = [_num(r['expanded']) for r in search]
        bars = ax.barh(names, vals, color='#4C72B0')
        ax.set_xscale('log')
        ax.invert_yaxis()
        ax.set_xlabel('Số nút mở rộng (thang log)')
        for bar, r in zip(bars, search):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2,
                    '  %d (cost %s)' % (_num(r['expanded']), r['path_cost'] or '?'),
                    va='center', fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(base + '_expanded.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('Đã ghi %s_expanded.png' % base)

    games = [r for r in rows if r['kind'] == 'game' and _num(r['win_rate']) is not None]
    if games:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 0.4 * len(games) + 1.2), sharey=True)
        names = [r['name'] for r in games]
        ax1.barh(names, [100 * _num(r['win_rate']) for r in games], color='#55A868')
        ax1.set_xlim(0, 100)
        ax1.set_xlabel('Tỷ lệ thắng (%)')
        ax1.invert_yaxis()
        ax2.barh(names, [_num(r['avg_score']) or 0 for r in games], color='#C44E52')
        ax2.set_xlabel('Điểm trung bình')
        for ax in (ax1, ax2):
            ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(base + '_games.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print('Đã ghi %s_games.png' % base)

    if not search and not games:
        print('CSV không có dòng nào đủ dữ liệu để vẽ.')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
