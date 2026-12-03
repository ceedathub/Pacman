"""Đường dẫn và tiện ích dùng chung cho các script trong tools/."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PACPILOT_DIR = os.path.join(ROOT, 'pacpilot')
RESULTS_DIR = os.path.join(ROOT, 'results')
PROJECT_DIRS = {
    'p1': os.path.join(ROOT, 'p1_search'),
    'p2': os.path.join(ROOT, 'p2_multiagent'),
}


def projectDir(project):
    try:
        return PROJECT_DIRS[project]
    except KeyError:
        raise SystemExit('Project phải là một trong: %s' % ', '.join(PROJECT_DIRS))


def requireFramework(project):
    """Thoát với hướng dẫn rõ ràng nếu framework CS188 chưa được giải nén."""
    d = projectDir(project)
    if not os.path.exists(os.path.join(d, 'pacman.py')):
        raise SystemExit(
            'Chưa có framework CS188 trong %s.\n'
            'Hãy giải nén %s vào thư mục này (xem %s).'
            % (os.path.relpath(d, ROOT),
               'search.zip' if project == 'p1' else 'multiagent.zip',
               os.path.relpath(os.path.join(d, 'README.md'), ROOT)))
    return d


def frameworkEnv(extra=None):
    """Biến môi trường để pacman.py tìm thấy các module trong pacpilot/."""
    env = dict(os.environ)
    parts = [PACPILOT_DIR] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
    env['PYTHONPATH'] = os.pathsep.join(parts)
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    if extra:
        env.update(extra)
    return env


def enterFramework(project):
    """Dùng khi import trực tiếp framework trong cùng tiến trình (heatmap, kiểm tra heuristic)."""
    d = requireFramework(project)
    os.chdir(d)  # layout.getLayout() đọc 'layouts/' theo thư mục hiện tại
    for p in (PACPILOT_DIR, d):
        if p not in sys.path:
            sys.path.insert(0, p)
    return d
