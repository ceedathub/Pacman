"""Agent bọc (wrapper) để đo thời gian mỗi nước đi và ghi kết quả từng ván.

Tên file kết thúc bằng `gents.py` nên `pacman.py` tự tìm thấy agent này khi
thư mục `pacpilot/` nằm trong PYTHONPATH (tools/run.py và tools/benchmark.py
tự lo việc đó).

Ví dụ:
    python tools/run.py p2 -- -p TelemetryAgent \
        -a inner=ExpectimaxAgent,evalFn=better,depth=2 -l mediumClassic -n 10 -q

Mọi tham số -a khác `inner` được chuyển nguyên cho agent bên trong.
Kết quả mỗi ván được ghi vào file JSONL ở biến môi trường PACPILOT_TELEMETRY
(mặc định: results/telemetry.jsonl).
"""

import importlib
import os
import sys

from game import Agent

from telemetry import MoveTimer, appendJsonl

_DEFAULT_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '..', 'results', 'telemetry.jsonl')


def _findAgentClass(name):
    """Tìm class agent tên `name` trong các file *gents.py trên sys.path."""
    seen = set()
    for directory in ['.'] + sys.path:
        if not directory or not os.path.isdir(directory):
            continue
        for fname in sorted(os.listdir(directory)):
            if not fname.endswith('gents.py') or fname == 'pacpilotAgents.py':
                continue
            modname = fname[:-3]
            if modname in seen:
                continue
            seen.add(modname)
            try:
                module = importlib.import_module(modname)
            except ImportError:
                continue
            if hasattr(module, name):
                return getattr(module, name)
    raise Exception('Không tìm thấy agent %s trong các file *Agents.py' % name)


class TelemetryAgent(Agent):
    def __init__(self, inner='ExpectimaxAgent', index=0, **innerArgs):
        Agent.__init__(self, index)
        self.innerName = inner
        self.innerArgs = dict(innerArgs)
        self.inner = _findAgentClass(inner)(**innerArgs)
        self.timer = MoveTimer()
        self.logPath = os.environ.get('PACPILOT_TELEMETRY', _DEFAULT_LOG)
        self.gameIndex = 0

    def registerInitialState(self, state):
        self.timer.reset()
        if hasattr(self.inner, 'registerInitialState'):
            self.inner.registerInitialState(state)

    def getAction(self, state):
        return self.timer.time(self.inner.getAction, state)

    def final(self, state):
        """game.py gọi hàm này khi một ván kết thúc."""
        if hasattr(self.inner, 'final'):
            self.inner.final(state)
        record = {'agent': self.innerName,
                  'args': self.innerArgs,
                  'game': self.gameIndex,
                  'win': bool(state.isWin()),
                  'score': state.getScore()}
        record.update(self.timer.summary())
        appendJsonl(self.logPath, record)
        self.gameIndex += 1
        self.timer.reset()
