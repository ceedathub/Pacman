# drl/framework.py

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P1_DIR = ROOT / "p1_search"
PACPILOT_DIR = ROOT / "pacpilot"

sys.path.insert(0, str(PACPILOT_DIR))
sys.path.insert(0, str(P1_DIR))

from pacman import GameState
from game import Directions
from layout import tryToLoad
from ghostAgents import RandomGhost


def load_layout(name):
    path = P1_DIR / "layouts" / f"{name}.lay"
    board = tryToLoad(str(path))

    if board is None:
        raise FileNotFoundError(path)

    return board