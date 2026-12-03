"""Nạp layout / bài toán / heuristic / hàm tìm kiếm từ framework CS188 (project p1)."""

from _common import enterFramework


def loadProblem(layoutName, problemName):
    enterFramework('p1')
    import layout
    import pacman
    import searchAgents

    lay = layout.getLayout(layoutName)
    if lay is None:
        raise SystemExit('Không tìm thấy layout "%s"' % layoutName)
    gameState = pacman.GameState()
    gameState.initialize(lay, 0)
    if not hasattr(searchAgents, problemName):
        raise SystemExit('searchAgents.py không có bài toán "%s"' % problemName)
    cls = getattr(searchAgents, problemName)
    if problemName == 'PositionSearchProblem':
        problem = cls(gameState, warn=False, visualize=False)
    else:
        problem = cls(gameState)
    return gameState, problem


def loadFunction(name):
    """Tìm hàm theo tên trong searchAgents.py rồi search.py (heuristic hoặc thuật toán)."""
    import search
    import searchAgents
    for module in (searchAgents, search):
        if hasattr(module, name):
            return getattr(module, name)
    raise SystemExit('Không tìm thấy hàm "%s" trong searchAgents.py hoặc search.py' % name)
