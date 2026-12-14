# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

from collections import deque

import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:

    print("Start:", problem.getStartState())
    print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    print("Start's successors:", problem.getSuccessors(problem.getStartState()))
    """
    return _search(problem, "dfs")

def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    start = problem.getStartState()
    queue = deque([(start, None)])
    seen = {start}
    while queue:
        state, path = queue.popleft()
        if problem.isGoalState(state):
            return _unwind(path)
        for child, action, _ in problem.getSuccessors(state):
            # With unit costs, first discovery already gives a shortest path.
            if child not in seen:
                seen.add(child)
                queue.append((child, (action, path)))
    return []

def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    return _search(problem, "ucs")

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    return _search(problem, "astar", heuristic)


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch

def greedyBestFirstSearch(problem, heuristic=nullHeuristic):
    return _search(problem, "greedy", heuristic)


greedy = greedyBestFirstSearch


def _unwind(path):
    actions = []
    while path is not None:
        action, path = path
        actions.append(action)
    return actions[::-1]


def _search(problem, mode, heuristic=nullHeuristic):
    """Use immutable parent links so reopening a state preserves prior paths."""
    weighted = mode in ("ucs", "astar")
    frontier = util.Stack() if mode == "dfs" else util.PriorityQueue()
    start = problem.getStartState()
    best = {start: 0}
    closed = set()

    def push(state, cost, path):
        item = (state, cost, path)
        if mode == "dfs":
            frontier.push(item)
        else:
            priority = cost if weighted else 0
            if mode != "ucs":
                priority += heuristic(state, problem)
            frontier.push(item, priority)

    push(start, 0, None)
    while not frontier.isEmpty():
        state, cost, path = frontier.pop()
        if weighted:
            if cost > best[state]:
                continue
        elif state in closed:
            continue
        else:
            closed.add(state)
        if problem.isGoalState(state):
            return _unwind(path)
        for child, action, step in problem.getSuccessors(state):
            new_cost = cost + step
            if weighted:
                if new_cost >= best.get(child, float("inf")):
                    continue
                best[child] = new_cost
            elif child in closed:
                continue
            push(child, new_cost, (action, path))
    return []
