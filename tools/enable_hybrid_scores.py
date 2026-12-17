"""Expose the existing HeuristicAgent's scores without changing its decisions."""
import ast
from pathlib import Path


def main():
    path = Path(__file__).resolve().parents[1] / "p1_search" / "searchAgents.py"
    original = path.read_bytes()
    # Preserve Windows CRLF if present.
    newline = "\r\n" if b"\r\n" in original else "\n"
    source = original.decode("utf-8").replace("\r\n", "\n")
    marker = "class HeuristicAgent(Agent):"
    if source.count(marker) != 1:
        raise SystemExit("HeuristicAgent class not found uniquely; no files changed.")
    before, after = source.split(marker, 1)

    # Restrict replacement to HeuristicAgent, not other agents.
    lines = after.splitlines(keepends=True)
    end = next(
        (i for i, line in enumerate(lines) if line.startswith(("class ", "def "))),
        len(lines),
    )
    section, rest = "".join(lines[:end]), "".join(lines[end:])
    old_header = "    def getAction(self, state):\n"
    old_return = "        return max(state.getLegalActions(0), key=evaluate)"
    new_header = (
        "    def score_actions(self, state):\n"
        '        """Return {action: (survival, heuristic value)}; call once per move."""\n'
    )
    new_return = (
        "        return {action: evaluate(action)\n"
        "                for action in state.getLegalActions(0)}\n\n"
        "    def getAction(self, state):\n"
        "        scores = self.score_actions(state)\n"
        "        return max(scores, key=scores.get)"
    )

    if new_header in section and new_return in section:
        print("Heuristic score interface already enabled.")
        return
    if section.count(old_header) != 1 or section.count(old_return) != 1:
        raise SystemExit("HeuristicAgent differs from the reviewed ZIP; no files changed.")
    updated = before + marker + section.replace(old_header, new_header, 1).replace(
        old_return, new_return, 1
    ) + rest
    ast.parse(updated)
    path.write_bytes(updated.replace("\n", newline).encode("utf-8"))
    print("Enabled HeuristicAgent.score_actions(); original action selection preserved.")


if __name__ == "__main__":
    main()
