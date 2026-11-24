#!/usr/bin/env python3
"""Emulates the kaggle-environments observation loop for a chess agent.

Kaggle calls the submission's main.py as a module whose last defined function
(`a` in linrock's main.py) is invoked once per move with an observation object:
    obs.board                       current FEN
    obs.lastMove                    opponent's last move (uci) or None
    obs.mark                        "white" | "black"
    obs.remainingOverageTime        our remaining clock (seconds)
    obs.opponentRemainingOverageTime

This driver loads a submission's main.py and replays that exact protocol,
reading observations as JSON lines on stdin and writing the chosen move as a
JSON line on stdout. Runs inside the minifish-kaggle container where the
submission has been extracted to /kaggle_simulations/agent/.

Usage:  python3 agent_driver.py [path/to/agent/dir]
Protocol (one JSON object per line on stdin):
  {"board": "<fen>", "lastMove": "e2e4"|null, "mark": "white",
   "remainingOverageTime": 9.4, "opponentRemainingOverageTime": 8.7}
Response on stdout:  {"move": "<uci>"}
Lines starting with '#' on stdout are agent logs (main.py prints freely).
"""
import json
import os
import sys
import types
import contextlib

AGENT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/kaggle_simulations/agent"


class Obs:
    def __init__(self, d):
        self.board = d["board"]
        # Kaggle sends "" (not null) when there is no previous move; main.py
        # relies on that (None == None would wrongly match its ponder state).
        self.lastMove = d.get("lastMove") or ""
        self.mark = d["mark"]
        self.remainingOverageTime = d["remainingOverageTime"]
        self.opponentRemainingOverageTime = d["opponentRemainingOverageTime"]


class PrefixedOut:
    """Redirect agent prints to stdout with a '#' prefix so they don't
    collide with protocol lines."""
    def __init__(self, raw):
        self.raw = raw
        self.buf = ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.raw.write("# " + line + "\n")

    def flush(self):
        self.raw.flush()


def main():
    os.chdir(AGENT_DIR)
    raw_out = sys.stdout
    agent_out = PrefixedOut(raw_out)

    # Load the submission's main.py with prints redirected.
    src = open(os.path.join(AGENT_DIR, "main.py")).read()
    mod = types.ModuleType("agent_main")
    mod.__dict__["__file__"] = os.path.join(AGENT_DIR, "main.py")
    with contextlib.redirect_stdout(agent_out):
        exec(compile(src, "main.py", "exec"), mod.__dict__)

    # Kaggle convention: the last callable defined in main.py is the agent.
    agent_fn = None
    for name, val in mod.__dict__.items():
        if callable(val) and getattr(val, "__module__", None) == "agent_main":
            agent_fn = val
    assert agent_fn is not None, "no agent function found in main.py"

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        obs = Obs(json.loads(line))
        with contextlib.redirect_stdout(agent_out):
            move = agent_fn(obs)
        agent_out.flush()
        raw_out.write(json.dumps({"move": move}) + "\n")
        raw_out.flush()


if __name__ == "__main__":
    main()
