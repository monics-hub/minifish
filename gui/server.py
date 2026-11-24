#!/usr/bin/env python3
"""Minimal web GUI for playing against minifish and watching bot-vs-bot games.

  python3 gui/server.py [--port 8000] [--engine1 CMD] [--engine2 CMD]

Then open http://localhost:8000
 - "Play as White/Black": you vs engine1.
 - "Bot match": engine1 vs engine2 under Kaggle clocks (10s + 0.1s simple delay).

Engine commands default to the locally built binary; point them at
harness/run_engine.sh to play against the Kaggle-constrained container.
Only dependency: pip install chess
"""
import argparse
import json
import os
import shlex
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.engine

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ENGINE = os.path.join(ROOT, "..", "src", "stockfish")

GAMES = {}
LOCK = threading.Lock()


class Game:
    def __init__(self, mode, human_color, engine1_cmd, engine2_cmd, movetime, kaggle_clock):
        self.id = uuid.uuid4().hex[:12]
        self.mode = mode  # "human" | "bots"
        self.human_color = chess.WHITE if human_color == "white" else chess.BLACK
        self.board = chess.Board()
        self.movetime = movetime
        self.kaggle_clock = kaggle_clock
        self.clocks = {chess.WHITE: 10.0, chess.BLACK: 10.0}
        self.delay = 0.1
        self.thinking = False
        self.result = None
        self.reason = None
        self.lock = threading.Lock()
        self.engines = {}
        if mode == "human":
            bot_color = not self.human_color
            self.engines[bot_color] = chess.engine.SimpleEngine.popen_uci(
                shlex.split(engine1_cmd))
        else:
            self.engines[chess.WHITE] = chess.engine.SimpleEngine.popen_uci(
                shlex.split(engine1_cmd))
            self.engines[chess.BLACK] = chess.engine.SimpleEngine.popen_uci(
                shlex.split(engine2_cmd))

    def limit(self):
        if self.kaggle_clock:
            return chess.engine.Limit(
                white_clock=max(self.clocks[chess.WHITE], 0.001),
                black_clock=max(self.clocks[chess.BLACK], 0.001),
                white_inc=0, black_inc=0)
        return chess.engine.Limit(time=self.movetime / 1000.0)

    def check_over(self):
        outcome = self.board.outcome(claim_draw=True)
        if outcome:
            self.result = {chess.WHITE: "1-0", chess.BLACK: "0-1", None: "1/2-1/2"}[outcome.winner]
            self.reason = outcome.termination.name.lower().replace("_", " ")
        return self.result is not None

    def engine_move(self):
        stm = self.board.turn
        self.thinking = True
        try:
            t0 = time.monotonic()
            res = self.engines[stm].play(self.board, self.limit())
            elapsed = time.monotonic() - t0
            if self.kaggle_clock:
                self.clocks[stm] -= max(0.0, elapsed - self.delay)
                if self.clocks[stm] < 0:
                    self.result = "0-1" if stm == chess.WHITE else "1-0"
                    self.reason = "time forfeit"
                    return
            if res.move and res.move in self.board.legal_moves:
                self.board.push(res.move)
                self.check_over()
            else:
                self.result = "0-1" if stm == chess.WHITE else "1-0"
                self.reason = "illegal move"
        finally:
            self.thinking = False

    def bots_loop(self):
        while self.result is None:
            self.engine_move()

    def state(self):
        hist = []
        b = chess.Board()
        for mv in self.board.move_stack:
            hist.append(b.san(mv))
            b.push(mv)
        return {
            "id": self.id,
            "mode": self.mode,
            "fen": self.board.fen(),
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "human_color": "white" if self.human_color == chess.WHITE else "black",
            "legal": [m.uci() for m in self.board.legal_moves],
            "last_move": self.board.peek().uci() if self.board.move_stack else None,
            "history": hist,
            "clocks": {"white": round(self.clocks[chess.WHITE], 2),
                       "black": round(self.clocks[chess.BLACK], 2)},
            "kaggle_clock": self.kaggle_clock,
            "thinking": self.thinking,
            "result": self.result,
            "reason": self.reason,
            "check": self.board.is_check(),
        }

    def close(self):
        for e in self.engines.values():
            try:
                e.quit()
            except Exception:
                pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "static", "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/state"):
            gid = self.path.split("id=")[-1]
            with LOCK:
                game = GAMES.get(gid)
            if not game:
                return self._json({"error": "no such game"}, 404)
            self._json(game.state())
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/api/new":
            req = self._read_body()
            with LOCK:
                for g in GAMES.values():  # one game at a time: free engines
                    g.close()
                GAMES.clear()
                game = Game(
                    mode=req.get("mode", "human"),
                    human_color=req.get("human_color", "white"),
                    engine1_cmd=ARGS.engine1,
                    engine2_cmd=ARGS.engine2,
                    movetime=int(req.get("movetime", 300)),
                    kaggle_clock=bool(req.get("kaggle_clock", False)),
                )
                GAMES[game.id] = game
            if game.mode == "bots":
                threading.Thread(target=game.bots_loop, daemon=True).start()
            elif game.board.turn != game.human_color:
                threading.Thread(target=game.engine_move, daemon=True).start()
            self._json(game.state())
        elif self.path == "/api/move":
            req = self._read_body()
            with LOCK:
                game = GAMES.get(req.get("id", ""))
            if not game:
                return self._json({"error": "no such game"}, 404)
            with game.lock:
                if game.result or game.thinking or game.board.turn != game.human_color:
                    return self._json({"error": "not your turn"}, 400)
                try:
                    move = chess.Move.from_uci(req["uci"])
                except Exception:
                    return self._json({"error": "bad move"}, 400)
                if move not in game.board.legal_moves:
                    return self._json({"error": "illegal move"}, 400)
                game.board.push(move)
                if not game.check_over():
                    threading.Thread(target=game.engine_move, daemon=True).start()
            self._json(game.state())
        else:
            self._json({"error": "not found"}, 404)


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--engine1", default=DEFAULT_ENGINE,
                   help="UCI command: opponent in human games, white-ish side in bot matches")
    p.add_argument("--engine2", default=DEFAULT_ENGINE,
                   help="UCI command for the second bot in bot matches")
    ARGS = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
    print(f"minifish GUI: http://localhost:{ARGS.port}")
    print(f"  engine1: {ARGS.engine1}")
    print(f"  engine2: {ARGS.engine2}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
