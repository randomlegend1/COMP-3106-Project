"""Reads games out of Lichess PGN files one at a time.

Each monthly file is several GB, so we read it line by line instead of
loading the whole thing into memory. Each game comes back as
(headers, moves), where headers is a dict like {"White": "alice", ...}
and moves is the move text as one string.
"""

import bz2
import io
import re

import zstandard

HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')


def open_pgn(path):
    """Open a .pgn, .pgn.zst or .pgn.bz2 file so we can read it as text."""
    if path.endswith(".zst"):
        raw = open(path, "rb")
        # Lichess files need a bigger window than the default to unzip
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(raw)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def iter_games(lines):
    """Go through PGN lines and give back (headers, moves) for each game.

    A header line that shows up after we've already seen move text means
    the next game has started.
    """
    headers = {}
    moves = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            if moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
            match = HEADER_RE.match(line)
            if match:
                headers[match.group(1)] = match.group(2)
        else:
            moves.append(line)
    if headers or moves:
        yield headers, " ".join(moves)


def read_games(path):
    """Give back (headers, moves) for every game in a PGN file."""
    with open_pgn(path) as f:
        yield from iter_games(f)
