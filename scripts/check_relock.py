"""Refuse a relocked requirements file that is anything but newer pins of known packages.

Usage: python3 scripts/check_relock.py NEW_LOCK CURRENT_LOCK

security-relock.yml runs this in the job that can write, on files from the job that ran
third-party code. A requirements file can also name another index, a URL or a local path,
so only what pip-compile writes for this project is let through: comments, and
``name==version`` pins, each followed by its sha256 hashes. A package that the current
lock does not have is refused too; a fix that needs a new dependency is relocked by hand.
"""

import re
import sys
from pathlib import Path

_PIN = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*)==[0-9][0-9a-z.+!]* \\")
_HASH = re.compile(r"    --hash=sha256:[0-9a-f]{64}( \\)?")
# pip decodes a file by the encoding a comment declares, which could turn a harmless
# looking comment into a requirement.
_CODING = re.compile(r"coding[:=]")


def check(new: str, current: str) -> list[str]:
    """Return the problems found in the ``new`` lock; an empty list means it is safe."""
    known = {match[1] for line in current.splitlines() if (match := _PIN.fullmatch(line))}
    problems = []
    continued = False
    # splitlines(), as pip does it: a form feed or a Unicode separator ends a line too.
    for number, line in enumerate(new.splitlines(), start=1):
        if continued:
            match = _HASH.fullmatch(line)
            continued = match is not None and match[1] is not None
            if match is None:
                problems.append(f"line {number}: expected a sha256 hash: {line!r}")
        elif match := _PIN.fullmatch(line):
            continued = True
            if match[1] not in known:
                problems.append(f"line {number}: package not in the current lock: {match[1]}")
        elif not line.lstrip(" ").startswith("#") or _CODING.search(line):
            problems.append(f"line {number}: not a pin, a hash or a comment: {line!r}")
    if continued:
        problems.append("the file ends in the middle of a pin")
    return problems


def main() -> int:
    new_path, current_path = map(Path, sys.argv[1:])
    # ASCII only: pip-compile writes nothing else, and pip honours a byte order mark.
    problems = check(new_path.read_bytes().decode("ascii"), current_path.read_bytes().decode("ascii"))
    for problem in problems:
        print(f"{new_path.name}: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
