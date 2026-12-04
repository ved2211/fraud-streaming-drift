"""Print concise test, lint, coverage, and load verification guidance."""

from __future__ import annotations

import subprocess


def main() -> None:
    """Run the repository quality commands in a deterministic order."""

    commands = (
        [".venv/bin/ruff", "check", "src", "scripts", "tests"],
        [".venv/bin/black", "--check", "src", "scripts", "tests"],
        [".venv/bin/pytest", "-q", "tests/test_load.py", "-s"],
    )
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
