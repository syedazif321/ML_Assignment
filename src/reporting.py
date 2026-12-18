"""Console + text-file logging shared by the run_*.py pipeline scripts."""

from pathlib import Path

import pandas as pd


class RunLog:
    """Prints every line and keeps a copy, so the whole run can be saved as a report."""

    def __init__(self, width: int = 90):
        self.width = width
        self.lines: list[str] = []

    def out(self, obj="") -> None:
        text = obj.to_string() if isinstance(obj, (pd.DataFrame, pd.Series)) else str(obj)
        print(text)
        self.lines.append(text)

    def section(self, title: str) -> None:
        rule = "=" * self.width
        self.out(f"\n{rule}\n{title}\n{rule}")

    def check(self, condition: bool, message: str) -> None:
        """Print a PASS line, or stop the run with a clear error."""
        if not condition:
            raise AssertionError(f"CHECK FAILED: {message}")
        self.out(f"  [PASS] {message}")

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines), encoding="utf-8")
