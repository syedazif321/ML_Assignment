"""Tests for the shared run log used by the pipeline scripts."""

import pandas as pd
import pytest

from reporting import RunLog


def test_run_log_records_prints_and_saves(tmp_path, capsys):
    log = RunLog(width=10)
    log.section("Title")
    log.out(pd.Series({"a": 1}))
    log.check(True, "ok")
    log.save(tmp_path / "report.txt")
    saved = (tmp_path / "report.txt").read_text()
    assert "=" * 10 + "\nTitle\n" + "=" * 10 in saved
    assert "[PASS] ok" in saved
    assert "[PASS] ok" in capsys.readouterr().out


def test_failed_check_stops_the_run():
    with pytest.raises(AssertionError, match="CHECK FAILED: bad"):
        RunLog().check(False, "bad")
