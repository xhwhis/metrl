"""Runs the scenario benchmarks in `tests/bench.py` and prints each one's median
in integer milliseconds. `just bench` builds release binaries and runs this;
extra arguments go to pytest, such as `-k lease`."""

import sys

import pytest


class Report:
    """Collects the result each benchmark records and prints them at the end."""

    def __init__(self) -> None:
        self.results: dict[str, object] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call":
            self.results.update(report.user_properties)

    def pytest_terminal_summary(self, terminalreporter: pytest.TerminalReporter) -> None:
        terminalreporter.section("median ms")
        for name, ms in self.results.items():
            terminalreporter.write_line(f"{name:<24}{ms:>8}")


arguments = ["-q", "-p", "no:logging", "-o", "python_functions=bench_*", "tests/bench.py"]
sys.exit(pytest.main([*arguments, *sys.argv[1:]], plugins=[Report()]))
