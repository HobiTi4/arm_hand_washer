"""Tests marked `timing` get two more chances. Used by the conftest.py of this folder and of tests/ in the repository.

They measure real time against a tight limit (e.g. 0.3 s without joint states), and GitHub's machines stand still for that
long now and then. A repeat says so in the output. Mark only such tests; the limits themselves stay as they are.
"""
import pytest
from _pytest.runner import runtestprotocol

REPEATS = 2


def pytest_configure(config):
    config.addinivalue_line("markers", f"timing: measures real time against a tight limit; repeated up to {REPEATS} times")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    if item.get_closest_marker("timing") is None:
        return None
    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    for repeat in range(REPEATS + 1):
        reports = runtestprotocol(item, nextitem=nextitem, log=False)
        failed = [r for r in reports if r.failed]
        if not failed or repeat == REPEATS:
            break
        item.session._setupstate.teardown_exact(None)              # fresh fixtures, also those of the module
        why = getattr(getattr(failed[0].longrepr, "reprcrash", None), "message", str(failed[0].longrepr)).splitlines()[0]
        item.config.get_terminal_writer().line(f"\nREPEATED ({repeat + 1} of {REPEATS}), timing: {item.nodeid}: {why}")
    for report in reports:
        item.ihook.pytest_runtest_logreport(report=report)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True
