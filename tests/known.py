"""Bugs the hunt confirmed that stay as they are: a fix would move a model's numbers away from upstream's.

Their tests are kept and expected to fail (strict: a test that starts passing fails the suite). CHANGELOG.md lists them.
"""
import pytest


def known_deviation(what):
    return pytest.mark.xfail(strict=True, reason=f"known deviation, not fixed: {what}")
