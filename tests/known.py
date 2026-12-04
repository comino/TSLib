"""Bugs the hunt confirmed that stay as they are: the authors' code has them too, so the published numbers do.

Their tests are kept and expected to fail (strict: a test that starts passing fails the suite). CHANGELOG.md lists them.
"""
import pytest


def known_deviation(what):
    return pytest.mark.xfail(strict=True, reason=f"known deviation, not fixed: {what}")
