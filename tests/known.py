"""Bugs the hunt confirmed that stay as they are: the authors' code has them too, so the published numbers do.

Their tests are kept and expected to fail (strict: a test that starts passing fails the suite). CHANGELOG.md lists them.
A mark hides every failed assertion of its test: what holds today belongs in a test of its own. A crash is not hidden.
"""
import pytest


def known_deviation(what):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"known deviation, not fixed: {what}")
