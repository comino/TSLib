import importlib


def lazy(module, name):
    """A function or class of an optional package, imported when first called: only its users need the package."""
    def call(*args, **kwargs):
        return getattr(importlib.import_module(module), name)(*args, **kwargs)
    return call
