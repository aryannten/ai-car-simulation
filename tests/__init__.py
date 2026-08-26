"""Test package.

Present so ``from tests.conftest import ...`` resolves the same way however pytest is
invoked -- with an ``__init__.py`` the test modules are imported as
``tests.test_whatever`` rather than as top-level modules whose importability depends on
``sys.path`` insertion order.
"""
