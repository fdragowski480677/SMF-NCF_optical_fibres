"""
conftest.py
===========
Shared pytest configuration for fiber_expander test suite.
Ensures the project root is on sys.path for all tests.
"""
import sys
import os

# Add project root to path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
