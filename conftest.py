"""
conftest.py
-----------
Pytest configuration ensuring project root is added to sys.path.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
