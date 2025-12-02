#!/usr/bin/env python3
"""Test script to verify Python environment and dependencies."""

import sys

print(f"Python version: {sys.version}")
print(f"Python executable: {sys.executable}")

# Test imports
modules_to_test = [
    "requests",
    "json",
    "os",
    "pathlib",
]

for module in modules_to_test:
    try:
        __import__(module)
        print(f"OK: {module}")
    except ImportError as e:
        print(f"FAIL: {module} - {e}")

print("\nEnvironment test complete.")
