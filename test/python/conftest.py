"""Puts tools/ on sys.path so pytest (and tmtpy) can import the differential oracle."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
