"""Paths relative to this checkout, independent of the working directory."""

from pathlib import Path


def project_root():
    return Path(__file__).resolve().parents[2]
