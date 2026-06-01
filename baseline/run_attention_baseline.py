#!/usr/bin/env python3
"""Convenience wrapper for generating baseline attention artifacts."""

from __future__ import annotations

import subprocess
import sys


if __name__ == "__main__":
    cmd = [sys.executable, "method/run_attention_analysis.py", *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd))

