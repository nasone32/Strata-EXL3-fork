#!/usr/bin/env python3
"""Compatibility entry point; tools/run_hy4.py handles both EXL3 and GGUF."""
from run_hy4 import main


if __name__ == "__main__":
    raise SystemExit(main())
