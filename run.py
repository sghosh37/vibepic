# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Start the photo editor. Run this from the project root:
    python run.py    (or `py run.py` on Windows if that's your launcher)

Opens http://127.0.0.1:8756 in your default browser automatically.
"""
from backend.api.server import main

if __name__ == "__main__":
    main()
