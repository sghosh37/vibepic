# Copyright (C) 2026 Suman Ghosh
# SPDX-License-Identifier: GPL-3.0-only

"""
Validates the Recent Folders list persistence: add_recent_library's dedupe/
cap/ordering behavior, and remove_recent_library (new - lets the UI drop a
single stale entry without touching the currently-loaded library_root).
Uses a monkeypatched, test-scoped data root throughout so this never reads
or writes the user's real ~/.vibepic-relocated app_state.json.
"""
import isolate  # noqa: F401  (keeps tests away from your real settings)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.stdout.reconfigure(encoding="utf-8")  # some Windows consoles default to cp1252, which can't print ✅

from backend.api import app_state

TEST_DIR = os.path.join(os.path.dirname(__file__), "output", "app_state_test_dataroot")


def check_add_and_remove_recent_library():
    orig_get_data_root = app_state.get_data_root
    app_state.get_data_root = lambda: TEST_DIR
    try:
        state_path = os.path.join(TEST_DIR, "app_state.json")
        if os.path.exists(state_path):
            os.remove(state_path)

        recents = app_state.add_recent_library("C:/photos/a")
        assert recents == ["C:/photos/a"]

        recents = app_state.add_recent_library("C:/photos/b")
        assert recents == ["C:/photos/b", "C:/photos/a"], "most recent goes first"

        # re-adding an existing path moves it to front, doesn't duplicate
        recents = app_state.add_recent_library("C:/photos/a")
        assert recents == ["C:/photos/a", "C:/photos/b"], f"expected no duplicate, got {recents}"
        print("[1] add_recent_library: ordering and de-dup OK")

        recents = app_state.remove_recent_library("C:/photos/b")
        assert recents == ["C:/photos/a"], f"expected b removed, got {recents}"
        print("[2] remove_recent_library: removed the requested entry")

        # library_root (the currently-loaded folder) must be untouched by remove
        state = app_state.load_app_state()
        assert state.get("library_root") == "C:/photos/a", \
            "removing from the recents list must not change the current library_root"
        print("[3] remove_recent_library: current library_root left untouched")

        # removing a path that isn't in the list is a harmless no-op
        recents = app_state.remove_recent_library("C:/photos/does-not-exist")
        assert recents == ["C:/photos/a"]
        print("[4] remove_recent_library: removing an absent path is a no-op, not an error")

        # cap at MAX_RECENT_LIBRARIES
        app_state.remove_recent_library("C:/photos/a")
        for i in range(app_state.MAX_RECENT_LIBRARIES + 3):
            recents = app_state.add_recent_library(f"C:/photos/{i}")
        assert len(recents) == app_state.MAX_RECENT_LIBRARIES, \
            f"expected cap at {app_state.MAX_RECENT_LIBRARIES}, got {len(recents)}"
        print(f"[5] add_recent_library: capped at {app_state.MAX_RECENT_LIBRARIES} entries")
    finally:
        app_state.get_data_root = orig_get_data_root


def main():
    check_add_and_remove_recent_library()
    print("\n✅ ALL APP STATE CHECKS PASSED")


if __name__ == "__main__":
    main()
