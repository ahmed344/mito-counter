"""Compatibility for the former repeat commands. Use python -m dmd_1x run."""

import sys

if __name__ == "__main__":
    if sys.argv[1:2] == ["regular"]:
        from .__main__ import main

        main(["clean", *sys.argv[2:]])
    else:
        from .tests.comparisons.__main__ import main

        main()
