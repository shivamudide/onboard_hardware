#!/usr/bin/env python3
"""Regenerate everything: validation, headline runs, figures, RESULTS.md.

    python3 run_all.py
"""

from rpusim.report import RESULTS, generate_all
from rpusim.validate import validation_table


def main():
    table, err = validation_table()
    print(table)
    print()
    if err > 15:
        print(f"WARNING: mean validation error {err:.0f}% > 15% - "
              "recalibrate hw.py profiles before trusting predictions.")
    generate_all()
    print(f"\nWrote figures, CSVs and RESULTS.md to {RESULTS}/")


if __name__ == "__main__":
    main()
