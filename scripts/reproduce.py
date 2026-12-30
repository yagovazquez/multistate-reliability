"""Regenerate every table and figure of the thesis and the slides.

Usage: python scripts/reproduce.py
"""

import make_figures
import make_slide_figures
import make_tables

if __name__ == "__main__":
    make_tables.main()
    make_figures.main()
    make_slide_figures.main()
