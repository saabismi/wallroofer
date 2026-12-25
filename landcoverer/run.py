"""Starts landcoverer without the installed command:  python landcoverer/run.py [options] ...

Only needed if the command `landcoverer` is not found after installing.
"""
from landcoverer.cli import main

if __name__ == "__main__":
    main()
