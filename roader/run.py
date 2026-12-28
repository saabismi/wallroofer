"""Starts roader without the installed command:  python roader/run.py [options] ...

Only needed if the command `roader` is not found after installing.
"""
from roader.cli import main

if __name__ == "__main__":
    main()
