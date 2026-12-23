"""Starts wallroofer without the installed command:  python wallroofer/run.py [options] ...

Only needed if the command `wallroofer` is not found after installing.
"""
from wallroofer.cli import main

if __name__ == "__main__":
    main()
