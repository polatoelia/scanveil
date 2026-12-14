import sys

from .cli import main

if __name__ == "__main__":  # guard needed: video workers re-import this module on Windows and macOS
    sys.exit(main())
