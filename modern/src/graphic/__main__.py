"""Allow ``python -m graphic`` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
