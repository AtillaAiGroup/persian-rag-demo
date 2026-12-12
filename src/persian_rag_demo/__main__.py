"""Allow ``python -m persian_rag_demo`` as an alias for ``atillai-rag``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
