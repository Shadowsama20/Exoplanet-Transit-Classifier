"""Consistent logging and concise command-line failures."""

import logging


def run(main):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        logging.error("%s", exc)
        raise SystemExit(1) from exc
