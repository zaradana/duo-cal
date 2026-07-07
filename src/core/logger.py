import logging

_configured = False


def setup_logging():
    """Configure root logger. Safe to call multiple times — only applies once."""
    global _configured
    if _configured:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] [%(filename)s:%(funcName)s():%(lineno)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )
    _configured = True


def get_logger(name):
    setup_logging()
    return logging.getLogger(name)
