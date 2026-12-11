"""Centralized logging configuration."""
import logging
import sys


def get_logger(name: str = "breast_cancer_ai") -> logging.Logger:
    """Create (or fetch) a configured logger that writes to stdout.

    Args:
        name: Logger name, typically the module name.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
