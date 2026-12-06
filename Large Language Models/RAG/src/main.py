import logging

logger = logging.getLogger(__name__)


def log_hi(name: str) -> None:
    logger.info("Hi, %s", name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    log_hi("PyCharm")
