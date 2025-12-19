# src/log_config.py
import logging
import os
from pathlib import Path

# --- Constants ---
# Get the project root directory by going up two levels from the current file's directory
# (src/log_config.py -> src -> project_root)
PROJECT_ROOT = Path(__file__).parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "server.log"
LOG_LEVEL = logging.INFO

# --- Setup Function ---
def setup_logging():
    """
    Configures the root logger to output to both console and a file.
    """
    # 1. Create log directory if it doesn't exist
    LOG_DIR.mkdir(exist_ok=True)

    # 2. Get the root logger
    logger = logging.getLogger()
    logger.setLevel(LOG_LEVEL)

    # 3. Prevent adding duplicate handlers if the function is called multiple times
    # (e.g., during uvicorn auto-reloads)
    if logger.hasHandlers() and len(logger.handlers) >= 2:
        return

    # 4. Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # 5. Create and add File Handler
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(LOG_LEVEL)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 6. Create and add Console (Stream) Handler
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(LOG_LEVEL)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
    # Get the initial logger for this module after setup
    log = logging.getLogger(__name__)
    log.info("Logging configured: outputing to console and %s", LOG_FILE)
