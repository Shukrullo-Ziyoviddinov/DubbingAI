import logging
from .config import settings

logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("pymongo").setLevel(logging.CRITICAL)
logging.getLogger("botocore").setLevel(logging.WARNING)
log = logging.getLogger("dubbing")
