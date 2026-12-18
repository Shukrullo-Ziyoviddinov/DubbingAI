from threading import BoundedSemaphore
from app.core.config import settings

# Single process. Dispatch heavy work outside the ASGI event loop in stage 3.
slots = BoundedSemaphore(settings.max_concurrent_jobs)


def run(job_id: str):
    raise NotImplementedError("Dublaj jarayoni hali ulanmagan")
