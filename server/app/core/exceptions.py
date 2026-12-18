from fastapi import Request
from fastapi.responses import JSONResponse
from .logging import log


async def unavailable(request: Request, exc: Exception):
    log.warning("Xizmat xatosi %s", type(exc).__name__)
    return JSONResponse({"detail": "Saqlash xizmatiga ulanib bo‘lmadi"}, status_code=503)


async def invalid(request: Request, exc: Exception):
    return JSONResponse({"detail": "Kiritilgan ma’lumot yaroqsiz"}, status_code=422)
