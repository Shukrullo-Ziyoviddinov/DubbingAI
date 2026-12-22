"""Device access registration and password-protected admin approval APIs."""
import hmac
from datetime import UTC, datetime
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from pymongo import ReturnDocument

from app.core.config import settings
from app.core.database import collection

router = APIRouter(prefix="/api")
ACCESS_SCOPE = {"ownerApp": "ai-dubbing-v1", "recordType": "access_request"}


class AccessRequestInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deviceId: str = Field(min_length=8, max_length=120)
    name: str = Field(min_length=2, max_length=100)
    phone: str = Field(min_length=7, max_length=30)


class AdminLoginInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=200)


def _require_admin(x_admin_password: str = Header(default="")):
    expected = settings.admin_password.get_secret_value()
    if not expected:
        raise HTTPException(503, "ADMIN_PASSWORD sozlanmagan")
    if not x_admin_password or not hmac.compare_digest(x_admin_password, expected):
        raise HTTPException(401, "Admin paroli noto‘g‘ri")


def ensure_device_approved(jobs, device_id: str | None):
    if not settings.admin_password.get_secret_value():
        return
    if not device_id or len(device_id) < 8:
        raise HTTPException(403, "Ilovadan foydalanish uchun avval ruxsat so‘rang")
    doc = jobs.find_one({**ACCESS_SCOPE, "deviceId": device_id})
    if not doc or doc.get("accessStatus") != "approved":
        raise HTTPException(403, "Admin tasdig‘i kutilmoqda yoki ruxsat berilmagan")


@router.get("/access/status")
def access_status(deviceId: str = "", jobs=Depends(collection)):
    enabled = bool(settings.admin_password.get_secret_value())
    if not enabled:
        return dict(enabled=False, status="approved")
    if not deviceId or len(deviceId) < 8:
        return dict(enabled=True, status="unregistered")
    doc = jobs.find_one({**ACCESS_SCOPE, "deviceId": deviceId})
    if not doc:
        return dict(enabled=True, status="unregistered")
    return dict(
        enabled=True,
        status=doc.get("accessStatus", "pending"),
        name=doc.get("name", ""),
        phone=doc.get("phone", ""),
        deviceId=doc.get("deviceId", ""),
    )


@router.post("/access/request")
def request_access(body: AccessRequestInput, jobs=Depends(collection)):
    now = datetime.now(UTC)
    existing = jobs.find_one({**ACCESS_SCOPE, "deviceId": body.deviceId})
    if existing and existing.get("accessStatus") == "approved":
        return dict(status="approved", deviceId=body.deviceId)
    if existing and existing.get("accessStatus") == "revoked":
        return dict(status="revoked", deviceId=body.deviceId)
    doc = jobs.find_one_and_update(
        {**ACCESS_SCOPE, "deviceId": body.deviceId},
        {
            "$set": {
                "name": body.name.strip(),
                "phone": body.phone.strip(),
                "accessStatus": "pending",
                "updatedAt": now,
            },
            "$setOnInsert": {
                **ACCESS_SCOPE,
                "deviceId": body.deviceId,
                "createdAt": now,
            },
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return dict(
        status=doc["accessStatus"],
        deviceId=doc["deviceId"],
        name=doc["name"],
        phone=doc["phone"],
    )


@router.post("/admin/login")
def admin_login(body: AdminLoginInput):
    expected = settings.admin_password.get_secret_value()
    if not expected:
        raise HTTPException(503, "ADMIN_PASSWORD sozlanmagan")
    if not hmac.compare_digest(body.password, expected):
        raise HTTPException(401, "Parol noto‘g‘ri")
    return dict(ok=True)


@router.get("/admin/requests", dependencies=[Depends(_require_admin)])
def list_requests(jobs=Depends(collection)):
    items = []
    for doc in jobs.find(ACCESS_SCOPE).sort("updatedAt", -1):
        items.append(
            dict(
                deviceId=doc["deviceId"],
                name=doc.get("name", ""),
                phone=doc.get("phone", ""),
                status=doc.get("accessStatus", "pending"),
                updatedAt=doc.get("updatedAt"),
                createdAt=doc.get("createdAt"),
            )
        )
    return dict(requests=items)


@router.post("/admin/requests/{device_id}/approve", dependencies=[Depends(_require_admin)])
def approve_request(device_id: str, jobs=Depends(collection)):
    now = datetime.now(UTC)
    doc = jobs.find_one_and_update(
        {**ACCESS_SCOPE, "deviceId": device_id},
        {"$set": {"accessStatus": "approved", "approvedAt": now, "updatedAt": now}},
        return_document=ReturnDocument.AFTER,
    )
    if not doc:
        raise HTTPException(404, "So‘rov topilmadi")
    return dict(deviceId=doc["deviceId"], status=doc["accessStatus"])


@router.post("/admin/requests/{device_id}/revoke", dependencies=[Depends(_require_admin)])
def revoke_request(device_id: str, jobs=Depends(collection)):
    now = datetime.now(UTC)
    doc = jobs.find_one_and_update(
        {**ACCESS_SCOPE, "deviceId": device_id},
        {"$set": {"accessStatus": "revoked", "revokedAt": now, "updatedAt": now}},
        return_document=ReturnDocument.AFTER,
    )
    if not doc:
        raise HTTPException(404, "So‘rov topilmadi")
    return dict(deviceId=doc["deviceId"], status=doc["accessStatus"])
