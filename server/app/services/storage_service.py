import shutil
from pathlib import Path
from typing import Protocol
from uuid import UUID
from threading import Lock
from weakref import WeakValueDictionary

from app.core.config import ROOT, settings

FOLDERS = "input audio stems frames transcripts translated voices output".split()
MULTIPART_THRESHOLD = 64 * 1024 * 1024
MULTIPART_CHUNK = 64 * 1024 * 1024
EXPORT_FILENAMES = ("dubbed.mp4", "dubbed.mkv", "dubbed.wav", "dubbed.mp3", "manifest.json")

_transfers = WeakValueDictionary()
_guard = Lock()


def transfer_lock(job_id, field):
    """Serialize upload, replacement and cleanup of the same job on Windows."""
    with _guard:
        return _transfers.setdefault((str(job_id), field), Lock())


class Storage(Protocol):
    def prepare(self, job_id: str) -> None: ...
    def remove(self, job_id: str) -> None: ...


class LocalStorage:
    def path(self, job_id):
        if str(UUID(job_id)) != job_id:
            raise ValueError("Job ID")
        root = (ROOT / settings.temp_dir).resolve()
        folder = root / job_id
        if folder.is_symlink() or folder.is_junction() or folder.resolve() != folder:
            raise OSError("Job papkasi yaroqsiz")
        return folder

    def prepare(self, job_id):
        folder = self.path(job_id)
        folder.mkdir(parents=True)
        try:
            for name in FOLDERS:
                (folder / name).mkdir()
        except OSError:
            self.remove(job_id)
            raise

    def remove(self, job_id):
        folder = self.path(job_id)
        if folder.exists():
            shutil.rmtree(folder)


class R2Storage(LocalStorage):
    """Local scratch space plus private R2 objects under jobs/<uuid>/."""

    def __init__(self, s3=None):
        self.bucket = settings.r2_bucket_name
        if s3 is not None:
            self.s3 = s3
            return
        import boto3
        from botocore.config import Config

        endpoint = settings.r2_endpoint_url.rstrip("/")
        key = settings.r2_access_key_id.get_secret_value()
        secret = settings.r2_secret_access_key.get_secret_value()
        if not all([key, secret, self.bucket, settings.r2_account_id]) or endpoint != (
            f"https://{settings.r2_account_id}.r2.cloudflarestorage.com"
        ):
            raise ValueError("R2 konfiguratsiyasi yetishmaydi")
        self.s3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name="auto",
            aws_access_key_id=key,
            aws_secret_access_key=secret,
            config=Config(signature_version="s3v4"),
        )

    def _object_key(self, job_id: str, relative_path: str) -> str:
        self.path(job_id)
        clean = relative_path.lstrip("/")
        if ".." in Path(clean).parts:
            raise ValueError("Invalid object key")
        return f"jobs/{job_id}/{clean}"

    def create_multipart_upload(self, job_id: str, relative_path: str, content_type: str = "application/octet-stream") -> dict:
        key = self._object_key(job_id, relative_path)
        resp = self.s3.create_multipart_upload(Bucket=self.bucket, Key=key, ContentType=content_type)
        return dict(bucket=self.bucket, key=key, uploadId=resp["UploadId"])

    def presigned_upload_part_url(self, key: str, upload_id: str, part_number: int, expires_in: int = 900) -> str:
        if part_number < 1 or part_number > 10000:
            raise ValueError("Invalid part number")
        return self.s3.generate_presigned_url(
            "upload_part",
            ExpiresIn=expires_in,
            Params={"Bucket": self.bucket, "Key": key, "UploadId": upload_id, "PartNumber": part_number},
        )

    def complete_multipart_upload(self, key: str, upload_id: str, parts: list[dict]) -> dict:
        ordered = sorted(parts, key=lambda p: p["PartNumber"])
        return self.s3.complete_multipart_upload(
            Bucket=self.bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": ordered},
        )

    def abort_multipart_upload(self, key: str, upload_id: str) -> None:
        self.s3.abort_multipart_upload(Bucket=self.bucket, Key=key, UploadId=upload_id)

    def upload_file(self, job_id: str, local_path: Path, relative_path: str, content_type: str = "application/octet-stream") -> str:
        key = self._object_key(job_id, relative_path)
        size = local_path.stat().st_size
        if size < MULTIPART_THRESHOLD:
            with local_path.open("rb") as stream:
                self.s3.put_object(Bucket=self.bucket, Key=key, Body=stream, ContentType=content_type)
            return key

        upload = self.create_multipart_upload(job_id, relative_path, content_type=content_type)
        upload_id = upload["uploadId"]
        parts = []
        try:
            with local_path.open("rb") as stream:
                part_no = 1
                while True:
                    chunk = stream.read(MULTIPART_CHUNK)
                    if not chunk:
                        break
                    resp = self.s3.upload_part(
                        Bucket=self.bucket,
                        Key=key,
                        UploadId=upload_id,
                        PartNumber=part_no,
                        Body=chunk,
                    )
                    parts.append({"PartNumber": part_no, "ETag": resp["ETag"]})
                    part_no += 1
            self.complete_multipart_upload(key, upload_id, parts)
            return key
        except Exception:
            self.abort_multipart_upload(key, upload_id)
            raise

    def download_file(self, job_id: str, relative_path: str, destination: Path) -> Path:
        key = self._object_key(job_id, relative_path)
        tmp = destination.with_suffix(destination.suffix + ".tmp")
        resp = self.s3.get_object(Bucket=self.bucket, Key=key)
        body = resp["Body"]
        try:
            with tmp.open("wb") as out:
                while True:
                    chunk = body.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        finally:
            if hasattr(body, "close"):
                body.close()
        tmp.replace(destination)
        return destination

    def download_url(self, job_id: str, filename: str, expires_in: int = 600) -> str:
        self.path(job_id)
        if filename not in EXPORT_FILENAMES:
            raise ValueError("Format")
        return self.s3.generate_presigned_url(
            "get_object",
            ExpiresIn=expires_in,
            Params={
                "Bucket": self.bucket,
                "Key": f"jobs/{job_id}/output/{filename}",
                "ResponseContentDisposition": f'attachment; filename="{filename}"',
            },
        )

    def remove(self, job_id: str) -> None:
        with transfer_lock(job_id, 'r2Input'), transfer_lock(job_id, 'r2Output'):
            self._remove(job_id)

    def _remove(self, job_id: str) -> None:
        super().remove(job_id)
        prefix = f"jobs/{job_id}/"
        if hasattr(self.s3, "list_multipart_uploads"):
            uploads = self.s3.list_multipart_uploads(Bucket=self.bucket, Prefix=prefix).get("Uploads", [])
            for item in uploads:
                self.s3.abort_multipart_upload(Bucket=self.bucket, Key=item["Key"], UploadId=item["UploadId"])
        pages = self.s3.get_paginator("list_objects_v2")
        for page in pages.paginate(Bucket=self.bucket, Prefix=prefix):
            objects = [{"Key": x["Key"]} for x in page.get("Contents", [])]
            if objects and self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": objects}).get("Errors"):
                raise OSError("R2 cleanup")


def storage() -> Storage:
    return R2Storage() if settings.storage_provider == "r2" else LocalStorage()
