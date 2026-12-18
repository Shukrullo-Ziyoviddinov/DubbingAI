import shutil
from typing import Protocol
from uuid import UUID
from app.core.config import ROOT, settings

FOLDERS = "input audio stems frames transcripts translated voices output".split()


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
    def __init__(self):
        import boto3
        from botocore.config import Config
        endpoint = settings.r2_endpoint_url.rstrip("/")
        key = settings.r2_access_key_id.get_secret_value()
        secret = settings.r2_secret_access_key.get_secret_value()
        self.bucket = settings.r2_bucket_name
        if not all([key, secret, self.bucket, settings.r2_account_id]) or endpoint != (
                f"https://{settings.r2_account_id}.r2.cloudflarestorage.com"):
            raise ValueError("R2 konfiguratsiyasi yetishmaydi")
        self.s3 = boto3.client("s3", endpoint_url=endpoint, region_name="auto",
            aws_access_key_id=key, aws_secret_access_key=secret, config=Config(signature_version="s3v4"))

    def download_url(self, job_id, filename):
        self.path(job_id)
        if filename not in ("result.mp4", "result.mkv", "result.wav", "result.mp3"):
            raise ValueError("Format")
        return self.s3.generate_presigned_url("get_object", ExpiresIn=600,
            Params={"Bucket": self.bucket, "Key": f"jobs/{job_id}/output/{filename}"})

    def remove(self, job_id):
        super().remove(job_id)
        pages = self.s3.get_paginator("list_objects_v2")
        for page in pages.paginate(Bucket=self.bucket, Prefix=f"jobs/{job_id}/"):
            objects = [{"Key": x["Key"]} for x in page.get("Contents", [])]
            if objects and self.s3.delete_objects(Bucket=self.bucket, Delete={"Objects": objects}).get("Errors"):
                raise OSError("R2 cleanup")


def storage() -> Storage:
    return R2Storage() if settings.storage_provider == "r2" else LocalStorage()
