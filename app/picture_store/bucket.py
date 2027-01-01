"""One tenant's bucket, through four S3 calls and no other: PutObject, GetObject, ListObjectsV2, DeleteObject.

A ``Bucket`` holds one client with one tenant's key, one bucket and one prefix, and takes only names below that
prefix: nothing it is asked can reach another tenant.

What it asks of the provider: read-after-write listings, ``StartAfter``, and a bucket that keeps NO old versions (a
versioned one hides a deleted object instead of removing it; its answers show that, and this module then refuses to
call anything erased). It sends no ACL: an object belongs to its uploader and is private by default.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError
from urllib3.exceptions import HTTPError

from .config import TenantSettings

#: No object is larger: the decoder's whole answer, five files, must fit into it. The noisiest picture makes 7 MB.
MAX_OBJECT = 12 * 1024 * 1024


class StorageError(Exception):
    """The bucket did not do what was asked, or nobody knows whether it did. ``reason`` is one word for the log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Missing(Exception):
    """There is no object of this name."""


class Entry(NamedTuple):
    name: str
    modified: dt.datetime


def s3_client(tenant: TenantSettings) -> Any:
    return boto3.session.Session().client(
        "s3",
        endpoint_url=tenant.endpoint_url,
        region_name=tenant.region,
        aws_access_key_id=tenant.access_key,
        aws_secret_access_key=tenant.secret_key,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "virtual"},
            # The default adds a checksum trailer to every upload, which some S3-compatible stores refuse.
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            connect_timeout=3,
            read_timeout=10,
            retries={"mode": "standard", "total_max_attempts": 2},
            max_pool_connections=20,
        ),
    )


class Bucket:
    def __init__(self, client: Any, bucket: str, tenant: str) -> None:
        self._client = client
        self._bucket = bucket
        self._prefix = f"{tenant}/"

    def put(self, name: str, data: bytes, mime_type: str) -> None:
        _no_versions(
            self._call("put_object", Key=self._prefix + name, Body=data, ContentType=mime_type)
        )

    def get(self, name: str) -> bytes:
        body = self._call("get_object", Key=self._prefix + name)["Body"]
        try:
            data = bytes(body.read(MAX_OBJECT + 1))
            if len(data) > MAX_OBJECT:
                body.close()
                raise StorageError("object_too_large")
            # Only a read to the end makes the client compare the length with the one that was announced.
            return data + bytes(body.read())
        except (BotoCoreError, HTTPError, OSError) as error:
            raise StorageError(type(error).__name__) from None

    def delete(self, name: str) -> None:
        _no_versions(self._call("delete_object", Key=self._prefix + name))

    def list(self, below: str = "", after: str = "") -> Iterator[Entry]:
        """Every object whose name starts with ``below`` and sorts above ``after``, in order."""
        prefix, start = self._prefix + below, self._prefix + after
        while True:
            answer = self._call("list_objects_v2", Prefix=prefix, StartAfter=start, MaxKeys=1000)
            found = answer.get("Contents", [])
            if found and found[-1]["Key"] <= start:
                raise StorageError("endless_listing")
            for entry in found:
                yield Entry(entry["Key"].removeprefix(self._prefix), entry["LastModified"])
            if not answer.get("IsTruncated"):
                return
            if not found:
                raise StorageError("endless_listing")
            start = found[-1]["Key"]

    def _call(self, operation: str, **arguments: Any) -> Any:
        try:
            return getattr(self._client, operation)(Bucket=self._bucket, **arguments)
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code == "NoSuchKey":
                raise Missing from None
            # The provider's word for it, never its sentence.
            word = code if re.fullmatch(r"[A-Za-z0-9]{1,64}", code) else "unknown"
            raise StorageError(word) from None
        except (BotoCoreError, HTTPError, OSError) as error:
            raise StorageError(type(error).__name__) from None


def _no_versions(answer: Mapping[str, Any]) -> None:
    if answer.get("VersionId") or answer.get("DeleteMarker"):
        raise StorageError("bucket_keeps_versions")
