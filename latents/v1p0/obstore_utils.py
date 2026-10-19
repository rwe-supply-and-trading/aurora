"""Copyright (c) RWE Supply & Trading GmbH. Licensed under the MIT license.

Utilities for working with Zarr data using the obstore backend.
"""

import logging
import math
from typing import Any

import boto3
import zarr
from botocore.exceptions import ClientError
from obstore.auth.boto3 import Boto3CredentialProvider
from obstore.store import S3Store
from zarr.storage import ObjectStore

LOGGER = logging.getLogger(__name__)


def create_bucket_if_not_exists(
    bucket: str, *, profile: str | None = None, region: str | None = None
) -> None:
    """Create an S3 bucket if it does not already exist.

    Args:
        bucket: The name of the bucket.
        profile: (Optional) An AWS profile name.
        region: (Optional) Region in which to create the bucket. Defaults to the
            session's configured region, or ``us-east-1`` if none is set.
    """
    session_extra_args: dict[str, Any] = {}
    if profile is not None:
        session_extra_args["profile_name"] = profile
    session = boto3.Session(**session_extra_args)
    s3 = session.client("s3")

    try:
        s3.head_bucket(Bucket=bucket)
        LOGGER.info("Bucket %s already exists", bucket)
        return
    except ClientError as err:
        code = err.response.get("Error", {}).get("Code")
        if code not in {"404", "NoSuchBucket"}:
            raise

    region = region or session.region_name or "us-east-1"
    create_kwargs: dict = {"Bucket": bucket}
    if region != "us-east-1":
        create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}

    s3.create_bucket(**create_kwargs)
    LOGGER.info("Created bucket %s in %s", bucket, region)


def open_s3_zarr_store(
    location: str, *, profile: str | None = None, read_only: bool = False
) -> ObjectStore:
    """Open a Zarr store using the obstore backend.

    Args:
        location: An S3 path.
        profile: (Optional) An AWS profile name.
        read_only: Zarr store read-only flag.

    Returns:
        A Zarr store.
    """
    if location.startswith("s3://"):
        location = location[5:]

    prefix: str | None
    if "/" in location:
        bucket, prefix = location.split("/", 1)
        if not prefix:
            prefix = None
        elif not prefix.endswith("/"):
            prefix += "/"
    else:
        bucket, prefix = location, None

    session_extra_args: dict[str, Any] = {}
    if profile is not None:
        session_extra_args["profile_name"] = profile

    # Start a session, discover the location of the bucket requested, and then init a new
    # session which sets the region so that obstore can know how to perform authentication
    # properly.
    session = boto3.Session(**session_extra_args)
    s3 = session.client("s3")
    region = s3.get_bucket_location(Bucket=bucket)["LocationConstraint"]
    session = boto3.Session(**session_extra_args, region_name=region)

    s3store_extra_args: dict[str, Any] = {}
    if profile == "kafou":
        s3store_extra_args["endpoint_url"] = "http://kafou-storage.ai-lab.energy.local/"
        s3store_extra_args["virtual_hosted_style_request"] = False
        s3store_extra_args["client_options"] = {"allow_http": True}
    store = S3Store(
        bucket,
        prefix=prefix,
        credential_provider=Boto3CredentialProvider(session),
        **s3store_extra_args,
    )
    return ObjectStore(store, read_only=read_only)


def zarr_store_exists(location: str, *, profile: str | None = None) -> bool:
    """Whether a zarr store already exists at ``location``.

    Probes both the v3 and v2 group markers and re-raises anything that is not
    a 404, so a transient error is never misread as "missing" -- which would
    let a caller overwrite a populated store.
    """
    bucket, _, prefix = location.removeprefix("s3://").rstrip("/").partition("/")
    s3 = boto3.Session(**({"profile_name": profile} if profile else {})).client("s3")
    for marker in ("zarr.json", ".zgroup"):
        try:
            s3.head_object(Bucket=bucket, Key=f"{prefix}/{marker}" if prefix else marker)
            return True
        except ClientError as err:
            if err.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey"}:
                raise
    return False


def completed_init_indices(location: str, variable: str, *, profile: str | None = None) -> set[int]:
    """init_time indices of ``variable`` whose chunks are all present.

    Derived from the data rather than from marker files, so it cannot drift.
    One init_time is several non-atomic chunk PUTs, so half-written ones are
    real and must not count as done. Caveat: zarr never writes an all-fill-value
    chunk, so a genuinely all-NaN slice reads as incomplete.
    """
    array = zarr.open_array(
        open_s3_zarr_store(location, profile=profile, read_only=True), path=variable, mode="r"
    )
    per_init = math.prod(
        math.ceil(s / c) for s, c in zip(array.shape[1:], array.chunks[1:], strict=True)
    )
    bucket, _, prefix = location.removeprefix("s3://").rstrip("/").partition("/")
    chunk_prefix = f"{prefix}/{variable}/c/" if prefix else f"{variable}/c/"

    s3 = boto3.Session(**({"profile_name": profile} if profile else {})).client("s3")
    counts: dict[int, int] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=chunk_prefix):
        for obj in page.get("Contents", []):
            head = obj["Key"][len(chunk_prefix) :].split("/", 1)[0]
            if head.isdigit():
                counts[int(head)] = counts.get(int(head), 0) + 1
    return {i for i, n in counts.items() if n >= per_init}
