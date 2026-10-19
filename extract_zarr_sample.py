#!/usr/bin/env python
"""Copyright (c) RWE Supply & Trading GmbH. Licensed under the MIT license.

Extract a few timestamps from a remote Zarr store into a small local Zarr store.

Intended for pulling a sample off kafou object storage that is small enough to
copy to a laptop and open with xarray for validation.

conda activate aurora
python -u extract_zarr_sample.py s3://sailboat/dedk-ecmwf /tmp/dedk-ecmwf-sample.zarr

Then copy it down and open it locally:

    tar czf sample.tar.gz -C /tmp dedk-ecmwf-sample.zarr
    # on the laptop, after scp + tar xzf:
    ds = xr.open_zarr("dedk-ecmwf-sample.zarr", consolidated=False, chunks=None)
"""

import logging
import shutil
from pathlib import Path

import click
import xarray as xr
from obstore_utils import open_s3_zarr_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

# Checked in order; the first one present in the dataset wins.
TIME_DIM_CANDIDATES = ("init_time", "time", "valid_time")


def resolve_time_dim(ds: xr.Dataset, requested: str | None) -> str:
    """Pick the dimension to slice timestamps along.

    Args:
        ds: The dataset to inspect.
        requested: (Optional) An explicit dimension name from the caller.

    Returns:
        The name of the time dimension.

    Raises:
        click.ClickException: If no suitable dimension can be found.
    """
    if requested is not None:
        if requested not in ds.dims:
            raise click.ClickException(
                f"Dimension {requested!r} not in dataset. Dims: {list(ds.dims)}"
            )
        return requested

    for candidate in TIME_DIM_CANDIDATES:
        if candidate in ds.dims:
            return candidate

    raise click.ClickException(
        f"No time-like dimension found among {TIME_DIM_CANDIDATES}. Dims: {list(ds.dims)}. "
        "Pass --time-dim explicitly."
    )


@click.command()
@click.argument("store_path")
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option("--profile", default="kafou", show_default=True, help="AWS / object store profile")
@click.option("--n-times", default=2, show_default=True, help="Number of timestamps to extract")
@click.option("--start", default=0, show_default=True, help="Index of the first timestamp to take")
@click.option(
    "--time-dim",
    default=None,
    help=f"Dimension to slice along. Default: first of {TIME_DIM_CANDIDATES} present.",
)
@click.option("--overwrite", is_flag=True, help="Delete OUTPUT_PATH first if it already exists")
def extract(
    store_path: str,
    output_path: Path,
    profile: str,
    n_times: int,
    start: int,
    time_dim: str | None,
    overwrite: bool,
) -> None:
    """Extract N_TIMES timestamps from STORE_PATH into a local Zarr at OUTPUT_PATH."""
    if output_path.exists():
        if not overwrite:
            raise click.ClickException(
                f"{output_path} already exists. Pass --overwrite to replace."
            )
        logger.info("Removing existing %s", output_path)
        shutil.rmtree(output_path)

    logger.info("Opening Zarr store %s (profile=%s)...", store_path, profile)
    store = open_s3_zarr_store(location=store_path, profile=profile, read_only=True)

    logger.info("Opening dataset (lazy, no dask)...")
    ds = xr.open_zarr(store, consolidated=False, chunks=None)
    logger.info("Source dataset:\n%s", ds)

    dim = resolve_time_dim(ds, time_dim)
    n_available = ds.sizes[dim]
    stop = start + n_times
    if start < 0 or stop > n_available:
        raise click.ClickException(
            f"Requested {dim}={start}:{stop} but the store only has {n_available} steps."
        )

    logger.info("Selecting %s=%d:%d and loading into memory...", dim, start, stop)
    sample = ds.isel({dim: slice(start, stop)}).load()
    logger.info("Sample coords along %s: %s", dim, sample[dim].values)
    logger.info("Sample size: %.2f MB", sample.nbytes / 1e6)

    logger.info("Writing %s...", output_path)
    sample.to_zarr(output_path, mode="w", zarr_format=3, consolidated=False)

    logger.info("Verifying the written store round-trips...")
    roundtrip = xr.open_zarr(output_path, consolidated=False, chunks=None)
    logger.info("Round-tripped dataset:\n%s", roundtrip)

    on_disk = sum(f.stat().st_size for f in output_path.rglob("*") if f.is_file())
    logger.info("Finished: %s (%.2f MB on disk)", output_path, on_disk / 1e6)


if __name__ == "__main__":
    extract()
