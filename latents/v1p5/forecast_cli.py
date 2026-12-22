#!/usr/bin/env python
"""Copyright (c) RWE Supply & Trading GmbH. Licensed under the MIT license."""

import logging
import os
import shlex
import subprocess
import sys

import catalog
import click
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from obstore_utils import completed_init_indices, open_s3_zarr_store, zarr_store_exists
from rwxlib.zarr import ensure_time_in_arrays

xr.set_options(keep_attrs=True)


logger = logging.getLogger(__name__)

os.environ["PYTHONUNBUFFERED"] = "1"

for var in [
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
]:
    os.environ.pop(var, None)


# ------------------------------------------------------
# SLURM job submission
# ------------------------------------------------------
def submit_jobs(
    *,
    start_time: str,
    end_time: str,
    store_path: str,
    src: str,
    batch_size: int = 180,
    max_concurrent: int | None = None,
    partition: str | None = None,
    time_limit: str | None = None,
) -> None:
    """Submit SLURM jobs for each batch of initialization times.

    Args:
        - start_time: Start of initialization time range (e.g. "2024-01-01T00:00")
        - end_time: End of initialization time range (e.g. "2024-01-31T18:00")
        - store_path: S3 path to Zarr store (e.g. "s3://my-bucket/forecast.zarr")
        - src: Source dataset ("ecmwf" or "era5")
        - batch_size: Init times per job
        - max_concurrent: Most jobs running at once (None = no cap)
        - partition: SLURM partition (None = cluster default)
        - time_limit: SLURM --time per job, e.g. "2:00:00" (None = unset)

    Returns:
        - None
    """

    store = open_s3_zarr_store(
        location=store_path,
        profile="kafou",
    )

    root = zarr.open_group(store, mode="a")
    if "source" not in root.attrs:
        root.attrs["source"] = src
    else:
        assert (
            root.attrs["source"] == src
        ), f"Store source={root.attrs['source']!r} != worker src={src!r}"

    ensure_time_in_arrays(
        store=store,
        timestamp=pd.to_datetime(end_time).to_pydatetime(),
        time_dim="init_time",
        time_frequency="6h",
    )

    # Plan against the store's own init_time axis, not a fresh arange: the
    # worker slices the store, so anything outside it would never complete and
    # would be resubmitted forever.
    done = completed_init_indices(store_path, "lv", profile="kafou")
    times = xr.open_zarr(store, consolidated=False, chunks=None).init_time.values
    lo, hi = np.datetime64(start_time), np.datetime64(end_time)
    init_times = [t for i, t in enumerate(times) if lo <= t <= hi and i not in done]
    logger.info(f"{len(init_times)} init_times to run ({len(done)} already complete)")

    batches = [init_times[i : i + batch_size] for i in range(0, len(init_times), batch_size)]
    store_name = os.path.basename(store_path.rstrip("/")).removesuffix(".zarr")

    script = os.path.abspath(sys.argv[0])
    for k, batch in enumerate(batches):
        start = str(batch[0])
        end = str(batch[-1])

        cmd = [
            "sbatch",
            "--ntasks=1",
            "--cpus-per-task=32",
            "--gpus=1",
            f"--chdir={os.path.dirname(script)}",
        ]
        if max_concurrent:
            # singleton: one running job per (user, name), so N names cap concurrency at N.
            lane = k % max_concurrent
            cmd += [f"--job-name=aurora_latent_{store_name}_lane{lane}", "--dependency=singleton"]
        else:
            cmd += [f"--job-name=aurora_latent_{start}_{end}"]
        if partition:
            cmd += [f"--partition={partition}"]
        if time_limit:
            cmd += [f"--time={time_limit}"]
        cmd += [
            "--wrap",
            # sys.executable, not "python": the job's PATH need not have the env activated.
            shlex.join([sys.executable, "-u", script, "worker", start, end, store_path, src]),
        ]

        logger.info(f"Submitting: {cmd}")
        subprocess.run(cmd, check=True)


# ------------------------------------------------------
# CLI
# ------------------------------------------------------
@click.group()
def cli():
    pass


@cli.command()
@click.argument("location", type=str, required=False, default=None)
@click.argument("start", required=False, default=None)
@click.argument("end", required=False, default=None)
@click.argument("rollout_steps", type=int, required=False, default=None)
@click.option("--geo", default=None, help="v1p5 store from latents/catalog.toml; fills the above")
@click.option("--lat-range", nargs=2, type=float, default=None, help="Latitude range (min max)")
@click.option("--lon-range", nargs=2, type=float, default=None, help="Longitude range (min max)")
@click.option("--force", is_flag=True, help="DANGER: destroy and rebuild an existing store")
def init(
    *,
    location: str | None,
    start: str | None,
    end: str | None,
    rollout_steps: int | None,
    geo: str | None,
    lat_range: tuple[float, float] | None,
    lon_range: tuple[float, float] | None,
    force: bool,
) -> None:
    """Initialize the Zarr store with coordinates and metadata.

    Args:
        - location: S3 path to Zarr store (e.g. "s3://my-bucket/forecast.zarr")
        - start: Start of initialization time range (e.g. "2024-01-01T00:00")
        - end: End of initialization time range (e.g. "2024-01-31T18:00")
        - rollout_steps: Number of forecast steps to initialize
          (e.g. 72 for 3 days at 1 step per hour)
        - lat_range: Optional latitude range for spatial subset (e.g. --lat-range -30 30)
        - lon_range: Optional longitude range for spatial subset (e.g. --lon-range -60 60)

    Returns:
        - None
    """
    if geo:
        g = catalog.geo(geo)
        location = location or g["store"]
        start = start or g["start"].isoformat()
        end = end or g["end"].isoformat()
        rollout_steps = rollout_steps or g["rollout_steps"]
        lat_range = lat_range or g.get("lat_range")
        lon_range = lon_range or g.get("lon_range")
    if not (location and start and end and rollout_steps):
        raise click.UsageError("give --geo NAME, or LOCATION START END ROLLOUT_STEPS")

    # to_zarr(mode="w") deletes the whole group key by key, so re-running init
    # on a populated store destroys every forecast in it without complaint.
    if not force and zarr_store_exists(location, profile="kafou"):
        raise click.ClickException(
            f"{location} already exists and init would delete it. Re-run with --force to "
            "destroy and rebuild."
        )

    # Imported here because it pulls in torch, which submit and geos don't need.
    import forecast_latent

    store = open_s3_zarr_store(
        location=location,
        profile="kafou",
    )

    init_times = np.arange(
        np.datetime64(start),
        np.datetime64(end) + np.timedelta64(6, "h"),
        np.timedelta64(6, "h"),
    )

    forecast_latent.initialize_dataset(
        store=store,
        init_times=init_times,
        rollout_steps=rollout_steps,
        lat_range=lat_range,
        lon_range=lon_range,
    )


@cli.command()
@click.argument("start")
@click.argument("end")
@click.argument("store")
@click.argument("src", type=click.Choice(["ecmwf", "era5"]))
def worker(*, start: str, end: str, store: str, src: str) -> None:
    """Forecast latents for one batch of init times (run by the submitted SLURM jobs)."""
    import forecast_latent

    forecast_latent.run_worker(start_time=start, end_time=end, store_path=store, src=src)


@cli.command()
@click.argument("start", required=False, default=None)
@click.argument("end", required=False, default=None)
@click.argument("store", required=False, default=None)
@click.argument("src", type=click.Choice(["ecmwf", "era5"]), required=False, default=None)
@click.option("--geo", default=None, help="v1p5 store from latents/catalog.toml; fills the above")
@click.option("--batch-size", type=int, default=180, show_default=True, help="Init times per job")
@click.option("--max-concurrent", type=int, default=None, help="Most jobs running at once")
@click.option("--partition", default=None, help="SLURM partition (default: cluster default)")
@click.option("--time-limit", default=None, help="SLURM --time per job, e.g. 2:00:00")
def submit(
    *,
    start: str | None,
    end: str | None,
    store: str | None,
    src: str | None,
    geo: str | None,
    batch_size: int,
    max_concurrent: int | None,
    partition: str | None,
    time_limit: str | None,
) -> None:
    """Submit SLURM jobs for the specified time range.

    Already-complete init_times are skipped, so re-running after a partial
    failure only resubmits what is missing.
    """
    if geo:
        g = catalog.geo(geo)
        start = start or g["start"].isoformat()
        end = end or g["end"].isoformat()
        store = store or g["store"]
        src = src or g["source"]
    if not (start and end and store and src):
        raise click.UsageError("give --geo NAME, or START END STORE SRC")

    submit_jobs(
        start_time=start,
        end_time=end,
        store_path=store,
        src=src,
        batch_size=batch_size,
        max_concurrent=max_concurrent,
        partition=partition,
        time_limit=time_limit,
    )


@cli.command()
@click.option("--check", is_flag=True, help="Count completed init_times on S3 (slow)")
def geos(*, check: bool) -> None:
    """List v1p5 stores from latents/catalog.toml, optionally checking what is on S3."""
    for name in catalog.geo_names():
        g = catalog.geo(name)
        status = ""
        if check and not zarr_store_exists(g["store"], profile="kafou"):
            status = "  [missing]"
        elif check:
            done = completed_init_indices(g["store"], "lv", profile="kafou")
            status = f"  [{len(done)} complete]"
        click.echo(
            f"{name:22s} {g['source']:5s} "
            f"{g['start']:%Y-%m-%d}..{g['end']:%Y-%m-%d}  {g['store']}{status}"
        )


if __name__ == "__main__":
    cli()
