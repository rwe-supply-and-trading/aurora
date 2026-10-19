#!/usr/bin/env python
"""Copyright (c) RWE Supply & Trading GmbH. Licensed under the MIT license.

Load sources.json / geos.json and derive latent spatial indices.

Resolved relative to this file, not the CLI's: SLURM stages a submitted batch
script into /var/spool/slurmd, so __file__ inside channelize.py is the spool
path on a compute node.
"""

import datetime
import json
import re
from pathlib import Path

import numpy as np
from forecast_utils import get_spatial_indices_from_bounds

DIR = Path(__file__).resolve().parent


def load(kind: str) -> dict:
    """Read sources.json or geos.json."""
    return json.loads((DIR / f"{kind}.json").read_text())


def _entry(kind: str, name: str) -> dict:
    """One entry, with start/end parsed to datetimes."""
    entries = load(kind)
    if name not in entries:
        raise KeyError(f"unknown {kind} entry {name!r}; have {sorted(entries)}")
    entry = dict(entries[name])
    entry["start"] = datetime.datetime.fromisoformat(entry["start"])
    entry["end"] = datetime.datetime.fromisoformat(entry["end"])
    return entry


def source(name: str) -> dict:
    """One sources.json entry."""
    return _entry("sources", name)


def geo(name: str) -> dict:
    """One geos.json entry."""
    return _entry("geos", name)


def derive_indices(g: dict) -> np.ndarray:
    """Flat spatial_location indices for a latent geo's bounds."""
    return get_spatial_indices_from_bounds(
        lat_range=tuple(g["lat_range"]), lon_range=tuple(g["lon_range"])
    )


def write_indices(name: str, indices: np.ndarray) -> None:
    """Write derived indices back into geos.json, numeric arrays on one line."""
    geos = load("geos")
    geos[name]["indices"] = [int(i) for i in indices]
    text = json.dumps(geos, indent=2)
    text = re.sub(r"\[\s+(-?[\d.,\s]+?)\s+\]", lambda m: f"[{' '.join(m.group(1).split())}]", text)
    (DIR / "geos.json").write_text(text + "\n")
