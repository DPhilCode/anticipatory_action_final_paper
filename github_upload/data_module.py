from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rioxarray as rxr


DISTRICT_NAME = "Purba Medinipur"
RASTER_FILENAME = "landscan-india-2023.tif"
SHAPEFILE_FILENAME = "geoBoundaries-IND-ADM2.shp"


def _base_paths(base_dir: str | Path) -> tuple[Path, Path]:
    root = Path(base_dir)
    return root / RASTER_FILENAME, root / SHAPEFILE_FILENAME


@lru_cache(maxsize=4)
def load_population_context(
    base_dir: str | Path,
    district_name: str = DISTRICT_NAME,
) -> tuple[object, gpd.GeoDataFrame, pd.DataFrame]:
    """
    Clip the population raster to the requested district and return the raster,
    district boundary, and pixel dataframe.

    The resulting dataframe is the spatial backbone used by the app, optimizer,
    comparison routines, and runtime tests.
    """
    raster_path, shapefile_path = _base_paths(base_dir)

    population_raster = rxr.open_rasterio(raster_path, masked=True)
    districts = gpd.read_file(shapefile_path)
    district = districts.loc[districts["shapeName"] == district_name].copy()
    if district.empty:
        raise ValueError(f"District '{district_name}' was not found in the shapefile.")

    district = district.to_crs(population_raster.rio.crs)
    clipped = population_raster.rio.clip(district.geometry, district.crs, drop=True)

    if "band" in clipped.dims:
        clipped = clipped.squeeze(dim="band", drop=True)

    clipped = clipped.where(clipped != clipped.rio.nodata)
    df = clipped.to_dataframe(name="Population").reset_index()
    df = df.dropna(subset=["Population"]).reset_index(drop=True)

    required = {"x", "y", "Population"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Clipped raster is missing required columns: {sorted(missing)}")

    df["Population"] = pd.to_numeric(df["Population"], errors="coerce").fillna(0.0)
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["x", "y"]).reset_index(drop=True)
    df["Cell_ID"] = np.arange(len(df), dtype=int)

    pixel_df = df[["Cell_ID", "x", "y", "Population"]].copy()
    return clipped, district, pixel_df


def load_population_grid(
    base_dir: str | Path,
    district_name: str = DISTRICT_NAME,
) -> pd.DataFrame:
    """
    Load the clipped population grid used as the optimization cell set.
    """

    _, _, pixel_df = load_population_context(base_dir=base_dir, district_name=district_name)
    return pixel_df.copy()


def assign_groups(
    df: pd.DataFrame,
    method: str = "x_bands",
    num_groups: int = 4,
) -> pd.DataFrame:
    """
    Create analyst-defined groups over the pixel grid.

    In the paper, these groups should be described as policy partitions chosen by
    the analyst, such as spatial bands, sub-regions, or vulnerability strata.
    """
    if df.empty:
        out = df.copy()
        out["Group"] = []
        return out

    out = df.copy()
    method = str(method).strip().lower()
    num_groups = max(int(num_groups), 1)

    if method == "existing":
        if "Group" not in out.columns:
            raise ValueError("The dataframe has no existing Group column.")
    elif method == "x_bands":
        out["Group"] = pd.cut(
            out["x"],
            bins=num_groups,
            labels=False,
            include_lowest=True,
            duplicates="drop",
        )
    elif method == "y_bands":
        out["Group"] = pd.cut(
            out["y"],
            bins=num_groups,
            labels=False,
            include_lowest=True,
            duplicates="drop",
        )
    elif method == "quadrants":
        x_mid = float(out["x"].median())
        y_mid = float(out["y"].median())
        out["Group"] = (out["x"] > x_mid).astype(int) + 2 * (out["y"] > y_mid).astype(int)
    elif method == "population_quantiles":
        ranks = out["Population"].rank(method="first")
        out["Group"] = pd.qcut(ranks, q=num_groups, labels=False, duplicates="drop")
    elif method == "vulnerability_quantiles":
        if "Vulnerability" not in out.columns:
            raise ValueError("Vulnerability must exist before using vulnerability_quantiles.")
        ranks = out["Vulnerability"].rank(method="first")
        out["Group"] = pd.qcut(ranks, q=num_groups, labels=False, duplicates="drop")
    else:
        raise ValueError(
            "group method must be one of: existing, x_bands, y_bands, quadrants, "
            "population_quantiles, vulnerability_quantiles"
        )

    out["Group"] = out["Group"].fillna(0).astype(int).map(lambda g: f"G{g + 1:02d}")
    return out


def sample_population_grid(
    df: pd.DataFrame,
    sample_size: int,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Sample a subset of cells for runtime tests while preserving columns needed by
    the optimizer.
    """
    if sample_size >= len(df):
        sampled = df.copy()
    else:
        sampled = df.sample(n=int(sample_size), random_state=random_seed).copy()

    sampled = sampled.reset_index(drop=True)
    sampled["Cell_ID"] = np.arange(len(sampled), dtype=int)
    return sampled
