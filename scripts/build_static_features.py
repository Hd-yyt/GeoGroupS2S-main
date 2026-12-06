from pathlib import Path
import argparse

import numpy as np
import xarray as xr
import ensaio
from global_land_mask import globe


def build_static_features(data_dir: Path, output_path: Path | None = None):
    pressure_sample = next((data_dir / "pressure_level_1.5").glob("*.zarr"))
    ds = xr.open_dataset(pressure_sample, engine="zarr")
    target_lats = ds.latitude.values
    target_lons = ds.longitude.values

    topo_path = ensaio.fetch_earth_topography(version=1)
    topo = xr.load_dataarray(topo_path)

    topo = topo.assign_coords(
        longitude=((topo.longitude + 360) % 360)
    ).sortby("longitude")
    _, unique_indices = np.unique(topo.longitude.values, return_index=True)
    topo = topo.isel(longitude=np.sort(unique_indices))
    topo_interp = topo.interp(
        latitude=target_lats,
        longitude=target_lons,
        method="linear",
    ).values.astype(np.float32)

    # Orography uses terrain height above sea level only.
    orography = np.maximum(topo_interp, 0.0)
    max_height = float(np.max(orography)) if np.max(orography) > 0 else 1.0
    orography = np.log1p(orography) / np.log1p(max_height)

    lon_grid, lat_grid = np.meshgrid(target_lons, target_lats)
    lon_for_mask = ((lon_grid + 180.0) % 360.0) - 180.0
    land_sea_mask = globe.is_land(lat_grid, lon_for_mask).astype(np.float32)

    if output_path is None:
        output_path = data_dir / "static" / "static_features_1.5deg.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        feature_names=np.array(["orography", "land_sea_mask"], dtype=object),
        latitude=target_lats.astype(np.float32),
        longitude=target_lons.astype(np.float32),
        orography=orography.astype(np.float32),
        land_sea_mask=land_sea_mask.astype(np.float32),
    )
    print(f"static features saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/S2S")
    parser.add_argument("--output_path", default=None)
    args = parser.parse_args()

    output_path = Path(args.output_path) if args.output_path else None
    build_static_features(Path(args.data_dir), output_path)


if __name__ == "__main__":
    main()
