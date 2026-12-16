import os
import logging
import xarray as xr
from glob import glob


def open_mfdataset_eager(path, **kwargs):
    """Open one or more NetCDF files WITHOUT Dask lazy-loading and load into memory.

    Args:
        path: Path to the NetCDF file(s). Can include wildcards.
        **kwargs: Additional keyword arguments forwarded to `xr.open_dataset`.

    Returns:
        xr.Dataset: Combined dataset from all matching files.
    """

    files = sorted(glob(path))

    if not files:
        raise FileNotFoundError(f"No files found matching: {path}")

    datasets = []

    for file in files:
        ds = xr.open_dataset(file, **kwargs)
        ds.load()  # Load data into memory, without Dask
        datasets.append(ds)
        ds.close()

    if len(datasets) == 1:
        return datasets[0]

    return xr.combine_by_coords(datasets)


def get_wx_data(config, **kwargs):
    """Fetch weather data based on the provided configuration.

    Args:
        config: Configuration object containing paths and settings for weather data.
        **kwargs: Additional keyword arguments forwarded to `xr.open_mfdataset`.

    Returns:
        dict[str, xr.DataArray]: Dictionary containing weather data.
    """
    if config.lazy_load_data:

        chunks = config.chunks
        return {
            "wind_speed_10m": xr.open_mfdataset(config.wind_speed_10m['path'], chunks={}, **kwargs).chunk(chunks),
            "air_temperature_2m": xr.open_mfdataset(config.air_temperature_2m['path'], chunks={}, **kwargs).chunk(chunks),
            "relative_humidity_2m": xr.open_mfdataset(config.relative_humidity_2m['path'], chunks={}, **kwargs).chunk(chunks),
            "precip_accumulation_1hr": xr.open_mfdataset(config.precip_accumulation_1hr['path'], chunks={}, **kwargs).chunk(chunks),
        }
    
    else:
        
        return {
            "wind_speed_10m": open_mfdataset_eager(config.wind_speed_10m['path'], **kwargs),
            "air_temperature_2m": open_mfdataset_eager(config.air_temperature_2m['path'], **kwargs),
            "relative_humidity_2m": open_mfdataset_eager(config.relative_humidity_2m['path'], **kwargs),
            "precip_accumulation_1hr": open_mfdataset_eager(config.precip_accumulation_1hr['path'], **kwargs),
        }


def save_fwi_data(fwi_data, output_directory, file_name="fwi_data.csv", **kwargs):
    """Save FWI data to a CSV file.

    Args:
        fwi_data (pd.DataFrame): DataFrame containing FWI data.
        output_directory (str): Directory to save the output CSV file.
        file_name (str, optional): Name of the output CSV file. Default is "fwi_data.csv".
        **kwargs: Additional keyword arguments forwarded to
            pd.DataFrame.to_csv().
    """
    os.makedirs(output_directory, exist_ok=True)
    output_path = os.path.join(output_directory, file_name)
    try: 
        fwi_data.to_csv(output_path, **kwargs)
    except Exception as e:
        logging.error(f"Failed to save FWI data: {e}")
        raise