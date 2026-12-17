import logging
import xarray as xr

from .configuration import get_config
from .utils import initialize_logger, track_execution_time, get_coordinate_pairs
from .data_classes import DatasetFull, DatasetLocation
from .fire_season import compute_fire_season_mask
from .fwi import compute_fwi
from .data_io import save_fwi_data


@track_execution_time
def main():

    initialize_logger()

    # Load config
    config = get_config()

    logging.info("Opening and initializing dataset...")
    dataset = DatasetFull(config)
    logging.info(f"Success!\n")

    # Define iterator for all lat/lon pairs 
    coordinate_pairs = get_coordinate_pairs(dataset.latitude_values, dataset.longitude_values)

    # Loop over all years and locations
    fire_weather_indices_dataset_list = []

    logging.info("Computing FWIs...")
    for i, (latitude, longitude) in enumerate(coordinate_pairs):

        print(f"{i+1} / {len(coordinate_pairs)}: ", latitude, longitude)
        # create dataset object specifically for the given location
        dataset_loc = DatasetLocation(dataset, latitude, longitude)

        # Preprocess the data at this location
        dataset_loc.process_data_for_location()

        # Compute fire season mask
        dataset_loc.fire_season_mask = compute_fire_season_mask(config, dataset_loc)

        # Compute fire weather indices
        fire_weather_indices_dataset_list.append(
            compute_fwi(config, dataset_loc)
            )

    # Concatenate all location FWIs into single Dataset
    fire_weather_indices_dataset = xr.combine_by_coords(fire_weather_indices_dataset_list)

    # Save as netcdf
    logging.info(f"✏️ Saving to directory {config.output_directory}...")
    model = config.dataset_name
    out_name = f"fwi_{model}_daily" if dataset.cffwis_version.upper() == 'FWI1987' else f"fwi_{model}_hourly"
    save_fwi_data(fire_weather_indices_dataset, config.output_directory, file_name=f"{out_name}.nc")