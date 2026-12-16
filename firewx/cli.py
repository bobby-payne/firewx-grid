import logging
import numpy as np

from .configuration import get_config
from .utils import initialize_logger, track_execution_time
from .data_classes import DatasetFull, DatasetLocation
from .fire_season import compute_fire_season_mask
from .fwi import compute_fwi


@track_execution_time
def main():

    initialize_logger()

    # Load config
    config = get_config()

    logging.info("Opening and initializing dataset...")
    dataset = DatasetFull(config)
    logging.info(f"Success!\n")

    # Define iterator for all lat/lon pairs
    iter_coordinates = zip(dataset.latitude_values.flatten(), dataset.longitude_values.flatten())

    # Loop over all years and locations
    fire_weather_indices_dataframe_list = []

    for (latitude, longitude) in iter_coordinates:

        # create dataset object specifically for the given location
        dataset_loc = DatasetLocation(dataset, latitude, longitude)

        # Preprocess the data at this location
        dataset_loc.process_data_for_location()

        for year in np.arange(config.start_year, config.final_year):

            # Compute fire season mask
            dataset_loc.fire_season_mask = compute_fire_season_mask(config, dataset_loc)

            # Compute fire weather indices
            fire_weather_indices_dataframe_list.append(
                compute_fwi(config, dataset_loc)
                )

    # Concatenate all location FWIs into single Dataset

    # Save as netcdf (TBD)