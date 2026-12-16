import logging
import pandas as pd

from .configuration import get_config
from .utils import initialize_logger, track_execution_time
from .data_classes import DatasetModel
from .fire_season import compute_fire_season_mask
from .fwi import compute_fwi
from .data_io import save_fwi_data


@track_execution_time
def main():

    initialize_logger()

    # Load config
    config = get_config()

    logging.info("Opening and initializing dataset...")
    dataset = DatasetModel(config)
    logging.info(f"Success! Detected {dataset.number_of_locations} unique locations.\n")

    # Iterate over each location using the dataset's iterator method
    fire_weather_indices_dataframe_list = []

    for i, _ in enumerate(dataset.iter_location(), start=1):

        logging.info(f"Starting on location {i} / {dataset.number_of_locations}...")

        logging.info(f"⛈️ Processing weather data...")
        dataset.process_data_for_location()

        logging.info("🔥 Computing fire season mask...")
        dataset.fire_season_mask = compute_fire_season_mask(config, dataset)

        logging.info("📊 Computing fire weather indices...")
        fire_weather_indices_dataframe_list.append(
            compute_fwi(config, dataset)
            )

        logging.info(f"Success! Finished processing location {i} / {dataset.number_of_locations}.\n")

    logging.info(f"✏️ Saving to directory {config.output_directory}...")
    fire_weather_indices_dataframe = pd.concat(fire_weather_indices_dataframe_list, ignore_index=False)
    model = config.dataset_name
    out_name = f"fwi_{model}_daily" if dataset.cffwis_version.upper() == 'FWI1987' else f"fwi_{model}_hourly"
    save_fwi_data(fire_weather_indices_dataframe, config.output_directory, file_name=f"{out_name}.csv")