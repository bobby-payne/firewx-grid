import logging

from .data_io import (
    get_wx_data,
)
from .data_proc import (
    convert_dataset_UTC_to_LST,
    select_time_range,
    select_gridpoint,
    convert_dataset_longitude_range,
    apply_transform,
    apply_unit_conversion,
    select_noon_values,
    convert_precipitation_hourly_to_daily,
)
from .utils import (
    get_timezone_UTC_offset,
)


class DatasetFull:
    
    def __init__(self, config):

        # Each config parameter becomes an attribute of the instance
        self.config = config
        for key, value in self.config.data.items():
            setattr(self, key, value)

        # Open weather data, do pre-processing, load into memory, then set as attributes of the instance
        self.wx_data_dict = get_wx_data(self.config)

        # Get latitude/longitude
        for i, (var_name, dataset) in enumerate(self.wx_data_dict.items()):

            # Convert longitude to appropriate convection
            if self.longitude_convention == [0, 360]:
                dataset = convert_dataset_longitude_range(self.config, dataset, to_centered=True)

            # Assumes all input wx variables share the same latitude/longitude grid
            if i == 0:
                self.longitude_values = dataset[self.longitude_coordinate_name].values
                self.latitude_values = dataset[self.latitude_coordinate_name].values

            # Store
            self.wx_data_dict[var_name] = dataset


class DatasetLocation:

    def __init__(self, dataset_obj, latitude, longitude):

        # Each config parameter becomes an attribute of the instance
        self.latitude = latitude
        self.longitude = longitude
        self.utc_offset = get_timezone_UTC_offset(latitude, longitude)

        self.wx_data_dict = dataset_obj.wx_data_dict
        self.config = dataset_obj.config
        for key, value in self.config.data.items():
            setattr(self, key, value)


    def process_data_for_location(self):
        """
        Process weather data for the current location (latitude, longitude) set in the instance.
        Applies preprocessing, transformations, and unit conversions to each dataset.
        Sets the processed datasets as attributes of the instance.
        """

        time_coordinate_name = self.time_coordinate_name

        for i, (var_name, dataset) in enumerate(self.wx_data_dict.items()):

            dataset = dataset.copy()

            # Preprocessing for longitude and grid point selection
            dataset = select_gridpoint(self.config, dataset, self.latitude, self.longitude)

            # Preprocessing for time conversion and time range selection
            # NOTE: Converting to LST assumes select_nearest_gridpoint has been applied
            if self.timezone == 'UTC':
                dataset = convert_dataset_UTC_to_LST(self.config, dataset, self.utc_offset)  
            dataset = select_time_range(self.config, dataset, self.crop["start_year"], self.crop["final_year"])

            # Retrieve post-crop start year and end year (assumes all vars share same time coord & range)
            if i == 0:
                self.start_year = dataset[self.time_coordinate_name].dt.year.min()
                self.final_year = dataset[self.time_coordinate_name].dt.year.max()

            # Apply transformations and unit conversions
            dataset = apply_transform(self.config, var_name, dataset)
            dataset = apply_unit_conversion(self.config, var_name, dataset)

            # Compute and store daily values if using CFFWIS 1987 daily system
            if self.cffwis_version == "FWI1987":
                if var_name == "precip_accumulation_1hr":
                    setattr(
                        self,
                        "precip_accumulation_24hr",
                        convert_precipitation_hourly_to_daily(self.config, dataset)
                        )
                else:
                    setattr(
                        self,
                        var_name + "_noon",
                        select_noon_values(self.config, dataset)
                    )

            # Daily maximum temperature is required for fire season computation
            if var_name == "air_temperature_2m":
                setattr(
                    self,
                    "air_temperature_2m_daymax",
                    dataset.resample({time_coordinate_name: "1D"}).max()
                )

            # Dataset is loaded into memory at this point
            if self.lazy_load_data:
                logging.info(f"Loading {var_name} data into memory... this may take a while!")
                dataset = dataset.compute()

            # Set as attribute
            setattr(self, var_name, dataset)