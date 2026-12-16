# This package is currently under active development!

This is an unofficial Python package and is not endorsed by NRCAN/RNCAN or other agencies. It is purely for the purposes of my own research.

# FireWX

FireWX calculates daily fire weather indices from gridded weather data in NetCDF format. Given a list of point locations, it extracts the hourly weather at the nearest grid point to each, determines when the fire season is active, and runs the Canadian Forest Fire Weather Index (FWI) System through that season. The resulting fire weather indices are written to a single `.csv`.

## What it does

For each location (and each year listed for that location), FireWX:

1. **Extracts the weather.** Reads hourly 10 m wind speed, 2 m air temperature, 2 m relative humidity and precipitation from NetCDF files, and selects the grid cell nearest to the location. Longitude conventions, units and time zones are standardized, so datasets with different formats can be handled by writing a dataset config file.

2. **Determines the fire season.** The season starts after the daily maximum temperature has exceeded a start threshold for a set number of consecutive days, and ends after it has stayed below a stop threshold for the same number of days. If more than one season is found in a year, only the longest is kept (McElhinny et al., 2020). Start and/or end dates can also be set manually per location and year.

3. **Calculates the FWI System indices.** On each active day, uses local noon temperature, relative humidity and wind speed, plus the 24-hour noon-to-noon precipitation total, to update the Fine Fuel Moisture Code (FFMC), Duff Moisture Code (DMC) and Drought Code (DC), and then derives the Initial Spread Index (ISI), Buildup Index (BUI) and Fire Weather Index (FWI). Additional indices are available when using the `FWI2025` system. The moisture codes are initialized on the first active day from user-supplied startup values, or from defaults specified in the config.

4. **Writes the output.** Results for all locations and years are combined and saved to `fwi_data.csv`, with the weather inputs, the fire season mask and the indices for each day.

## Calculation of Fire Weather Indices

Fire Weather Indices are calculated using the [CFFDRS_PY](https://github.com/cffdrs/cffdrs_py) and [NG-CFFDRS](https://github.com/nrcan-cfs-fire/cffdrs-ng) Github repositories for daily (FWI1987) and hourly (FWI2025) indices, respectively.

---

## Installation

Create and then activate a virtual environment with Python. For example:

```
python -m venv .venv
source .venv/bin/activate
```

Clone this repository:

```
git clone https://github.com/bobby-payne/firewx
```

Install the package in editable mode, along with its dependencies:

```
pip install -e firewx
```

That's it!

---

## How to Use

1. You will need to create an `.csv` file containing the years and locations (and optionally, fire season start dates and moisture code startups) for which you want to compute fire weather indices. See `example_startups.csv` for what this should look like. At minimum, there should be a `latitude`, `longitude`, and `year`, where longitude values use the West-Negative / East-Positive system, (i.e., in [-180, 180]). When `start_date`, `end_date`, `dc_startup`, etc. columns are empty or simply not present, these startup parameters will instead be estimated from the input weather data.

2. In `conf/models/` create a `[example_dataset].yaml`, replacing [example_dataset] with the name of the gridded data product. This config contains all the necessary information and configuration specific to the dataset. See `firewx/conf/models/example_dataset.yaml` for an example of how this should look. Note that the weather data is assumed to be hourly regardless of the FWI system being used.

3. Edit `conf/config.yaml` with the necessary information. This config includes general information that is not specific to the gridded data product, in addition to pointing to the model that you wish to use.

4. You should now be ready to run `firewx`. If the package is installed correctly in your Python environment, you should be able to run the package simply by entering the package name.
```
firewx
```
or alternatively,
```
python -m firewx
```
---

## Description of Modules

`cli.py` - Command line interface; where main() is found.

`configuration.py` - Class and methods related to opening and reading the config files.

`data_classes.py` - The gridded dataset is stored as an instance of the `DatasetModel` class; this is where the class is defined.

`data_io.py` - Methods related to opening, reading, and writing `netcdf` and `csv` files.

`data_proc.py` - Data processing; methods related to processing the gridded weather data themselves, such as unit conversion and user-defined transforms.

`fire_season.py` - Methods for computing the fire season mask.

`fwi_daily.py` - Methods for computing daily FWIs according to the FWI1987 system.

`utils.py` - Contains helper functions that don't fit elsewhere.

---

## Description of General Config Parameters

Found in `conf/config.yaml`.

`path_to_location_parameters` - Path to a `.csv` containing the locations at which to calculate indices and the relevant startup dates/values. Must contain `latitude`, `longitude` and `year` columns, with no duplicate (`latitude`, `longitude`, `year`) rows. Optional columns are `start_date`, `end_date` (format `YYYY-MM-DD`, in the same year as the row), `ffmc_startup`, `dmc_startup` and `dc_startup`. See `example_startups.csv`.

`output_directory` - The directory in which the output indices will be written (created if it does not exist). The output is saved in csv format as `fwi_data.csv`.

`lazy_load_data` - If `true`, the weather data is opened lazily with Dask and chunked according to `chunks` in the dataset config. This keeps memory use low but is slower. If `false`, all weather files are loaded fully into memory.

`dataset_name` - Name of the dataset-specific config to use. The file `conf/models/<dataset_name>.yaml` is loaded and merged with `config.yaml` (e.g. `"ERA5"` loads `conf/models/ERA5.yaml`).

`cffwis_version` - Version of the Canadian Forest Fire Weather Index System to use. `"FWI1987"` computes daily indices from local noon observations. `"FWI2025"` is the hourly system and **is not yet implemented**.

`crop` - Restricts the weather data and the startup rows to `start_year` through `final_year`, inclusive. Set either to `null` to leave that end unbounded.

`FFMC_default`, `DMC_default`, `DC_default` - Starting values for the Fine Fuel Moisture Code, Duff Moisture Code and Drought Code on the first day of the fire season. They are used for any location-year where the corresponding startup value is missing or blank in the location parameters file.

`season_start_temp` - Daily maximum temperature (°C) that must be exceeded for `season_consecutive_days` consecutive days for the fire season to start. The season becomes active the day after the final qualifying day.

`season_stop_temp` - Daily maximum temperature (°C) that the temperature must stay below for `season_consecutive_days` consecutive days for an active fire season to end. The season is inactive from the day after the final qualifying day.

`season_consecutive_days` - Number of consecutive days the start or stop temperature condition must hold. If a year contains several seasons, only the longest is kept. A `start_date` or `end_date` in the location parameters file overrides the temperature-derived date.

`overwinter` - Whether to carry the Drought Code over from the previous season. Currently unimplemented.

`carry_over_fraction` - Fraction of the previous season's final Drought Code carried into the next season. Only relevant if `overwinter` is `true`.

`wetting_efficiency_fraction` - Fraction of winter precipitation that is effective at recharging the Drought Code. Only relevant if `overwinter` is `true`.

## Description of Dataset Config Parameters

Found in `conf/models/<dataset_name>.yaml` (e.g. `ERA5.yaml`). Note that the weather data is assumed to be hourly, (not daily), regardless of the FWI system specified.

`time_coordinate_name`, `latitude_coordinate_name`, `longitude_coordinate_name` - Names of the time, latitude and longitude coordinates in the netcdf weather input files.

`longitude_convention` - Longitude convention of the dataset: `[0, 360]` or `[-180, 180]`. Datasets using `[0, 360]` are converted to `[-180, 180]` internally. Locations in the location parameters file must always use `[-180, 180]`.

`timezone` - Time zone of the dataset's time coordinate: `"UTC"` or `"LST"` (local standard time). If `"UTC"`, times are shifted to local standard time at each location using its time zone's standard-time offset (daylight saving is ignored), so that "noon" is local standard noon.

`chunks` - Dask chunk sizes for each dimension. Only used if `lazy_load_data` is `true`. Use `-1` for a single chunk along a dimension.

### Weather variables

Each of `wind_speed_10m`, `air_temperature_2m`, `relative_humidity_2m` and `precip_accumulation_1hr` has the same four options:

`path` - Path to the NetCDF file(s) for the variable. Wildcards are allowed (e.g. `era5_1hr_rh_2026_*.nc`); matching files are combined along their coordinates. Data must be hourly.

`variable_name` - Name of the variable inside the NetCDF file.

`units` - Units of the variable in the file; it is converted internally to km/h, °C, % and mm. Supported units are:
- Wind speed: `"m/s"`, `"km/h"` (or `"kph"`), `"mph"`, `"kts"`
- Temperature: `"K"`, `"C"`, `"F"`
- Relative humidity: `"%"`, or `null` if the data is a fraction between 0 and 1
- Precipitation: `"mm"`, `"cm"`, `"m"`, `"in"`

`transform` - Optional Python expression in `x` applied to the raw values *before* the unit conversion (e.g. `"x*1000"` to convert ERA5 total precipitation from m to mm, in which case set `units: "mm"`). Use `null` for no transformation.

## Output Variables

If using `FWI1987`, the following variables will be included in the output. Output is daily unless stated otherwise.
- `fire_season_mask`: A mask indicating where the fire season is active.
- `ws`: Noon wind speed.
- `temp`: Noon air temperature.
- `rh`: Noon relative humidity.
- `prec`: 24hr precipitation accumulation, from noon of the previous day to noon of the given day.
- `ffmc`: Fine fuel moisture code.
- `dmc`: Duff moisture code.
- `dc`: Drought code.
- `isi`: Initial spread index.
- `bui`: Buildup index.
- `fwi`: Fire weather index.

If using `FWI2025`, the following variables will be included in the output. Output is hourly unless stated otherwise.
- `fire_season_mask`: A mask indicating where the fire season is active.
- `ws`: Wind speed (km/h).
- `temp`: Air temperature (Celsius).
- `rh`: Relative humidity (%).
- `prec`: 1hr precipitation accumulation (mm).
- `ffmc`: Fine fuel moisture code.
- `dmc`: Duff moisture code.
- `dc`: Drought code.
- `isi`: Initial spread index.
- `bui`: Buildup index.
- `fwi`: Fire weather index.
- `dsr`: Daily severity rating.
- `gfmc`: Grassland fuel moisture code.
- `gsi`: Grassland spread index.
- `gfwi`: Grassland fire weather index.
- `grass_fuel_load`: Grass fuel load (kg/m^2).
- `percent_cured`: Degree of curing (%).
- `prec_cumulative`: Cumulative precipitation this rainfall (mm).
- `canopy_drying`: Consecutive hours of no rain (hr).
- `solrad`: Hourly solar radiation (kW/m^2).
- `sunrise`: Hour of sunrise (hr).
- `sunset`: Hour of sunset (hr).
- `sunlight_hours`: Number of hours of sunset (hr).
- `mcffmc`: Fine fuel moisture content (%).
- `mcgfmc_matted`: Grassland fuel moisture content for matted grass (%).
- `mcgfmc_standing`: Grassland fuel moisture content for standing grass (%).

## References

Canadian Forest Service Fire Danger Group, 2025: The 2025 update to the FWI system: Structure, changes and interpretation. Information Report GLC-X-42, Natural Resources Canada, Sault Ste. Marie, ON, 59 pp. doi:10.4095/st000101. [Link](https://ostrnrcan-dostrncan.canada.ca/entities/publication/6968cc8f-20b5-4a0c-a967-bff9540a22dd)

Lawson, B. D., and O. B. Armitage, 2008: Weather guide for the Canadian Forest Fire Danger Rating System. Natural Resources Canada, Canadian Forest Service, Northern Forestry Centre, Edmonton, Alberta. [Link](https://ostrnrcan-dostrncan.canada.ca/entities/publication/a07c4db5-6fd5-42e8-b45d-71c23cda22c9)

McElhinny, M., J. F. Beckers, C. Hanes, M. Flannigan, and P. Jain, 2020: A high-resolution reanalysis of global fire weather from 1979 to 2018 – overwintering the drought code. Earth System Science Data, 12 (3), 1823–1833, doi:10.5194/essd-12-1823-2020. [Link](https://essd.copernicus.org/articles/12/1823/2020/)

Van Wagner, C. E., 1987: Development and structure of the Canadian forest fire weather index system. Tech. rep., Ottawa. [Link](https://ostrnrcan-dostrncan.canada.ca/entities/publication/d96e56aa-e836-4394-ba29-3afe91c3aa6c)
