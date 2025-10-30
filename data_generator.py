import numpy as np
import pandas as pd
from scipy.stats import weibull_min, beta


class DataGenerator:
    def __init__(self, day_length, total_length, load_num=2, wind_num=1, solar_num=1, city_index=None):
        """
        Initialize the DataGenerator class.

        Parameters:
        - day_length: Length of a day in hours (e.g., 24 hours)
        - total_length: Total length of the data to be generated (e.g., '30d' for 30 days)
        - load_num: Number of load features (e.g., 2 for city and residential areas)
        - wind_num: Number of wind features (e.g., 1 for one wind turbine)
        - solar_num: Number of solar features (e.g., 1 for solar power)
        - city_num: List of indices indicating which load profiles correspond to cities
        """
        if city_index is None:
            city_index = [0]
        else:
            city_index = np.array(city_index) - 1
        self.day_length = day_length  # Hours in a day (24 hours)
        self.total_length = pd.to_timedelta(total_length).days  # Convert total length to days
        self.time_resolution = 15 / 60  # 15 minutes resolution, converted to hours
        self.data_points_per_day = int(day_length / self.time_resolution)  # 96 points per day

        self.load_num = load_num  # Number of load profiles (e.g., city and residential areas)
        self.wind_num = wind_num  # Number of wind profiles
        self.solar_num = solar_num  # Number of solar profiles
        self.city_num = city_index  # Indices of city load profiles

        # Total data length in number of points
        self.data_length = self.total_length * self.data_points_per_day

        # Create time stamps (hours of the day) for each 15-minute interval
        self.time_stamps = np.tile(np.linspace(0, day_length, self.data_points_per_day, endpoint=False),
                                   self.total_length)

        self.time_stamps_round = self.time_stamps * 4

    def generate_load_data(self):
        """Generate load data for cities and residential areas with opposite daily cycles."""
        load_data = np.zeros((self.data_length, self.load_num))

        # City load profile (higher during work hours)
        base_city_load = 0.15
        amplitude_city = 0 # 0.05
        city_load_profile = base_city_load + amplitude_city * np.sin(2 * np.pi * self.time_stamps / self.day_length)

        # Residential load profile (higher in mornings and evenings)
        base_residential_load = 0.13
        amplitude_residential = 0 # 0.05
        residential_load_profile = base_residential_load + amplitude_residential * np.cos(
            2 * np.pi * self.time_stamps / self.day_length)

        # Assign city load profile or residential load profile based on index
        for i in range(self.load_num):
            if i in self.city_num:
                load_data[:, i] = city_load_profile
            else:
                load_data[:, i] = residential_load_profile

        # Add unique noise to each load profile after assignment
        noise_std = 0.01
        load_data += np.random.normal(0, noise_std, load_data.shape)

        return np.clip(load_data, a_min=0.01, a_max=1)

    def generate_wind_data(self):
        """Generate wind speed data using Weibull distribution."""
        wind_data = np.zeros((self.data_length, self.wind_num))

        # Generate wind speed for each time step
        k = 2  # Weibull shape parameter
        c = 0.5  # Weibull scale parameter (average wind speed)

        for i in range(self.wind_num):
            wind_data[:, i] = weibull_min.rvs(k, scale=c, size=self.data_length)

        return wind_data

    def generate_solar_data(self):
        """
        Generate solar irradiance data using Beta distribution with a daily cycle.
        Solar power is only available during daylight hours (e.g., 6 AM to 6 PM).
        """
        solar_data = np.zeros((self.data_length, self.solar_num))

        # Define daylight hours (e.g., 6 AM to 6 PM)
        start_hour = 6
        end_hour = 18

        # Create a mask for daylight hours
        daylight_mask = (self.time_stamps >= start_hour) & (self.time_stamps <= end_hour)

        for i in range(self.solar_num):
            alpha = 2
            beta_param = 1
            max_irradiance = 1  # Maximum irradiance value (normalized)

            # Daily cycle (max at noon, zero at night and outside daylight hours)
            daily_cycle = np.clip(np.sin(np.pi * (self.time_stamps - start_hour) / (end_hour - start_hour)), 0, 1)

            # Generate solar irradiance using Beta distribution and apply the daylight mask
            solar_irradiance = max_irradiance * beta.rvs(alpha, beta_param, size=self.data_length) * daily_cycle
            solar_irradiance[~daylight_mask] = 0  # Set irradiance to zero outside daylight hours

            solar_data[:, i] = solar_irradiance

        return solar_data

    def generate_data(self):
        """Generate combined load, wind, and solar data."""
        # Generate load data
        load_data = np.clip(self.generate_load_data(), a_min=0.001, a_max=1)

        # Generate wind data
        wind_data = np.clip(self.generate_wind_data(), a_min=0, a_max=1)

        # Generate solar data
        solar_data = np.clip(self.generate_solar_data(), a_min=0, a_max=1)

        return load_data, wind_data, solar_data

    def get_time_series(self):
        """Get the time series in pandas datetime format."""
        start_time = pd.Timestamp('2023-01-01 00:00:00')  # Example start date
        time_series = pd.date_range(start=start_time, periods=self.data_length, freq='15min')
        return time_series


class RealDataGenerator:
    def __init__(self, day_length, load_num, wind_num, solar_num, city_index, residential_index,
                 load_data_residential_sample, load_data_commercial_sample, wind_data_sample, solar_data_sample):
        self.day_length = int(day_length / 3)
        self.load_num = load_num
        self.wind_num = wind_num
        self.solar_num = solar_num
        self.city_index = np.array(city_index) - 1
        self.residential_index = np.array(residential_index) - 1
        self.load_data_residential_sample = np.array(load_data_residential_sample)
        self.load_data_commercial_sample = np.array(load_data_commercial_sample)
        self.wind_data_sample = np.array(wind_data_sample)
        self.solar_data_sample = np.array(solar_data_sample)

        self.data_length = self.day_length * 96 * 3
        self.load_data = np.ones([self.data_length, self.load_num]) * 0.1
        self.solar_data = np.zeros([self.data_length, self.solar_num])
        self.wind_data = np.zeros([self.data_length, self.wind_num])

        self.time_stamps = np.tile(np.arange(96),
                                   self.day_length * 3)

        self.fill_load_data()
        self.add_noise()




    def fill_load_data(self):
        for i in self.residential_index:
            for j in range(self.day_length):
                self.load_data[j * 96 * 3 : j * 96 * 3 + 96 * 3, i] = self.load_data_residential_sample * 10

        for i in self.city_index:
            for j in range(self.day_length):
                self.load_data[j * 96 * 3 : j * 96 * 3 + 96 * 3, i] = self.load_data_commercial_sample * 20

        for i in range(self.wind_num):
            for j in range(self.day_length):
                self.wind_data[j * 96 * 3 : j * 96 * 3 + 96 * 3, i] = self.wind_data_sample

        for i in range(self.solar_num):
            for j in range(self.day_length):
                self.solar_data[j * 96 * 3 : j * 96 * 3 + 96 * 3, i] = self.solar_data_sample



    def add_noise(self):
        self.load_data += np.random.normal(0, 0.001, (self.data_length, self.load_num))
        self.solar_data += np.random.normal(0, 0.001, (self.data_length, self.solar_num))
        self.wind_data += np.random.normal(0, 0.001, (self.data_length, self.wind_num))

        self.load_data = np.clip(self.load_data, a_min=0.001, a_max=10)
        self.solar_data = np.clip(self.solar_data, a_min=0, a_max=10)
        self.wind_data = np.clip(self.wind_data, a_min=0, a_max=10)

    def get_data(self):
        PV_data = np.hstack([self.solar_data, self.wind_data])

        return PV_data, self.load_data

    def get_train_data(self):
        PV_data, load_data = self.get_data()

        train_proportion = 0.8
        PV_data_train = PV_data[: int(self.data_length * train_proportion), :]
        load_data_train = load_data[: int(self.data_length * train_proportion), :]

        return pd.DataFrame(PV_data_train), pd.DataFrame(load_data_train)

    def get_test_data(self):
        PV_data, load_data = self.get_data()
        train_proportion = 0.8
        PV_data_test = PV_data[int(self.data_length * train_proportion) :, :]
        load_data_test = load_data[int(self.data_length * train_proportion) :, :]
        time_stamp_test = self.time_stamps[int(self.data_length * train_proportion) :]

        return pd.DataFrame(PV_data_test), pd.DataFrame(load_data_test), time_stamp_test
