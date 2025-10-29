from data_generator import DataGenerator
import numpy as np
import pandas as pd

class MakingData():
    def __init__(self):
        day_length = 24
        total_length = '30d'
        load_num = 33
        pv_num = 7
        wind_num = 4
        city_index = [9, 10, 11, 12, 13, 14, 15]

        data_generator = DataGenerator(day_length, total_length, load_num, wind_num, pv_num, city_index)
        load_data, wind_data, solar_data = data_generator.generate_data()

        data_length = load_data.shape[0]

        PV_data = np.hstack([solar_data, wind_data])

        train_proportion = 0.8

        self.time_stamp = data_generator.time_stamps_round

        self.load_data_train = pd.DataFrame(load_data[:int(data_length * train_proportion), :])
        self.PV_data_train = pd.DataFrame(PV_data[:int(data_length * train_proportion), :])

        self.load_data_test = pd.DataFrame(load_data[int(data_length * train_proportion):, :])
        self.PV_data_test = pd.DataFrame(PV_data[int(data_length * train_proportion):, :])


