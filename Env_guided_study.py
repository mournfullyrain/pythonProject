import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandapower as pn
from PolyPower_1 import PolyPower
from EV_V2G_control import EV_V2G_Control
from EV_traffic import EV_traffic
# from setting import Setting
import utils
from making_data import MakingData
import pandas as pd
from data_generator import RealDataGenerator

class Env_guided_study:
    def __init__(self):

        super(Env_guided_study, self).__init__()
        """Parameters related to RL training"""
        # setting = Setting()
        data = MakingData()
        self.action_space = spaces.Box(low=-1, high=1, shape=(11,), seed=0)
        np.random.seed(13407)

        self.EV_list = np.array([9, 10, 19, 23, 27, 28]) - 1
        self.EV_num = len(self.EV_list)

        self.observation_space = spaces.Box(
            low=0,
            high=10,
            shape=(33 * 2 + 11 + self.EV_num * 12 + self.EV_num * 2,),
            dtype=np.float64,
            seed=0
        )
        self.state = []  # whole PolyPower and EV control env
        self.count = 1

        """Parameters to initialize PolyPower and EV environment"""
        self.i_num = 101
        self.x_u, self.k_u, self.t_u = 65, 0.15, 1
        self.x_p, self.k_p, self.t_p = 30, 0.25, 1
        self.st, self.fp, self.p_run = 0.1, 1, 0.5
        self.stay_in = 0
        self.contract = 60
        self.control_signal = 1
        self.charge_curve_fast, self.charge_curve_normal, self.discharge_curve = utils.charging_curve(self.i_num)

        self.net = pn.networks.case33bw()
        self.gen_list = np.array([3, 6, 16, 32]) - 1
        # self.gen_list = np.array([])
        # self.gen_pw_list = np.array([])
        self.gen_pw_list = [1, 1, 1, 1]

        self.CBD_list = np.arange(0, 3)
        self.residential_list = np.arange(3, 6)
        self.EV_fleet_num = 420
        self.EV_battery_capacity = 100
        self.EV_pw_list = np.ones(self.EV_num) * self.EV_fleet_num * self.EV_battery_capacity / 1000
        self.renewable_list = np.array([6, 7, 8, 9, 10, 28, 29, 22, 25, 26, 33]) - 1
        self.renewable_pw_list = np.ones(len(self.renewable_list)) * 100

        self.GCI_curve_ext = np.ones(101) * 0.6
        self.GCI_curve_PV = np.zeros(101)
        self.GCI_curve_EV = np.zeros(101)
        self.efficiency_curve, self.GCI_curve = utils.GCI_curve(36, 0.2, 5, 0.6)
        self.GCI_curve = np.vstack([self.GCI_curve_ext, self.GCI_curve, self.GCI_curve, self.GCI_curve, self.GCI_curve,
                                    self.GCI_curve_PV, self.GCI_curve_PV, self.GCI_curve_PV, self.GCI_curve_PV,
                                    self.GCI_curve_PV, self.GCI_curve_PV, self.GCI_curve_PV, self.GCI_curve_PV,
                                    self.GCI_curve_PV, self.GCI_curve_PV, self.GCI_curve_PV, self.GCI_curve_EV,
                                    self.GCI_curve_EV, self.GCI_curve_EV, self.GCI_curve_EV, self.GCI_curve_EV,
                                    self.GCI_curve_EV, self.GCI_curve_EV, self.GCI_curve_EV, self.GCI_curve_EV,
                                    self.GCI_curve_EV, self.GCI_curve_EV, self.GCI_curve_EV, self.GCI_curve_EV])
        self.penalty_factor = 500
        self.penalty_threshold = 0.0475

        self.pp = PolyPower(self.net, self.EV_list, self.EV_pw_list,
                            self.gen_list, self.gen_pw_list, self.renewable_list, self.renewable_pw_list,
                            self.GCI_curve, self.penalty_factor, self.penalty_threshold, verbose=0)

        """Data read from outside CSV files"""
        # self.load_data = setting.load_data_test
        # self.load_data_norm = utils.normalize_dataframe(self.load_data)
        # self.renewable_output = setting.PV_data_test
        # self.renewable_output_norm = utils.normalize_dataframe(self.renewable_output)
        # self.PV_data_forcast = setting.PV_data_test
        # self.PV_data_forcast_norm = utils.normalize_dataframe(self.PV_data_forcast)
        # self.data_length = self.load_data.shape[0]
        # self.time_stamps = setting.time_stamps_test

        # self.load_data = data.load_data_train
        # self.load_data_norm = utils.normalize_dataframe(self.load_data)
        # self.renewable_output = data.PV_data_train
        # self.renewable_output_norm = utils.normalize_dataframe(self.renewable_output)
        # self.PV_data_forcast = data.PV_data_train
        # self.PV_data_forcast_norm = utils.normalize_dataframe(self.PV_data_forcast)
        # self.data_length = self.load_data.shape[0]
        # self.time_stamps = data.time_stamp

        load_data_residential_sample = pd.read_csv('load_sample_residential.csv').iloc[:, 1]
        load_data_commercial_sample = pd.read_csv('load_sample_commercial.csv').iloc[:288, 1]
        PV_data_sample = pd.read_csv('PV_data_sample.csv').iloc[:, 1]
        wind_data_sample = pd.read_csv('wind_data_sample.csv').iloc[:, 1]

        day_length = 30
        load_num = 33
        pv_num = 7
        wind_num = 4
        city_index = [9, 10, 11, 12, 13, 14, 15]
        residential_index = [19, 23, 26, 27, 28]
        data_generator = RealDataGenerator(day_length, load_num, wind_num, pv_num, city_index, residential_index,
                                           load_data_residential_sample, load_data_commercial_sample, wind_data_sample,
                                           PV_data_sample)

        PV_data_test, load_data_test, time_stamp_test = data_generator.get_test_data()
        self.load_data = load_data_test
        self.load_data_norm = utils.normalize_dataframe(self.load_data)
        self.renewable_output = PV_data_test
        self.renewable_output_norm = utils.normalize_dataframe(self.renewable_output)
        self.PV_data_forcast = PV_data_test
        self.PV_data_forcast_norm = utils.normalize_dataframe(self.PV_data_forcast)
        self.data_length = self.load_data.shape[0]
        self.time_stamps = time_stamp_test

        """Essential variables for EV environment"""
        self.C_list, self.D_list, self.state_list = (np.zeros([self.EV_num, self.i_num]),
                                                     np.zeros([self.EV_num, self.i_num]),
                                                     np.zeros([self.EV_num, self.i_num * 2]))
        self.C_dist = np.zeros([12, self.EV_num])



    def reset(self, seed=None, options=None, test=True):

        self.start_point = 0
        if test:
            self.trajectory_length = self.data_length - 2
        else:
            self.trajectory_length = 100

        time_stamp = self.time_stamps[self.start_point]
        transition_matrix, self.st, self.x_u, self.x_p, self.stay_in = utils.formulate_transition_matrix(time_stamp, self.EV_num, self.CBD_list, self.residential_list)

        new_ctrl_signal_reset = np.ones(self.EV_num)
        ev_instances = []
        for i in range(self.EV_num):
            ev = EV_V2G_Control(self.x_u, self.k_u, self.t_u, self.x_p, self.k_p, self.t_p, self.st, self.fp,
                                self.p_run, self.contract, self.stay_in, new_ctrl_signal_reset[i], self.i_num,
                                self.charge_curve_fast, self.charge_curve_normal, self.discharge_curve)
            ev_instances.append(ev)
        ev_traffic = EV_traffic(ev_instances, traffic_transition=transition_matrix, vehicle_num=5000, previous_state_list=None)
        ev_traffic.solve_state_list()

        self.state_list = ev_traffic.state_list
        self.C_list, self.D_list,_ = utils.extract_state_list(self.state_list, self.EV_num, self.i_num)
        average_charge_list, station_charge, EV_action, net_charge_list, next_i_list = ev_traffic.calculate_charge(self.C_list, self.D_list)
        EV_output = EV_action * self.EV_pw_list[0] / 100 * 4


        """Update PS load and generation data"""
        self.pp.update_load_gen_PV_EV(np.ones(33) * self.load_data.mean().mean(), np.zeros(len(self.gen_list)), self.renewable_output.iloc[self.start_point, :], np.zeros(self.EV_num))
        curtail_EV, curtail_PV, _, _ = self.pp.run_CEF()
        C_dist, D_dist, _ = utils.extract_EV_distribution(self.C_list, self.D_list)

        total_PV = self.renewable_output.iloc[self.start_point + self.count, :].sum()
        total_load = self.load_data.iloc[self.start_point + self.count, :].sum()
        total_EV = sum(EV_output)
        expected_output = max(total_load - total_PV + total_EV, 0)

        obs = np.hstack([self.pp.En, self.PV_data_forcast.iloc[self.start_point + 1, :], C_dist, D_dist, expected_output])
        # print(obs.shape)
        # print(obs, obs[35])
        # print('reset complete')

        """Initializing training"""
        # print(f"average reward of previous episode: {self.cumulative_reward / self.trajectory_length}")
        # self.cumulative_reward = 0
        self.count = 0

        return obs, {'curtail_EV': curtail_EV, 'curtail_PV': curtail_PV}

    def step(self, action, count, next=True):
        """The step function for taking an action and returning next state and reward"""

        """First, taking an action, the action consists of diesel [0, 5] output and EV control signal [-1, 1]"""
        # print('step call')
        # print(action)

        new_ctrl_signal = np.ones(self.EV_num) * 1 # control signal
        # print(new_ctrl_signal)
        ev_instances = []
        time_stamp = self.time_stamps[self.start_point + self.count]
        transition_matrix, self.st, self.x_u, self.x_p, self.stay_in = utils.formulate_transition_matrix(time_stamp, self.EV_num, self.CBD_list, self.residential_list)
        for i in range(self.EV_num):
            # print(new_ctrl_signal[i])
            ev = EV_V2G_Control(self.x_u, self.k_u, self.t_u, self.x_p, self.k_p, self.t_p, self.st, self.fp,
                                 self.p_run, self.contract, self.stay_in, min(new_ctrl_signal[i], 1), self.i_num,
                                 self.charge_curve_fast, self.charge_curve_normal, self.discharge_curve)
            ev_instances.append(ev)
        ev_traffic = EV_traffic(ev_instances, traffic_transition=transition_matrix, vehicle_num=5000, previous_state_list=self.state_list)

        average_charge_list, station_charge, EV_action, net_charge_list, next_i_list = ev_traffic.calculate_charge(self.C_list, self.D_list)
        # EV_output = net_charge_list
        EV_output = EV_action * self.EV_pw_list[0] / 100 * 4
        # print(EV_output)


        diesel_output = action[self.EV_num : -1] + 1 # offset for diesel output [0, 2], ext_grid is considered as 1
        # print(self.EV_num)
        ext_grid_output = (action[-1] + 1) / 2
        total_PV = self.renewable_output.iloc[self.start_point + self.count, :].sum()
        total_load = self.load_data.iloc[self.start_point + self.count, :].sum()
        total_EV = sum(EV_output)
        expected_output = max(total_load - total_PV + total_EV, 0)
        # print('env total load', total_load)
        # print(total_EV)
        diesel_output = np.clip(np.array(min((expected_output - expected_output * ext_grid_output), sum(self.gen_pw_list))
                                         / (np.sum(diesel_output)) * diesel_output), 0, self.gen_pw_list[0])
        # print(diesel_output)


        """Calculate next NCEI"""
        self.pp.update_load_gen_PV_EV(self.load_data.iloc[self.start_point + self.count, :], diesel_output,
                                      self.renewable_output.iloc[self.start_point + self.count, :], EV_output)
        curtail_EV, curtail_PV, truncate, info = self.pp.run_CEF()
        # print(self.pp.net.res_storage)


        """Calculate reward"""
        if truncate:
            carbon_emission, penalty = -500, -500
            cost = 1000
            reward = -1000
        else:
            carbon_emission, penalty, voltage_info = self.pp.total_carbon_emission()
            # self.pre_penalty = self.pre_penalty * self.penalty_decay + penalty * self.penalty_decay
            reward = -np.sqrt(carbon_emission) / 2
            cost = np.clip(penalty, a_min=0, a_max=100) / 10  # Cost is the penalty
        # self.cumulative_reward += reward
        # print(reward)
        """Next EV state"""


        if next:
            self.state_list = self.state_list @ ev_traffic.M_
            self.C_list, self.D_list, _ = utils.extract_state_list(self.state_list, self.EV_num, self.i_num)
            # self.count += 1
        C_dist, D_dist, _ = utils.extract_EV_distribution(self.C_list, self.D_list)
        next_soc_ = np.sum(np.multiply(np.arange(0, 101), self.C_list)) + np.sum(np.multiply(np.arange(0, 101), self.D_list))
        self.count = count

        """Observation"""
        obs = np.hstack([self.pp.En, self.PV_data_forcast.iloc[self.start_point + self.count + 1, :], C_dist, D_dist, expected_output])

        if self.count >= self.trajectory_length:
            termination_flag = True
        else:
            termination_flag = False
        # print(obs)
        # print('step complete')

        return obs, reward, termination_flag, truncate, {"next_soc" : next_soc_, "diesel_output": info['total_diesel_output'], 'ev_control': new_ctrl_signal,
                                                      "curtail_EV": curtail_EV, "curtail_PV": curtail_PV, "total_curtail": curtail_EV + curtail_PV,
                                                      "count": self.count, 'expected_output': expected_output, 'total_output': info['total_output'],
                                                      'total_ext_output' : info['ext_grid_output'], "pl": info['pl'], 'position': self.start_point + self.count,
                                                         'total_EV_output': total_EV, 'load': np.sum(self.load_data.iloc[self.start_point + self.count, :]),
                                                         'renewable_output': np.sum(self.renewable_output.iloc[self.start_point + self.count, :]),
                                                         'actual_carbon' : carbon_emission, 'penalty': cost, 'voltage_info' : voltage_info,
                                                         'load_info':self.pp.net.load.iloc[:, 2].to_numpy(), 'storage_info': self.pp.net.res_storage.iloc[:, 0].to_numpy()}






