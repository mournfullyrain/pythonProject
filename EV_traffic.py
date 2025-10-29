import numpy as np
import pandas as pd

import utils
from EV_V2G_control import EV_V2G_Control

class EV_traffic:
    def __init__(self, ev_instance_list, previous_state_list, vehicle_num, traffic_transition=None, congestion_matrix=None):
        # np.random.seed(0)

        self.ev_instance_list = ev_instance_list
        self.previous_state_list = previous_state_list
        self.vehicle_num = vehicle_num
        self.M_list = []
        self.i_num = 101

        for i in range(len(ev_instance_list)):
            self.M_list.append(ev_instance_list[i].M)

        self.st = ev_instance_list[0].st

        self.traffic_transition = traffic_transition
        self.EV_num = len(self.M_list)
        self.M_dimension = self.EV_num * 303

        self.M = np.zeros([self.M_dimension + self.i_num, self.M_dimension + self.i_num])
        self.M_ = np.zeros([self.M_dimension + self.i_num, self.M_dimension + self.i_num])
        self.M_1 = np.zeros([self.M_dimension + self.i_num, self.M_dimension + self.i_num])

        if self.traffic_transition is None:
            """generate a balanced transition matrix"""
            self.traffic_transition = np.ones([self.EV_num + 1, self.EV_num + 1]) / (self.EV_num + 1)

        # print(self.traffic_transition.shape)

        self.state_list = None
        self.road_capacity = 100
        self.transition_M = np.zeros([self.EV_num, self.EV_num]) # 记录不同区域内车辆的转移数量
        if congestion_matrix is None:
            self.congestion_flag = False
            self.conjestion_M = np.zeros([self.EV_num, self.EV_num]) # 记录不同区域的已经堵车的数量
        else:
            self.congestion_flag = True
            self.conjestion_M = congestion_matrix

        # self.wait_list = np.zeros([self.M_dimension, self.M_dimension]) # matrix for traffic congestion
        # self.stay_M = np.zeros([self.EV_num, self.EV_num]) # 记录不同地区的车辆留在该区域的数量

        self.formulate_large_M()


    def formulate_large_M(self):
        for i in range(self.EV_num):
            self.M[i * 303 : i * 303 + 202, i * 303 : i * 303 + 202] = self.M_list[i]
            self.M_[i * 303 : i * 303 + 202, i * 303 : i * 303 + 202] = self.M_list[i]

        # self.M_ = self.M

        # self.M = pd.DataFrame(self.M)


        for i in range(self.EV_num):
            # i for the start region
            for j in range(self.i_num):
                # j for different SoC
                if j > 10:
                    self.M_[self.EV_num * 303 + j, self.EV_num * 303 + j] = self.st  # stop
                    self.M_[i * 303 + self.i_num + j, self.EV_num * 303 + j - 2] = (
                            self.traffic_transition[i, -1] * self.M[
                        i * 303 + self.i_num + j, i * 303 + self.i_num + j - 2])  # transit to rural
                    self.M_[self.EV_num * 303 + j, self.EV_num * 303 + j - 1] = self.traffic_transition[-1, -1] * (
                            1 - self.st)  # run but do not transit
                    self.M_[self.EV_num * 303 + j, i * 303 + self.i_num + j - 2] = self.traffic_transition[-1, i] * (
                            1 - self.st)  # transit back
                if j < 5:
                    self.M_[self.EV_num * 303 + j, i * 303 + self.i_num + j - 2] = self.traffic_transition[-1, i] * (self.EV_num + 1) / self.EV_num
                for k in range(self.EV_num):
                    # k for different regions for transition
                    if j > 10:
                        self.M_[i * 303 + self.i_num + j, k * 303 + self.i_num + j - 2] = (
                                self.traffic_transition[i, k] * self.M[i * 303 + self.i_num + j, i * 303 + self.i_num + j - 2])

        self.M_1 = self.M_

        # print(self.previous_state_list)
        if self.previous_state_list is not None:
            for i in range(self.EV_num):
                for j in range(self.i_num):
                    for k in range(self.EV_num):
                        if j > 10 and i != k:
                            # print(self.previous_state_list)
                            self.transition_M[i, k] += self.M_[i * 303 + self.i_num + j, k * 303 + self.i_num + j - 2] * self.previous_state_list[i * 303 + self.i_num + j]
                            self.conjestion_M[i, k] += self.M_[
                                                           i * 303 + self.i_num + j, k * 303 + self.i_num * 2 + j] * \
                                                       self.previous_state_list[i * 303 + self.i_num + j]


            self.transition_M *= self.vehicle_num
            self.conjestion_M *= self.vehicle_num

            for i in range(self.EV_num):
                for j in range(self.i_num):
                    for k in range(self.EV_num):
                        # if j > 5:
                        if (self.transition_M[i, k] + self.conjestion_M[i, k]) > self.road_capacity: # 现在转移的和已经堵车的数量之和超过道路承载能力

                            multiplier = min(self.transition_M[i, k], self.road_capacity) / self.transition_M[i, k]
                            assert multiplier <= 1
                            self.M_1[i * 303 + self.i_num + j, k * 303 + self.i_num + j - 2] = self.M_[i * 303 + self.i_num + j, i * 303 + self.i_num + j - 2] * multiplier # 直接转移的概率
                            self.M_1[i * 303 + self.i_num + j, k * 303 + self.i_num * 2 + j] = self.M_[i * 303 + self.i_num + j, i * 303 + self.i_num + j - 2] * (1 - multiplier) # 转移到堵车状态的概率


                        remaining_capacity = self.road_capacity - self.transition_M[i, k]
                            # else:
                            #     transsition_p = (self.road_capacity - self.transition_M[i, k]) / self.conjestion_M[i, k] # 从堵车转移到区域的概率
                            #     assert transsition_p <= 1
                            #     self.M_1[i * 303 + self.i_num + j, k * 303 + self.i_num + j - 2] = transsition_p
                        congestion_multiplier = min(max(self.conjestion_M[i, k], remaining_capacity) / (self.conjestion_M[i, k] + 1e-3), 1)
                        # print(congestion_multiplier, remaining_capacity, self.conjestion_M[i, k], self.transition_M[i, k])
                        assert congestion_multiplier <= 1
                        self.M_1[k * 303 + self.i_num * 2 + j, max(k * 303 + self.i_num + j - 2, k * 303 + self.i_num)] = congestion_multiplier
                        self.M_1[k * 303 + self.i_num * 2 + j, k * 303 + self.i_num * 2 + j] = 1 - congestion_multiplier

                        if self.congestion_flag:
                            self.conjestion_M[i, k] -= self.M_1[k * 303 + self.i_num * 2 + j, k * 303 + self.i_num * 2 + j] * self.previous_state_list[i * 303 + self.i_num * 2 + j] * self.vehicle_num
                            print(self.conjestion_M,
                                  self.M_1[k * 303 + self.i_num * 2 + j, k * 303 + self.i_num * 2 + j])
                            assert self.conjestion_M[i, k] >= 0
            # print(pd.DataFrame(np.sum(self.M_, axis=1)))
            # assert np.sum(self.M_1) == self.M_1.shape[0]
        # if self.previous_state_list is not None:
        #
        #
        #     for i in range(self.EV_num):
        #         for j in range(self.i_num):
        #             if j > 10:
        #                 self.transition_M[i, i] += self.traffic_transition[i, i] * self.M_[
        #                 i * 202 + self.i_num + j, i * 202 + self.i_num + j] * self.previous_state_list[i]
        #             for k in range(self.EV_num):
        #                 if j > 10 and i != k:
        #                     self.transition_M[i, k] += self.traffic_transition[i, k] * self.M_[i * 202 + self.i_num + j, k * 202 + self.i_num + j - 2] * self.previous_state_list[i]
        #     self.transition_M *= self.vehicle_num
        #
        #
        #     for i in range(self.EV_num):
        #         for k in range(self.EV_num):
        #             if i != k:
        #                 if self.transition_M[i, k] > self.road_capacity: # 超过道路的承载能力
        #                     self.wait_list[i, k] += (self.transition_M[i, k] - self.road_capacity) # 将剩余的车辆放入wait list
        #                     stay_p = self.wait_list[i, k] / (self.previous_state_list[i] * self.vehicle_num)  # 实际上堵车的概率总和, 需要加上本来stay的概率
        #                     transit_p = self.road_capacity / (self.previous_state_list[i] * self.vehicle_num) # 实际上transit的概率的总和
        #
        #
        #                     transit_m = transit_p / np.sum(self.M_[i * 202 + self.i_num : i * 202 + self.i_num + 101, k * 202 + self.i_num : k * 202 + self.i_num + 101])
        #
        #                     assert transit_m >= 1




        # if self.previous_state_list is not None:
        #     """判断是否有超过最大承载量的车流量"""
        #     for i in range(self.EV_num):
        #         for k in range(self.EV_num):
        #             if self.transition_M[i, k] > self.road_capacity:
        #                 self.wait_list[i, j] += k
        #                 self.M_[]


        # print(self.previous_state_list)
        # print(np.sum(self.M_1, axis=1))
        # print(np.sum(self.transition_M, axis=1))
        # print(self.transition_M)
        # exit()

                    # if j < 5:
                    #     self.M_[self.EV_num * 202, ]
                        # self.M_[i * 202 + self.i_num + j, -1] = (self.traffic_transition[i, -1] * self.M[i * 202 + self.i_num + j, i * 202 + self.i_num + j - 2])
                        # self.M_[-1, i * 202 + self.i_num + j] = (self.traffic_transition[i, -1] * self.M[
                        #     i * 202 + self.i_num + j, i * 202 + self.i_num + j - 2])

        # state_list = utils.solve_lrp_gpu(self.M_)


    def solve_state_list(self):
        self.state_list = utils.solve_lrp_gpu(self.M_)

    def calculate_charge(self, C_list, D_list):
        avg_charge_list = []
        net_charge_list = []
        average_station_charge = []
        EV_action_list = []
        next_i_list = []
        for i in range(len(self.ev_instance_list)):
            ev = self.ev_instance_list[i]
            average_charging_rate = (ev.fp * ev.charge_curve_fast[2, :] + (1 - ev.fp) * ev.charge_curve_normal[2, :])
            average_run_rate = ev.p_run + 2 * (1 - ev.p_run)
            total_charge = np.sum(np.multiply(C_list[i], np.multiply(average_charging_rate, np.multiply(
                (np.ones(ev.i_num) - ev.u_list), (np.ones(ev.i_num) - ev.v_list)))))
            total_discharge = np.sum(np.multiply(C_list[i], np.multiply(
                ev.discharge_curve[2, :], np.multiply(ev.v_list, (np.ones(ev.i_num) - ev.u_list)))))
            # total_use = (np.sum(np.multiply(D_list[i], (np.ones(ev.i_num) - ev.p_list) * (1 - ev.st))) * average_run_rate
            #              + sum(D_list[-1] * sum(self.traffic_transition[-1, :]) * 2) / len(self.ev_instance_list))

            total_use = (
                    np.sum(np.multiply(D_list[i], (np.ones(ev.i_num) - ev.p_list) * (1 - ev.st))) * average_run_rate
                    + sum(D_list[-1] * sum(self.traffic_transition[-1, :-1]) * 2 * (1 - ev.st) + D_list[-1] *
                          self.traffic_transition[-1, -1] * (1 - ev.st)) / len(self.ev_instance_list))

            average_charge_level = sum(np.multiply(C_list[i], np.arange(101)) + np.multiply(D_list[i], np.arange(101)))
            net_charge = total_charge - total_use - total_discharge
            EV_action = total_charge - total_discharge
            EV_action_list.append(EV_action)
            # print(total_charge, total_use, total_discharge)
            # print(average_charge_level + net_charge)
            expected_next_i = average_charge_level + net_charge
            # print(average_charge_level, net_charge)
            avg_charge_list.append(average_charge_level)
            average_station_charge.append(sum(np.multiply(C_list[i], np.arange(101))))
            net_charge_list.append(net_charge)
            next_i_list.append(expected_next_i)

        # use_departure = sum(D_list[-1] * sum(self.traffic_transition[-1, :]) * 2)


        return avg_charge_list, average_station_charge, np.array(EV_action_list), np.array(net_charge_list), next_i_list





