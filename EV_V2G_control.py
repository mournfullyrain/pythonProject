import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import utils


class EV_V2G_Control:
    def __init__(self, x_u, k_u, t_u, x_p, k_p, t_p, st, fp, p_run, contract, stay_in, ctrl_signal, i_num,
                 charge_curve_fast, charge_curve_normal, discharge_curve):
        """Basic parameters for EV_Charing_Model
        Si: The state of at station with SoC of i
        Di: The state of departure with SoC of i
        u_it: Transition probability to unplug from Si
        p_ijt: Transition probability to plug from Di
        St: the probability that EV stops, i.e., at parking lot, with time of t
        v_ijt: the probability that EV decide to discharge from Si

        fp: the proportion of fast charge facilities
        i: SOC, ranging from 0 to 100 in percentage, e.g., 0 empty and 100 full"""
        # np.random.seed(0)

        self.i_num = i_num

        self.i = 0
        self.Si = 0
        self.Di = 0

        self.u_it = 0
        self.p_ijt = 0
        self.v_ijt = 0
        self.st = st
        self.fp = fp

        """Parameters affecting state transition probability, i.e., affecting
        values of Pi, Qi
        x_u: The central point of the gradient in logistic function of u_it
        k_u: The coefficient of gradient change from zero to one in logistic function of u_it
        t_u: The coefficient of gradient central point change along time of logistic function of u_it
        c_jux:
        c_juk:
        c_juk1:

        x_p: The central point of the gradient in logistic function of p_it
        x_pv
        k_p: The coefficient of gradient change from zero to one in logistic function of p_it
        k_pv
        t_p: The coefficient of gradient central point change along time of logistic function of p_it
        c_jp: The coefficient of central change of the logistic function of p_ijt
        c_jv

        k_vj: The charging price related coefficient of gradient central point of V2G logistic function of  v_ijt
        k_vi: The SoC related related coefficient of gradient central point of V2G logistic function of v_ijt 
        x_v: The central point of the gradient in logistic function of v_ijt
        t_v: The coefficient of gradient central point change along time of logistic function of v_ijt
        c_jvx

        p_avg: the average price of future charging
        v_min: The minimum SoC that the EV can discharge
        p_run: the probability that the EV run in a specific mode (i-1 or i-2 for the next state)"""

        self.x_u = x_u
        self.k_u = k_u
        self.t_u = t_u

        self.x_p = x_p
        self.k_p = k_p
        self.t_p = t_p

        self.p_run = p_run

        self.contract_1 = contract
        self.stay_in = stay_in
        # self.contract_2 = contract_2[0]
        # self.contract_rate_2 = contract_2[1]
        self.ctrl_signal = ctrl_signal

        """EV state index                      
        Ps_di: pmf of in state Di
        Ps_Ci: pmf of in state Ci"""
        self.Si_long_run = []
        self.Di_long_run = []

        """In list transition parameters for analysis"""
        self.u_list = np.zeros(self.i_num)
        self.p_list = np.zeros(self.i_num)
        self.v_list = np.zeros(self.i_num)
        # self.s_list = []
        self.calculate_u_p_v_list()

        self.charge_curve_fast, self.charge_curve_normal, self.discharge_curve \
            = charge_curve_fast, charge_curve_normal, discharge_curve

        self.control_v_list()

        """Long run proportion"""
        self.M, self.C_list, self.D_list, self.state_list = self.formulate_Markov_chain()
        # print(self.v_list, self.ctrl_signal)

    # def set_datatype(self):
    #     # np.set_default_dtype('float32')
    #     pd.set_option('dtype', 'float128')

    def charging_curve(self):
        """The SoC is divided into 100 stage according to the charging time
        At fast charge, every unit time (15 min) the EV will charge:
        6 unit for SoC from 0 to 20
        10 unit for SoC from 21 to 50
        8 unit from 51 to 70
        6 unit from 71 to 80
        5 unit from 81 to 90
        2 unit from 90 to 95
        1 unit from 96 to 100

        At normal charge, every unit time (15 min) the EV will charge:
        2 unit from 0 to 10
        3 unit from 11 to 90
        2 unit from 91 to 95
        1 unit from 96 to 100

        While discharging, every unit time (15 min) the EV will discharge:
        EV cannot discharge with SoC from 0 to 20
        For SoC, the discharge rate:
        2 unit for all SoC
        """

        fast_charge_list = np.concatenate(
            (np.ones(21) * 6, np.ones(30) * 10, np.ones(20) * 8, np.ones(10) * 6, np.ones(10) * 5,
             np.ones(5) * 2, np.ones(5) * 1))
        normal_charge_list = np.concatenate((np.ones(11) * 2, np.ones(80) * 3, np.ones(5) * 2, np.ones(5 * 1)))

        return fast_charge_list, normal_charge_list
#已阅 创建快充，普充曲线列表
    def calculate_next_i(self, charge_curve, i):
        """Calculate next SoC based on charging curve"""
        # print(charge_curve[i] + i)
        # print(i)
        if i >= 99:
            next_state = 100
        elif charge_curve[int(i + charge_curve[i])] == charge_curve[i]:
            # print(i)
            next_state = i + charge_curve[i]
        else:
            j = 0
            while charge_curve[int(i + j)] != charge_curve[int(i + charge_curve[i])]:
                # print(int(i + charge_curve[j]))
                j = j + 1
                # print(j)

            time_fra = j / charge_curve[i]
            # print(j, time_fra)
            next_state = int(i + j + (1 - time_fra) * charge_curve[int(i + charge_curve[i])])

        return next_state
#已阅 计算不同电量i时，返回每15分钟的充电的下一电量

    def calculate_next_charging(self):
        """Formulate state transition indication list based on charging curve"""
        fast_charge_rate, normal_charge_rate = self.charging_curve()
        fast_next_list, normal_next_list = np.zeros(self.i_num), np.zeros(self.i_num)

        for i in range(self.i_num):
            next_i_fast = self.calculate_next_i(fast_charge_rate, i)
            next_i_normal = self.calculate_next_i(normal_charge_rate, i)
            fast_next_list[i] = next_i_fast
            normal_next_list[i] = next_i_normal

        fast_charge_list = np.vstack([fast_charge_rate, fast_next_list])
        normal_charge_list = np.vstack([normal_charge_rate, normal_next_list])

        return fast_charge_list, normal_charge_list
#已阅 返回0-100的电量中，每一个i所对应的下一电量和充电速率，的列表

    def calculate_u_p_v(self, i):
        """Calculate Pi and Qi for disconnection and connection probability"""
        u_it = (1 / (1 + np.exp(-self.k_u * (i - self.x_u * self.t_u)))) * (1 - (i) / 1000) + (i) / 1000
        # u_it = (1 / (1 + np.exp(-self.k_u * (i - self.x_u * self.t_u))))

        p_it = 1 / (1 + np.exp(-self.k_p * (- i + self.x_p * self.t_p)))

        v_j = 0
        # print(u_it)

        return u_it, p_it, v_j
#已阅 返回不同i下的u p v的概率
    def calculate_u_p_v_list(self):
        """Calculate transition probability varying with i and a fixed given j"""
        for i in range(self.i_num):
            self.u_list[i], self.p_list[i], self.v_list[i] = self.calculate_u_p_v(i)
            # print(self.calculate_u_p_v(i))
# 0-100的电量中，每一个i所对应的u,p,v，的列表
    def set_i(self, i):
        """Set current SOC"""
        self.i = i
#已阅
    def set_PQ_list(self, Pi_list, Qi_list):
        """Set value for Pi and Qi list from outer operation"""
        self.Pi_list = Pi_list
        self.Qi_list = Qi_list
##已阅，不懂
    def control_v_list(self):
        """Adjust V list for a control signal to control the charge/discharge behaviors
        Example: all discharge for v=1 and all charge for v=0"""
        # num_control = round((self.i_num - 1 - self.contract_1))
        # if self.ctrl_signal >=0 and self.ctrl_signal < 1:
        #     self.v_list_1 = np.ones(round(num_control * self.ctrl_signal))
        #     self.v_list_2 = np.zeros(round(num_control - num_control * self.ctrl_signal))
        #     self.discharge_list_1 = np.arange(self.contract_1, round(num_control * self.ctrl_signal) + 1) + 1
        #     self.discharge_list_2 = np.arange(round(num_control * self.ctrl_signal) + 1, self.i_num)
        #     self.v_list[self.contract_1: self.i_num] = np.hstack([self.v_list_1, self.v_list_2])
        #
        # elif self.ctrl_signal >=1 and self.ctrl_signal < 3:
        #     self.v_list_1 = np.ones(round(num_control * (self.ctrl_signal - 1) / 2)) * 3
        #     self.v_list_2 = np.ones(round(num_control - num_control * (self.ctrl_signal - 1)) / 2)
        #     self.discharge_list_1 = np.arange(self.contract_1, round(num_control * self.ctrl_signal) + 1) + 3
        #     self.discharge_list_2 = np.arange(round(num_control * self.ctrl_signal) + 1, self.i_num) + 1
        # else:
        #     self.v_list_1 = np.ones(round(num_control * (self.ctrl_signal - 3) / 3)) * 6
        #     self.v_list_2 = np.ones(round(num_control - num_control * (self.ctrl_signal - 3) / 3)) * 3
        #     self.discharge_list_1 = np.arange(self.contract_1, round(num_control * self.ctrl_signal) + 1) + 6
        #     self.discharge_list_2 = np.arange(round(num_control * self.ctrl_signal) + 1, self.i_num) + 3
        #
        # self.v_list[self.contract_1: self.i_num] = np.hstack([self.v_list_1, self.v_list_2])
        # num_control = (self.i_num - self.contract_1)
        # if self.ctrl_signal < 0:
        #     v_list_1 = np.ones(round(num_control + num_control * self.ctrl_signal)) * 0.5
        #     v_list_2 = np.ones(num_control - round(num_control + num_control * self.ctrl_signal)) * 1
        #     self.v_list[self.contract_1: self.i_num] = np.hstack([v_list_1, v_list_2])
        # else:
        #     v_list_1 = np.zeros(round(num_control * self.ctrl_signal))
        #     # print('control signal: ', self.ctrl_signal)
        #     v_list_2 = np.ones(num_control - round(num_control * self.ctrl_signal)) * 0.5
        #     self.v_list[self.contract_1: self.i_num] = np.hstack([v_list_1, v_list_2])

        """New strategy: proportional v_list control"""
        num_control = (self.i_num - self.contract_1)
        v_list_1 = np.ones(num_control) * (- self.ctrl_signal + 1) / 2
        self.v_list[self.contract_1: self.i_num] = v_list_1
        # if self.ctrl_signal < 0:
        #     v_list_1 = np.ones(round(num_control + num_control * self.ctrl_signal)) * 0.5
        #     v_list_2 = np.ones(num_control - round(num_control + num_control * self.ctrl_signal)) * 1
        #     self.v_list[self.contract_1: self.i_num] = np.hstack([v_list_1, v_list_2])
        # else:
        #     v_list_1 = np.zeros(round(num_control * self.ctrl_signal))
        #     # print('control signal: ', self.ctrl_signal)
        #     v_list_2 = np.ones(num_control - round(num_control * self.ctrl_signal)) * 0.5
        #     self.v_list[self.contract_1: self.i_num] = np.hstack([v_list_1, v_list_2])
        # """New strategy, all v_list is -1, but the amount of charging is decided"""
        # self.v_list[self.contract_1: self.i_num] = np.ones(self.i_num - self.contract_1)
        # self.discharge_curve = utils.control_discharge_curve(self.ctrl_signal, self.discharge_curve)

        # elif self.ctrl_signal >= 0:
        #     v_list_1 = np.zeros(round(num_control * self.ctrl_signal))
        #     v_list_2 = np.ones(num_control - round(num_control * self.ctrl_signal)) * 0.5
        #     self.v_list[self.contract_1: self.i_num] = np.hstack([v_list_1, v_list_2])
        # else:
        #     self.v_list[self.contract_1: self.i_num] = np.ones(self.i_num - self.contract_1) * 0.5
#不懂
    def formulate_Markov_chain(self):
        """Calculate Ps_di and Ps_ci with corresponding Pi and Di

        State 0 ~ 100: S0 to S100
        State 101 ~ 201: Di to D100"""
        M = pd.DataFrame(np.zeros([self.i_num * 2, self.i_num * 2]))

        """The special case for at station: charging from 0 to 1
        For at station, EV can only charge or change to idol
        The next state depend on fast charge facilities proportion"""
        M.iloc[0, self.charge_curve_fast[1, 0].astype(int)] += (1 - self.u_list[0]) * self.fp
        M.iloc[0, self.charge_curve_normal[1, 0].astype(int)] += (1 - self.u_list[0]) * (1 - self.fp)
        M.iloc[0, self.i_num] += self.u_list[0]

        """From SoC 1 ~ 99 for at station
        For at station, EV can charge, V to G, or departure， self.charge_curve_fast[1, i + 1]代表充电的下一时间步的电量"""
        for i in range(self.i_num - 2):
            M.iloc[i + 1, self.charge_curve_fast[1, i + 1].astype(int)] += (1 - self.v_list[i + 1]) * (
                        1 - self.u_list[i + 1]) * self.fp
            M.iloc[i + 1, self.charge_curve_normal[1, i + 1].astype(int)] += (1 - self.v_list[i + 1]) * (
                        1 - self.u_list[i + 1]) * (1 - self.fp)

            M.iloc[i + 1, self.discharge_curve[1, i + 1].astype(int)] += self.v_list[i + 1] * (1 - self.u_list[i + 1])

            M.iloc[i + 1, i + self.i_num + 1] += self.u_list[i + 1]

        """For SoC 100, the EV can only V to G or departure new additional feature: additional just stay at the charging station"""
        M.iloc[self.i_num - 1, self.i_num - 1] = self.stay_in * (1 - self.u_list[self.i_num - 1])
        M.iloc[self.i_num - 1, self.discharge_curve[1, self.i_num - 1].astype(int)] += (1 - self.u_list[
            self.i_num - 1]) * (1 - self.stay_in)
        M.iloc[self.i_num - 1, self.i_num * 2 - 1] += self.u_list[self.i_num - 1]

        """For special case of EV at departure
        For EV of SoC is 0, the EV can only stop or go to station
        In particular, the EV have to move to station given a probability, or such state will be absorbing"""
        M.iloc[self.i_num, self.i_num] += self.st
        M.iloc[self.i_num, 0] += (1 - self.st)

        """For SoC 1 ~ 100 for departure, EV can run, stay idol, or go to station"""
        for i in range(self.i_num - 1):
            """the offset is 102"""
            M.iloc[i + self.i_num + 1, max(i + self.i_num, self.i_num)] += (1 - self.st) * (
                        1 - self.p_list[i + 1]) * self.p_run
            M.iloc[i + self.i_num + 1, max(i + self.i_num - 1, self.i_num)] += (1 - self.st) * (
                        1 - self.p_list[i + 1]) * (1 - self.p_run)

            M.iloc[i + self.i_num + 1, i + self.i_num + 1] += self.st

            M.iloc[i + self.i_num + 1, i + 1] += (1 - self.st) * self.p_list[i + 1]

        # long_run_proportion = np.linalg.matrix_power(M, 1000)[0, :]
        # long_run_proportion = utils.solve_lrp(M.to_numpy())
        # Ci_list = long_run_proportion[:self.i_num]
        # Di_list = long_run_proportion[self.i_num:]

        return M.to_numpy(), None, None, None

#返回马尔科夫V2G转移矩阵
    def calculate_charge(self, C_list, D_list):
        """计算不同i的平均充电速度，行驶过程中的加权平均能耗率，不同i的总充电，不同i的总放电，不同i的运行使用电量"""
        average_charging_rate = self.fp * self.charge_curve_fast[2, :] + (1 - self.fp) * self.charge_curve_normal[2, :]
        average_run_rate = self.p_run + 2 * (1 - self.p_run)
        total_charge = np.sum(np.multiply(C_list, np.multiply(average_charging_rate, np.multiply(
            (np.ones(self.i_num) - self.u_list), (np.ones(self.i_num) - self.v_list)))))
        total_discharge = np.sum(np.multiply(C_list, np.multiply(
            self.discharge_curve[2, :], np.multiply(self.v_list, (np.ones(self.i_num) - self.u_list)))))
        total_use = np.sum(np.multiply(D_list, (np.ones(self.i_num) - self.p_list) * (1 - self.st))) * average_run_rate

        average_charge_level = sum(np.multiply(C_list, np.arange(101)) + np.multiply(D_list, np.arange(101)))
        net_charge = total_charge - total_use - total_discharge
        # print(total_charge, total_use, total_discharge)
        # print(average_charge_level + net_charge)
        expected_next_i = average_charge_level + net_charge
        # print(average_charge_level, net_charge)

        return average_charge_level, net_charge, expected_next_i























