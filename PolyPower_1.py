import pandapower as pn
import pandas as pd
import numpy as np
import utils

class PolyPower:
    """This is to calculate the CEF in power system
    Eg: ECEF, ejected CEF, Kx1 colum vector"""
    def __init__(self, net, EV_bus_list=None, EV_max_output_list=None, gen_bus_list=None, gen_pw_list=None,
                 renewable_list=None, PV_pw_list=None, GCI_curves=None, penalty_factor=100, penalty_threshold=10, verbose=True, load_data=None, gen_output_data=None,
                 PV_output_data=None, EV_output_data=None):

        np.random.seed(0)

        self.net = net
        self.GCI = []
        self.EV_bus_list = EV_bus_list
        self.EV_pw_list = EV_max_output_list
        self.gen_bus_list = gen_bus_list
        self.gen_pw_list = gen_pw_list
        self.renewable_list = renewable_list
        self.PV_pw_list = PV_pw_list
        self.GCI_curves = GCI_curves
        self.create_power_system()

        self.load_data = load_data
        self.gen_output_data = gen_output_data
        self.renewable_output_data = PV_output_data
        self.EV_output_data = EV_output_data

        self.bus_num, self.gen_num, self.line_num = utils.basic_param(self.net)
        self.diesel_num = len(self.gen_bus_list)
        self.QP_ratio = utils.defualt_QP_ratio(self.net)
        """For cost process"""
        self.penalty_factor = penalty_factor
        self.penalty_threshold = penalty_threshold
        # print(self.gen_num)

        self.verbose = verbose

        """Necessary variables in run_CEF predefine"""
        self.gen_list = None
        # self.bus_num, self.gen_num, self.line_num = None, None, None
        self.Pg = None
        self.Eg = None
        self.Rg = None
        self.line_info = None
        self.Pb = None
        self.Pn = None
        self.En = None

        #     pass
        # else:
        #     self.obtain_dynamic_GCI(GCI_curves)
        # # print(self.bus_num, self.gen_num, self.line_num)
        # # print(pd.DataFrame(self.gen_list))
        # self.Pg = self.formulate_Pg()
        # self.Eg = self.formulate_Eg(self.GCI)
        # self.Rg = np.dot(self.Pg.to_numpy(), self.Eg)
        # # print('Rg: ', pd.DataFrame(self.Rg))
        # self.line_info = utils.gather_line(net)
        # # print("line_info: \n", self.line_info)
        # self.Pb = self.formulate_Pb()
        # self.Pn = self.formulate_Pn()
        # self.En = self.calculate_En()
        # self.EV_bus_list = EV_bus_list
        # self.EV_max_output_list = EV_max_output_list



    def formulate_Pg(self): #发电机功率
        """Formulate Pg, an NxK matrix, N for node and K for gen_num"""
        gen_list = utils.gather_gen_1(self.net)
        Pg = pd.DataFrame(np.zeros([self.bus_num, self.gen_num]))
        # print(gen_list.iloc[0, 0])

        j = 0
        for i in range(self.gen_num):
            Pg.iloc[int(gen_list.iloc[i, 0]), j] += gen_list.iloc[i, 1]
            j = j + 1

        return Pg

    def formulate_Eg(self, GCI): # 发电机碳排放系数
        """Rg: ECEF, ejected CEF, Kx1 colum vector"""
        GCI = np.array(GCI)
        # Eg = GCI * gen_list.iloc[:, 1].to_numpy()
        # print(Eg)
        return GCI

    def formulate_Pb(self): # branch的功率
        """Pb: NxN square matrix"""
        Pb = pd.DataFrame(np.zeros([self.bus_num, self.bus_num]))
        for i in range(self.line_info.shape[0]):
            Pb.iloc[self.line_info.iloc[i, 0], self.line_info.iloc[i, 1]] += self.line_info.iloc[i, 2]

        return Pb.to_numpy()

    def formulate_Pn(self): #母线注入功率
        """Pn: NxN square diagonal matrix, representing the inflow flux of each bus"""
        # print(pd.DataFrame(np.vstack([self.Pb, self.Pg.to_numpy().transpose()])))
        # print(self.Pb)
        # print(np.dot(np.ones(self.bus_num + self.gen_num).transpose(), np.vstack([self.Pb, self.Pg.to_numpy().transpose()])))
        # print(np.vstack([self.Pb, self.Pg.to_numpy().transpose()]).shape)
        Pn = np.diag(np.ones(self.bus_num + self.gen_num) @ np.vstack([self.Pb, self.Pg.to_numpy().transpose()]))

        # print(Pn)
        return Pn

    def calculate_En(self): #计算母线碳排放强度
        """NCEI, Nx1 vector"""
        # print(pd.DataFrame(self.Pn - self.Pb.transpose()))
        matrix = self.Pn - self.Pb.transpose()
        # diag_indices = np.diag_indices_from(matrix)
        # matrix[diag_indices] = np.where(matrix[diag_indices] == 0, 0.001, matrix[diag_indices])

        En = np.dot(np.linalg.inv(matrix), self.Rg)

        return En

    """Power System Related"""
    def create_power_system(self):
        pn.create.create_load(self.net, 0, 0.1, 0.06)
        # print(self.net.load)
        # exit()
        # print(self.net.bus.iloc[:, 1])
        self.net.ext_grid.iloc[0, 6] = 100
        self.net.ext_grid.iloc[0, 8] = 100
        self.net.ext_grid.iloc[0, 9] = -100
        # self.net.load.iloc[:, 3] = self.net.load.iloc[:, 3] * 10
        self.net.bus.iloc[:, 1] = 33
        for i in range(len(self.EV_bus_list)):
            pn.create.create_storage(self.net, self.EV_bus_list[i], 0, max_e_mwh=self.EV_pw_list[i], max_q_mvar=0, type='EV')
        for i in range(len(self.gen_bus_list)):
            pn.create.create_gen(self.net, self.gen_bus_list[i], 0, max_p_mw=self.gen_pw_list[i], max_q_mvar=self.gen_pw_list[i], min_q_mvar=-self.gen_pw_list[i], controllable=True, type='diesel')
        for i in range(len(self.renewable_list)):
            pn.create.create_sgen(self.net, self.renewable_list[i], 0, max_p_mw=self.PV_pw_list[i], type='Renewable Energy')



    def obtain_dynamic_GCI(self, GCI_curves):# 根据机组当前出力和最大出力的比值，动态查表获取碳排放系数 GCI。
        p_pmax_ratio = np.array(self.gen_list.iloc[:, 1]) / np.array(self.gen_list.iloc[:, 2])
        # print(self.gen_list)
        # print(p_pmax_ratio)
        # print(GCI_curves.shape, self.gen_num)
        GCI_ = []
        # print(self.gen_num)
        for i in range(self.gen_num):
            p_ratio = max(round(p_pmax_ratio[i] * 100), 0)
            # print(f'p_ratio: {p_pmax_ratio, p_ratio} \n gen_list: {self.gen_list}')
            try:
                GCI_.append(GCI_curves[i, p_ratio])
            except IndexError:
                print(self.gen_list)
                exit("index error")
        # print(GCI_)
        self.GCI = GCI_

    def update_load_gen_PV_EV(self, load_data=None, gen_output_data=None, PV_output_data=None, EV_output_data=None):
        """Update all data for power flow calculation"""
        self.load_data = load_data
        self.gen_output_data = gen_output_data
        self.renewable_output_data = PV_output_data
        self.EV_output_data = EV_output_data

        if self.load_data is None:
            pass
        else:
            """update load data"""
            # print(self.load_data.shape)
            self.net.load.iloc[:, 2] = self.load_data
            self.net.load.iloc[:, 3] = self.net.load.iloc[:, 2] * self.QP_ratio
            # print((self.load_data * self.QP_ratio).shape)
            # print('total load: ', self.net.load.iloc[:, 2].sum())

        if self.gen_output_data is None:
            pass
        else:
            """update gen data"""
            # print(self.net.gen, self.gen_output_data)
            # print(self.net.gen)
            # print(self.gen_output_data)
            self.net.gen.iloc[:len(self.gen_bus_list), 2] = self.gen_output_data
            # self.net.gen.iloc[:len(self.gen_bus_list), 6] = self.gen_output_data


        if self.renewable_output_data is None:
            pass
        else:
            """update PV output data"""
            self.net.sgen.iloc[:, 2] = self.renewable_output_data
            # self.net.gen.iloc[len(self.gen_bus_list):, 6] = 0
            # print(self.PV_output_data)

        if self.EV_output_data is None:
            pass
        else:
            """update EV output data"""
            self.net.storage.iloc[:, 2] = self.EV_output_data
            self.net.storage.iloc[:, 3] = np.clip(self.EV_output_data, a_min=0, a_max=100) * self.QP_ratio[:len(self.EV_output_data)]
            # print(self.net.storage)

    # def update_pl_parameter(self, gen_pw_list):
    #     self.net.gen.loc[:, 'max_p_mw'] = self.gen_pw_list

    # def update_EV(self, EV_output_list):
    #         self.net.storage.iloc[:, 2] = EV_output_list

    def run_CEF(self):
        '''Run one CEF with default setting'''
        run_test = True
        curtail_EV, curtail_PV = 0, 0
        count_run = 0
        truncate = False
        # if self.EV_output_data is None:
        #     self.EV_output_data = np.zeros(self.PV_output_data.shape[0])
        while run_test:
            try:
                # print(self.net.load, '\n', self.net.gen, '\n', self.net.ext_grid, '\n', self.net.storage)
                # print('complete')
                # print('before', self.net.gen.iloc[:, 0])
                # print(self.net.bus.iloc[:, 1])
                # print(self.net.bus)
                pn.runpp(self.net)
                # print(self.net.res_bus)
                # print(self.net.res_line.loc[:, 'pl_mw'])
                # print('after', self.net.res_gen.iloc[:, 0])
                total_output = self.net.res_ext_grid.iloc[0, 0] + sum(self.net.res_gen.iloc[:len(self.gen_bus_list), 0]) - sum(self.net.res_line.loc[:, 'pl_mw'])
                total_diesel_output = self.net.res_gen.iloc[:len(self.gen_bus_list), 0]
                # print(total_diesel_output)
                pl = sum(self.net.res_line.loc[:, 'pl_mw'])
                # print(sum(self.net.res_line.loc[:, 'pl_mw']), sum(self.load_data))
                # print(total_output, sum(self.net.res_load.iloc[:, 0]) + sum(self.net.res_storage.iloc[:, 0]))
                # print('polypower total load', sum(self.net.res_load.iloc[:, 0]))
                # print('polypower total output', total_output)
            except pn.LoadflowNotConverged:
                print(f"total_load: {sum(self.load_data) + sum(self.EV_output_data)}, gen_data: {sum(self.gen_output_data) + sum(self.renewable_output_data)}")
                print(self.net.load, '\n', self.net.gen, '\n', self.net.ext_grid, '\n', self.net.storage)
                print('power flow problems')
                truncate = True
                # exit('power flow problems')
            # print(self.net.gen)
            self.gen_list = utils.gather_gen_1(self.net)
            # print(self.net.res_bus)
            # print(self.gen_list)
            # print(self.gen_list.iloc[0, 1])
            # if self.net.res_ext_grid.iloc[0, 0] > 20:
            #     print(self.net.res_ext_grid.iloc[0, 0])
            #     pn.runpp(self.net)
            #     print(self.net.res_ext_grid.iloc[0, 0])
            #     print(self.net.load)
            #     print(self.net.storage)
            #     print(self.net.gen)
            #     run_test = True
            if self.net.res_ext_grid.iloc[0, 0] < 0:
                # self.net.res_ext_grid.iloc[0, 0] = 0
                """Power curtail strategy: a curtail proportion is given to all clean energy"""

                if count_run > 1000:
                    exit(f'stuck in loop, ext_grid: {self.net.res_ext_grid.iloc[0, 0]}')

                total_clean_energy = sum(self.renewable_output_data) - sum(np.clip(self.EV_output_data, a_max=0, a_min=-10))
                curtail_proportion = max(abs(self.net.res_ext_grid.iloc[0, 0]), 1) / total_clean_energy
                # if self.net.res_ext_grid.iloc[0, 0] > 9:
                #     print(curtail_proportion)
                before_curtail = self.net.sgen.iloc[self.diesel_num:, 2].sum()
                # print(self.net.gen.iloc[self.diesel_num:, 2])
                self.net.sgen.iloc[:, 2] = self.net.sgen.iloc[:, 2] * (1 - curtail_proportion)
                curtail_PV += (before_curtail - self.net.sgen.iloc[:, 2].sum())
                for i in range(len(self.EV_bus_list)):
                    if self.net.storage.iloc[i, 2] < 0:
                        # print(self.net.storage.iloc[:, 2])
                        curtail_EV -= self.net.storage.iloc[i, 2] * curtail_proportion
                        self.net.storage.iloc[i, 2] = self.net.storage.iloc[i, 2] * (1 - curtail_proportion)

                count_run += 1

                # run_test = False

                # print(self.net.gen)

                # largest_pv = self.net.gen.iloc[self.gen_num:, 2].max()
                # print(self.gen_num)
                # print(self.net.gen.iloc[self.gen_num:, 2], self.net.gen.iloc[:, 2])
                # if self.net.res_storage.iloc[:, 0].max() > 0:
                #     index_EV = self.net.storage.iloc[:, 2].idxmax()
                #     before_curtail = self.net.storage.iloc[index_EV, 2]
                #     self.net.storage.iloc[index_EV, 2] = max(self.net.storage.iloc[index_EV, 2] + self.net.res_ext_grid.iloc[0, 0], 0)
                #     curtail_EV += before_curtail - self.net.gen.iloc[index_EV, 2]
                #     # print('stuck here: EV')
                #
                # else:
                #     index_PV = self.net.gen.iloc[:, 2].idxmax()
                #     # print(index_, self.diesel_num, self.net.gen.iloc[self.diesel_num:, 2])
                #     before_curtail = self.net.gen.iloc[index_PV, 2]
                #     self.net.gen.iloc[index_PV, 2] = max(self.net.gen.iloc[index_PV, 2] + self.net.res_ext_grid.iloc[0, 0], 0)
                #     # print(self.net.gen)
                #     curtail_PV += before_curtail - self.net.gen.iloc[index_PV, 2]
                    # print('stuck here: PV')
                # print(curtail, self.net.res_ext_grid.iloc[0, 0])
            else:
                run_test = False
        # print(self.gen_list)


        # print(self.net.res_bus)


        self.obtain_dynamic_GCI(self.GCI_curves)

        # print(self.bus_num, self.gen_num, self.line_num)
        # print(pd.DataFrame(self.gen_list))
        self.gen_list = utils.gather_gen(self.net)
        self.Pg = self.formulate_Pg()
        self.Eg = self.formulate_Eg(self.GCI)
        self.Rg = np.dot(self.Pg.to_numpy(), self.Eg)
        # print('Rg: ', pd.DataFrame(self.Rg))
        self.line_info = utils.gather_line(self.net)
        # print("line_info: \n", self.line_info)
        self.Pb = self.formulate_Pb()
        self.Pn = self.formulate_Pn()
        try:
            self.En = self.calculate_En()
            # print(self.net.res_bus)
            # print(self.En)
        except np.linalg.LinAlgError:
            # print(np.diag(self.Pn - self.Pb.transpose()))
            print(self.line_info)
            print(pd.DataFrame(self.Pb))
            print(pd.DataFrame(self.Pb).sum())
            print(np.diag(self.Pn))
            print(f"{self.gen_list}, \n {self.net.res_gen}, \n {self.net.res_storage}, \n {self.net.res_bus} \n")
            exit('singular matrix error')
        info = {'total_output': total_output, "total_diesel_output": total_diesel_output, 'ext_grid_output': self.net.res_ext_grid.iloc[0, 0], 'pl': pl, 'GCI': self.GCI, 'NCEI': self.En}
        # reward = - (np.sum(np.multiply(total_diesel_output, self.GCI[1 : 5])) + self.GCI[0] * self.net.res_ext_grid.iloc[0, 0])
        # if reward < -10:
        #     print(f'total load: {sum(self.load_data)}, ext_output: {self.net.res_ext_grid.iloc[0, 0]}, effective_output: {total_output}, power_loss: {pl}, '
        #           f'diesel_output: {sum(total_diesel_output)}, GCI: {self.GCI}')
        return curtail_EV, curtail_PV, truncate, info

    # def return_obs(self):
    #     """Return observations needed for the RL algorithm
    #     Current setting: all NCEI and PV forecasting"""
    #     obs = self.En
    #
    #     return obs

    def total_carbon_emission(self):
        # print(self.gen_list.iloc[:, 1], self.GCI)
        # self.gen_list = utils.gather_gen(self.net)
        penalty_threshold = 0.05
        total_carbon_emission = np.sum(np.multiply(self.net.res_gen.iloc[1 : 4, 0], self.GCI[1 : 4])) + self.GCI[0] * self.net.res_ext_grid.iloc[0, 0]
        voltage_drift = self.net.res_bus.iloc[:, 0] - 1
        voltage_negative = voltage_drift[voltage_drift<=-penalty_threshold]
        voltage_positive = voltage_drift[voltage_drift>penalty_threshold]
        # penalty_negative = np.exp(500 * np.minimum((voltage_negative.abs() - 0.055), 1000)).sum()
        # penalty_positive = np.exp(500 * np.minimum((voltage_positive - 0.055), 1000)).sum()

        # penalty_negative = np.exp(self.penalty_factor * np.minimum((voltage_negative.abs() - self.penalty_threshold), 5)).sum()
        # penalty_positive = np.exp(self.penalty_factor * np.minimum((voltage_positive - self.penalty_threshold), 5)).sum()

        """New penalty, only look ate the lower and maximum voltage"""
        if len(voltage_negative) == 0:
            voltage_min = 0
        else:
            voltage_min = np.abs(np.min(voltage_negative)) - penalty_threshold

        if len(voltage_positive) == 0:
            voltage_max = 0
        else:
            voltage_max = np.max(voltage_positive) - penalty_threshold
        # voltage_min = np.abs(np.min(voltage_negative))
        # voltage_max = np.max(voltage_positive)

        # if voltage_min == np.nan:
        #     voltage_min = 0
        # if voltage_max == np.nan:
        #     voltage_max = 0
        # voltage_min = voltage_min + 0.0475
        # voltage_max = voltage_max - 0.0475
        # print(voltage_min, voltage_max)

        penalty = (voltage_min) * 10000 + (voltage_max) * 10000

        # print(voltage_min, voltage_max, penalty)


        # penalty_negative = np.clip(np.exp(self.penalty_factor * (voltage_negative.abs() - self.penalty_threshold)).sum(), a_min=0, a_max=20)
        # penalty_positive = np.clip(self.penalty_factor * (voltage_positive - self.penalty_threshold), a_min=0, a_max=20).sum()

        # penalty_negative = np.clip((voltage_negative.abs() - self.penalty_threshold).sum(), a_max=10, a_min=0)
        # penalty_positive = np.clip((voltage_positive - self.penalty_threshold).sum(), a_max=10, a_min=0)

        # penalty = np.clip(penalty_negative + penalty_positive, a_min=0, a_max=20)
        # print(voltage_negative)

        # print(voltage_positive)
        # exit()

        """Then find the voltage penalty"""

        # print(self.net.res_bus.iloc[:, 0])
        # print(self.net.res_load)
        # print(self.net.res_gen)
        # print(self.net.res_storage)
        # if self.net.res_bus.iloc[:, 0].any() < 0.95:
        #     print('voltage_problems:', self.net.res_bus)

        # if total_carbon_emission > 7:
        #     print(total_carbon_emission)
        #     print(self.net.res_ext_grid.iloc[0, 0])
            # print(self.GCI)
        # print(self.gen_list.iloc[:, 1])
        # print(total_carbon_emission)
        # print(self.gen_list.iloc[:, 1].to_numpy(), self.GCI)

        return total_carbon_emission, penalty, self.net.res_bus.iloc[:, 0].to_numpy()




    def print_info(self):
        if self.verbose == 1:
            print(f"Network: {self.net} \n"
                  f"bus_num: {self.bus_num} \n"
                  f"gen_num: {self.gen_num} \n"
                  f"line_num: {self.line_num} \n"
                  f"GCI: \n {self.GCI} \n"
                  f"gen_list: \n {self.gen_list} \n"
                  f"Pg (Gen Info Matrix, NxK): \n {self.Pg} \n"
                  f"Eg (GCI Matrix, Kx1): \n {self.Eg} \n"
                  f"Rg (ECEF Matrix, Nx1): \n {self.Rg} \n"
                  f"line_info: \n {self.line_info} \n"
                  f"Pb (Power Distribution Matrix, NxN): {self.Pb} \n"
                  f"Pn (Bus Inflow Power Flux Matrix, NxN diagonal): {self.Pn} \n"
                  f"En (Bus Carbon Intensity, Nx1): \n {pd.DataFrame(self.En)}")
        elif self.verbose == 2:
            print(f'GCI: \n {self.GCI} \n'
                  f'En (Bus Carbon Intensity, Nx1): \n {pd.DataFrame(self.En)}')
