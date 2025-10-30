# 开发时间：2025/2/6 15:16
import numpy as np
import utils
from matplotlib import pyplot as plt
from EV_V2G_control import EV_V2G_Control
from EV_traffic import EV_traffic
import time
from PolyPower_1 import PolyPower
import pandapower as pn
import pandas as pd
from data_generator import RealDataGenerator

# 1.初始参数
i_num = 101
x_u, k_u, t_u = 65, 0.15, 1     # 断开充电（u_it）的概率
x_p, k_p, t_p = 30, 0.15, 1     # 连接充电（p_ijt）的概率。
st, fp, p_run = 0.1, 1, 0.5     # st：电动车在停车场停留的概率。fp：快速充电桩的比例。
stay_in = 0.95
contract = 60       # contract：电动车充放电的合同容量。
control_signal = 1      # control_signal：控制信号，用于调整电动车的 V2G（Vehicle-to-Grid）行为F
ev_instances = []

# 2.电动车、发电机和可再生能源的初始化
# EV_list = np.array([9, 10, 11, 12, 13, 14, 19, 23, 26, 27, 28, 29, 30]) - 1
EV_list = np.array([9, 10, 19, 23, 27, 28]) - 1     # 指定电动车连接的母线编号 要修改，不改-1
gen_list = np.array([3, 6, 18, 33]) - 1     # 指定柴油发电机连接的母线编号。
gen_pw_list = [0.001, 0.001, 0.001, 0.001]      # 柴油发电机的初始功率输出（极小值）
renewable_list = np.array([6, 7, 8, 9, 10, 28, 29, 22, 25, 26, 33]) - 1 #要修改，不改-1
renewable_pw_list = np.ones(len(renewable_list)) * 100      # 指定可再生能源（如光伏和风电）连接的母线编号及其额定功率。

# 3.碳排放曲线的生成
# 使用 utils.GCI_curve 生成发电机的效率曲线和碳排放曲线（GCI_curve）
GCI_curve_ext = np.ones(101) * 0.6      # GCI_curve_ext：外部电网的碳排放系数。
GCI_curve_PV = np.zeros(101)        # GCI_curve_PV 和 GCI_curve_EV：光伏和电动车的碳排放系数（这里设为 0）。
GCI_curve_EV = np.zeros(101)
efficiency_curve, GCI_curve = utils.GCI_curve(36, 0.2, 5, 0.6)
GCI_curve = np.vstack([GCI_curve_ext, GCI_curve, GCI_curve, GCI_curve, GCI_curve,
                       GCI_curve_PV, GCI_curve_PV, GCI_curve_PV, GCI_curve_PV,
                       GCI_curve_PV, GCI_curve_PV, GCI_curve_PV, GCI_curve_PV,
                       GCI_curve_PV, GCI_curve_PV, GCI_curve_PV, GCI_curve_EV,
                       GCI_curve_EV, GCI_curve_EV, GCI_curve_EV, GCI_curve_EV,
                       GCI_curve_EV, GCI_curve_EV, GCI_curve_EV, GCI_curve_EV,
                       GCI_curve_EV, GCI_curve_EV, GCI_curve_EV, GCI_curve_EV])

#这是干嘛的？
CBD_list = np.arange(0, 3)
residential_list = np.arange(3, 6)
vehicle_num = 1000
EV_battery_capacity = 100
EV_num = len(EV_list)
assert len(CBD_list) + len(residential_list) == len(EV_list)
charge_curve_fast, charge_curve_normal, discharge_curve = utils.charging_curve(i_num)

#  4.电网建模
net = pn.networks.case33bw()    # net：初始化 IEEE 33 母线电网模型。
EV_pw_list = np.ones(EV_num) * vehicle_num * EV_battery_capacity / 1000     # EV_pw_list：计算每个电动车的最大功率输出。
pp = PolyPower(net, EV_list, EV_pw_list,
               gen_list, gen_pw_list, renewable_list, renewable_pw_list, GCI_curve, 0, 0, verbose=0)
#不懂 PolyPower：通过 PolyPower 类初始化电网，并将电动车、发电机和可再生能源的参数加载到电网中。

# 5.数据生成
#载入样本数据
load_data_residential_sample = pd.read_csv('load_sample_residential.csv').iloc[:, 1]
load_data_commercial_sample = pd.read_csv('load_sample_commercial.csv').iloc[:288, 1]
PV_data_sample = pd.read_csv('PV_data_sample.csv').iloc[:, 1]
wind_data_sample = pd.read_csv('wind_data_sample.csv').iloc[:, 1]
#设置参数
day_length = 30
load_num = 33
pv_num = 7
wind_num = 4
city_index = [9, 10, 11, 12, 13, 14, 15]
residential_index = [19, 23, 26, 27, 28]
# 使用 RealDataGenerator 加载并生成负载、光伏和风电数据。
data_generator = RealDataGenerator(day_length, load_num, wind_num, pv_num, city_index, residential_index,
                                   load_data_residential_sample, load_data_commercial_sample, wind_data_sample,
                                   PV_data_sample)
renewable_output, load_data = data_generator.get_train_data()

# ev_control_list = [1, 1, 1, -1 ,-1, -1, 1, 1, 1, 1, 1, -1, -1, -1, -0.5, -0.5, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, -1, 1, 1, 1]
#这是干嘛的？
time_start = time.time()
ev_control_list = [1]
station_charge_list = []

# 6. 电动车行为模拟
"""reset"""
# 创建多个电动车实例（EV_V2G_Control），模拟其充放电行为。
for i in range(EV_num):
    ev = EV_V2G_Control(x_u, k_u, t_u, x_p, k_p, t_p, st, fp,
                        p_run, contract, stay_in, 1, i_num,
                        charge_curve_fast, charge_curve_normal, discharge_curve)

    ev_instances.append(ev)
# 使用 EV_traffic 模块模拟电动车在不同区域的分布、迁移和充放电决策。没看懂
ev_traffic = EV_traffic(ev_instances, previous_state_list=None, vehicle_num=vehicle_num)
ev_traffic.solve_state_list()
state_list = ev_traffic.state_list
C_list, D_list, _ = utils.extract_state_list(state_list, EV_num, 101)
pp.update_load_gen_PV_EV(np.ones(33) * load_data.mean().mean(), np.zeros(len(gen_list)),
                         renewable_output.iloc[0, :], np.zeros(EV_num))
_, D_dist, _ = utils.extract_EV_distribution(C_list, D_list)
# print(D_dist)
# exit()

# 这是什么？
congestion_list = []

congestion_matrix = None
fig_count = 0

plt.figure(figsize=(20, 10))

for i in range(96 * 7):
    ev_instances = []
    for j in range(EV_num):
        ev = EV_V2G_Control(x_u, k_u, t_u, x_p, k_p, t_p, st, fp,
                            p_run, contract, stay_in, 1, i_num,
                            charge_curve_fast, charge_curve_normal, discharge_curve)
        ev_instances.append(ev)
# 8. 交通与充放电优化
    # 生成交通迁移矩阵（trans_M），模拟电动车在不同区域间的迁移。
    trans_M, st, x_u, x_p, stay_in = utils.formulate_transition_matrix(i % 96, EV_num, CBD_list, residential_list)
    # print(trans_M)
    # print(D_dist)
    ev_traffic = EV_traffic(ev_instances, vehicle_num=vehicle_num, previous_state_list=state_list,
                            traffic_transition=trans_M, congestion_matrix=None)
    total_avg_charge, average_station_charge, EV_action, total_net_charge, total_next_charge = ev_traffic.calculate_charge(
        C_list, D_list)     # 计算电动车的充电、放电行为以及下一时刻的状态
    station_charge_list.append(np.sum(average_station_charge))

    average_charge_list, station_charge, EV_action, net_charge_list, next_i_list = ev_traffic.calculate_charge(C_list,
                                                                                                               D_list)
    EV_output = EV_action * EV_pw_list[0] / 100 * 4
    diesel_output = np.ones(len(gen_list))
    ext_grid_output = 1

    total_PV = renewable_output.iloc[i, :].sum()
    total_load = load_data.iloc[i, :].sum()
    total_EV = np.sum(EV_output)

    expected_output = max(total_load - total_PV + total_EV, 0)
    diesel_output = np.clip(np.array(min((expected_output - expected_output * ext_grid_output), sum(gen_pw_list))
                                     / (np.sum(diesel_output) + 0.0001) * diesel_output), 0.0001,
                            a_max=gen_pw_list[0] - 0.0001)
    # 7. 潮流计算与控制
    pp.update_load_gen_PV_EV(load_data.iloc[i, :], diesel_output,
                             renewable_output.iloc[i, :], EV_output)
    # 更新电网的负载、柴油发电、可再生能源发电和电动车输出。
    curtail_EV, curtail_PV, truncate, info = pp.run_CEF() #使用 run_CEF 运行潮流计算，获取电网的运行状态（如发电量、排放量、线路损耗等）


    avg_station_charge = sum(average_station_charge) / np.sum(C_list)

    next_state = state_list @ ev_traffic.M_
    state_list = next_state
    C_list, D_list, conjection_list = utils.extract_state_list(state_list, EV_num, 101)
    # print(np.sum(conjection_list))
    congestion_list.append(np.sum(conjection_list) * vehicle_num)
    # print(len(C_list), C_list[0].shape)
    C_dist, D_dist, total_dist = utils.extract_EV_distribution(C_list, D_list)
    congestion_matrix = ev_traffic.conjestion_M * vehicle_num
    assert np.sum(C_dist) <= 1 and np.sum(D_dist) <= 1 and np.sum(total_dist) <= 1
    # print(np.sum(C_dist), np.sum(D_dist), np.sum(total_dist))
    # print(total_dist)
    print(
        f'time_step: {int(i / 4) % 24}, control_signal: {ev_control_list[i % len(ev_control_list)]} total_avg_charge: {sum(total_avg_charge)} average_station_charge: {sum(average_station_charge)} total_EV_action: {sum(EV_action)},'
        f'total_net_charge: {sum(total_net_charge)}, \n total_next_charge: {sum(total_next_charge)}, avg_station_charge: {avg_station_charge}, congestion: {np.sum(conjection_list)} \n EN: {pp.En}')

    # 可视化电动车在不同区域的分布情况（充电、断开连接状态）。
    # 绘制交通拥堵记录和充电站的充电统计数据。
    if i % 12 == 0:
        fig_count += 1
        plt.subplot(2, 4, fig_count)
        plt.plot(C_dist, label='ci distribution')
        plt.plot(D_dist, label='di distribution')
        plt.plot(total_dist, label='EV distribution')
        plt.xlabel('Charging regions')
        plt.ylabel('p')
        plt.legend()
        plt.title(f"time: {int(i / 4) % 24}")

        if fig_count == 8:
            plt.tight_layout()
            plt.show()
            plt.plot(congestion_list)
            plt.title('congestion record')
            plt.xlabel('time')
            plt.ylabel('total congestion number')
            time_labels = [f"{hour * 3}:00" for hour in range(8)]  # Hourly labels
            x_ticks = np.arange(0, 96, 12)  # Every 4th point corresponds to an hour (15-min intervals)
            plt.xticks(x_ticks, time_labels)
            plt.show()
            congestion_list = []
            plt.figure(figsize=(20, 10))
            fig_count = 0
    # plt.plot(C_list[0], label='C_list')
    # plt.plot(D_list[0], label='D_list')
    # plt.legend()
    # plt.show()
plt.plot(station_charge_list)
plt.show()
print(f'time: {time.time() - time_start}')