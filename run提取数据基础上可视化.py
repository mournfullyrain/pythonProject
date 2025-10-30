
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

# 初始化列表
node_features_list = []
adj_matrix = None
carbon_y_list = []
node_intensity_list = []

i_num = 101
x_u, k_u, t_u = 65, 0.15, 1
x_p, k_p, t_p = 30, 0.15, 1
st, fp, p_run = 0.1, 1, 0.5
stay_in = 0.95
contract = 60
control_signal = 1
ev_instances = []
# EV_list = np.array([9, 10, 11, 12, 13, 14, 19, 23, 26, 27, 28, 29, 30]) - 1
EV_list = np.array([9, 10, 11, 23, 28, 29]) - 1
gen_list = np.array([3, 6, 18, 33]) - 1
gen_pw_list = [0.001, 0.001, 0.001, 0.001]
renewable_list = np.array([9, 10, 11, 12, 13,18, 28, 29, 22, 25, 33]) - 1
renewable_pw_list = np.ones(len(renewable_list)) * 100


GCI_curve_ext = np.ones(101) * 0.6
GCI_curve_PV = np.zeros(101)
GCI_curve_EV = np.zeros(101)
efficiency_curve, GCI_curve = utils.GCI_curve(36, 0.2, 5, 0.6)
GCI_curve = np.vstack([GCI_curve_ext, GCI_curve, GCI_curve, GCI_curve, GCI_curve,
                       GCI_curve_PV, GCI_curve_PV, GCI_curve_PV, GCI_curve_PV,
                       GCI_curve_PV, GCI_curve_PV, GCI_curve_PV, GCI_curve_PV,
                       GCI_curve_PV, GCI_curve_PV, GCI_curve_PV, GCI_curve_EV,
                       GCI_curve_EV, GCI_curve_EV, GCI_curve_EV, GCI_curve_EV,
                       GCI_curve_EV, GCI_curve_EV, GCI_curve_EV, GCI_curve_EV,
                       GCI_curve_EV, GCI_curve_EV, GCI_curve_EV, GCI_curve_EV])

CBD_list = np.arange(0, 3)
residential_list = np.arange(3, 6)
vehicle_num = 1000
EV_battery_capacity = 100
EV_num = len(EV_list)
assert len(CBD_list) + len(residential_list) == len(EV_list)
charge_curve_fast, charge_curve_normal, discharge_curve = utils.charging_curve(i_num)
# 为可视化添加：收集一天的charging power (EV_output per time per region)
charging_power_per_region = np.zeros((96, EV_num))  # (time_steps=96, regions=6)


net = pn.networks.case33bw()
EV_pw_list = np.ones(EV_num) * vehicle_num * EV_battery_capacity / 1000
pp = PolyPower(net, EV_list, EV_pw_list,
               gen_list, gen_pw_list, renewable_list, renewable_pw_list, GCI_curve, 0, 0, verbose=0)

load_data_residential_sample = pd.read_csv('load_sample_residential.csv').iloc[:, 1]
load_data_commercial_sample = pd.read_csv('load_sample_commercial.csv').iloc[:288, 1]
PV_data_sample = pd.read_csv('PV_data_sample.csv').iloc[:, 1]
wind_data_sample = pd.read_csv('wind_data_sample.csv').iloc[:, 1]

day_length = 24 #需要改成24
load_num = 33
pv_num = 7
wind_num = 4
city_index = [9, 10, 11]
residential_index = [23, 28, 29]
data_generator = RealDataGenerator(day_length, load_num, wind_num, pv_num, city_index, residential_index,
                                   load_data_residential_sample, load_data_commercial_sample, wind_data_sample,
                                   PV_data_sample)
renewable_output, load_data = data_generator.get_train_data()

# ev_control_list = [1, 1, 1, -1 ,-1, -1, 1, 1, 1, 1, 1, -1, -1, -1, -0.5, -0.5, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, -1, 1, 1, 1]
time_start = time.time()
ev_control_list = [1]
station_charge_list = []

"""reset"""
for i in range(EV_num):
    ev = EV_V2G_Control(x_u, k_u, t_u, x_p, k_p, t_p, st, fp,
                        p_run, contract, stay_in, 1, i_num,
                        charge_curve_fast, charge_curve_normal, discharge_curve)

    ev_instances.append(ev)
ev_traffic = EV_traffic(ev_instances, previous_state_list=None, vehicle_num=vehicle_num)
ev_traffic.solve_state_list()
state_list = ev_traffic.state_list
C_list, D_list, _ = utils.extract_state_list(state_list, EV_num, 101)
pp.update_load_gen_PV_EV(np.ones(33) * load_data.mean().mean(), np.zeros(len(gen_list)),
                         renewable_output.iloc[0, :], np.zeros(EV_num))
_, D_dist, _ = utils.extract_EV_distribution(C_list, D_list)
# print(D_dist)
# exit()

congestion_list = []

congestion_matrix = None
fig_count = 0

plt.figure(figsize=(20, 10))

for i in range(96):
    ev_instances = []
    for j in range(EV_num):
        ev = EV_V2G_Control(x_u, k_u, t_u, x_p, k_p, t_p, st, fp,
                            p_run, contract, stay_in, 1, i_num,
                            charge_curve_fast, charge_curve_normal, discharge_curve)
        ev_instances.append(ev)

    trans_M, st, x_u, x_p, stay_in = utils.formulate_transition_matrix(i % 96, EV_num, CBD_list, residential_list)
    # print(trans_M)
    # print(D_dist)
    ev_traffic = EV_traffic(ev_instances, vehicle_num=vehicle_num, previous_state_list=state_list,
                            traffic_transition=trans_M, congestion_matrix=None)
    total_avg_charge, average_station_charge, EV_action, total_net_charge, total_next_charge = ev_traffic.calculate_charge(
        C_list, D_list)
    station_charge_list.append(np.sum(average_station_charge))

    average_charge_list, station_charge, EV_action, net_charge_list, next_i_list = ev_traffic.calculate_charge(C_list,
                                                                                                               D_list)
    EV_output = EV_action * EV_pw_list[0] / 100 * 4
    charging_power_per_region[i] = EV_output #保存
    diesel_output = np.ones(len(gen_list))
    ext_grid_output = 1

    total_PV = renewable_output.iloc[i, :].sum()
    total_load = load_data.iloc[i, :].sum()
    total_EV = np.sum(EV_output)

    expected_output = max(total_load - total_PV + total_EV, 0)
    diesel_output = np.clip(np.array(min((expected_output - expected_output * ext_grid_output), sum(gen_pw_list))
                                     / (np.sum(diesel_output) + 0.0001) * diesel_output), 0.0001,
                            a_max=gen_pw_list[0] - 0.0001)
    pp.update_load_gen_PV_EV(load_data.iloc[i, :], diesel_output,
                             renewable_output.iloc[i, :], EV_output)
    curtail_EV, curtail_PV, truncate, info = pp.run_CEF()
    ## 计算时间特征
    timestamp = i  # 或从data_generator的time_stamps[i]
    hour_of_day = (i / 4) % 24  # 假设15min间隔
    day_of_week = (i / (4 * 24)) % 7
    #
    # 提取节点特征 (N x F)
    node_features_t = np.zeros((33, 9))  # (N, F)
    # 负载 (从load_data.iloc[i, :])
    node_features_t[:, 0] = load_data.iloc[i, :].to_numpy()

    # 可再生 (从renewable_output.iloc[i, :])
    node_features_t[renewable_list, 1] = renewable_output.iloc[i, :].to_numpy()

    # EV输出 (从EV_output)
    node_features_t[EV_list, 2] = EV_output  # EV_output是节点级
    # EV数量和SoC (从C_dist, D_dist)
    C_dist, D_dist, _ = utils.extract_EV_distribution(C_list, D_list)
    for j in range(EV_num):
        node_idx = EV_list[j]
        ev_count = (np.sum(C_dist[j]) + np.sum(D_dist[j])) * vehicle_num
        avg_soc = np.sum(np.arange(101) * (C_dist[j] + D_dist[j]))
        node_features_t[node_idx, 3] = ev_count
        node_features_t[node_idx, 4] = avg_soc

    # 柴油/电压等 (从pp)
    diesel_output = diesel_output  # 您的变量
    node_features_t[gen_list, 5] = diesel_output
    node_features_t[:, 6] = pp.net.res_bus.iloc[:, 0].to_numpy()  # 电压
    #提取En 每个节点的碳排放强度
    node_intensity_t = pp.En.flatten()  # 同上
    node_intensity_list.append(node_intensity_t)
    # 时间
    node_features_t[:, 7] = hour_of_day
    node_features_t[:, -1] = day_of_week  # 注意是-1，不是-2
    # 追加
    node_features_list.append(node_features_t)
    # Y: 从pp.total_carbon_emission()
    carbon_emission, penalty, voltage_info = pp.total_carbon_emission()
    carbon_y_list.append(carbon_emission + penalty)

    # Y: 从pp.total_carbon_emission()
    carbon_emission, penalty, voltage_info = pp.total_carbon_emission()
    carbon_y_list.append(carbon_emission + penalty)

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
    #print(
        #f'time_step: {int(i / 4) % 24}, control_signal: {ev_control_list[i % len(ev_control_list)]} total_avg_charge: {sum(total_avg_charge)} average_station_charge: {sum(average_station_charge)} total_EV_action: {sum(EV_action)},'
        #f'total_net_charge: {sum(total_net_charge)}, \n total_next_charge: {sum(total_next_charge)}, avg_station_charge: {avg_station_charge}, congestion: {np.sum(conjection_list)} \n EN: {pp.En}')

    #if i % 12 == 0:
        #fig_count += 1
        #plt.subplot(2, 4, fig_count)
        #plt.plot(C_dist, label='ci distribution')
        #plt.plot(D_dist, label='di distribution')
        #plt.plot(total_dist, label='EV distribution')
        #plt.xlabel('Charging regions')
        #plt.ylabel('p')
        #plt.legend()
        #plt.title(f"time: {int(i / 4) % 24}")

        #if fig_count == 8:
            #plt.tight_layout()
            #plt.show()
            #plt.plot(congestion_list)
            #plt.title('congestion record')
            #plt.xlabel('time')
            #plt.ylabel('total congestion number')
            #time_labels = [f"{hour * 3}:00" for hour in range(8)]  # Hourly labels
           #x_ticks = np.arange(0, 96, 12)  # Every 4th point corresponds to an hour (15-min intervals)
            #plt.xticks(x_ticks, time_labels)
            #plt.show()
            #congestion_list = []
            #plt.figure(figsize=(20, 10))
            #fig_count = 0
    # plt.plot(C_list[0], label='C_list')
    # plt.plot(D_list[0], label='D_list')
    # plt.legend()
    # plt.show()
#.plot(station_charge_list)
#plt.show()
print(f'time: {time.time() - time_start}')

# np.save('charging_power_one_day.npy', charging_power_per_region)
# print(f"Collected data shape: {charging_power_per_region.shape}")  # (96, 6)

# 循环结束后保存
# np.save('node_features.npy', np.array(node_features_list))  # (T, 33, 9)
# np.save('adj_matrix.npy', adj_matrix)
# np.save('carbon_y.npy', np.array(carbon_y_list))  # (T,)
#
# # 额外: 保存到CSV查看
# pd.DataFrame(np.array(carbon_y_list)).to_csv('carbon_y.csv', index=False)
# # 循环结束后保存 (同上)
# np.save('node_carbon_intensity.npy', np.array(node_intensity_list))
# pd.DataFrame(np.array(node_intensity_list), columns=[f'node_{j}' for j in range(33)]).to_csv('node_carbon_intensity.csv', index=False)

