import numpy as np
import utils
from matplotlib import pyplot as plt
from EV_V2G_control import EV_V2G_Control
from EV_traffic import EV_traffic
import time


i_num = 101
x_u, k_u, t_u = 65, 0.15, 1
x_p, k_p, t_p = 30, 0.15, 1
st, fp, p_run = 0.1, 1, 0.5
stay_in = 0.95
contract = 60
control_signal = 1
ev_instances = []
# EV_list = np.array([9, 10, 11, 12, 13, 14, 19, 23, 26, 27, 28, 29, 30]) - 1
EV_list = np.array([9, 10, 19, 23, 27, 28]) - 1
CBD_list = np.arange(0, 3)
residential_list = np.arange(3, 6)
vehicle_num = 5000
EV_num = len(EV_list)
assert len(CBD_list) + len(residential_list) == len(EV_list)
charge_curve_fast, charge_curve_normal, discharge_curve = utils.charging_curve(i_num)


# ev_control_list = [1, 1, 1, -1 ,-1, -1, 1, 1, 1, 1, 1, -1, -1, -1, -0.5, -0.5, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, -1, 1, 1, 1]
time_start = time.time()
ev_control_list = [0]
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

_, D_dist, _ = utils.extract_EV_distribution(C_list, D_list)
# print(D_dist)
# exit()



congestion_matrix = None

for i in range(96 * 7):
    ev_instances = []
    for j in range(EV_num):
        ev = EV_V2G_Control(x_u, k_u, t_u, x_p, k_p, t_p, st, fp,
                            p_run, contract, stay_in, 1, i_num,
                            charge_curve_fast, charge_curve_normal, discharge_curve)
        ev_instances.append(ev)

    trans_M, st, x_u, x_p, stay_in = utils.formulate_transition_matrix(i % 96, EV_num, CBD_list, residential_list)
    # print(trans_M)
    # print(D_dist)
    ev_traffic = EV_traffic(ev_instances, vehicle_num=vehicle_num, previous_state_list=state_list, traffic_transition=trans_M, congestion_matrix=None)
    total_avg_charge, average_station_charge, EV_action, total_net_charge, total_next_charge = ev_traffic.calculate_charge(
        C_list, D_list)
    station_charge_list.append(np.sum(average_station_charge))
    # M_tensor = torch.tensor(ev_traffic.M_, dtype=torch.float32).to(device)
    # state_list_tensor = torch.tensor(state_list, dtype=torch.float32).to(device).view(1, -1)
    # M_sparse = M_tensor.to_sparse()
    # # print(M_sparse.shape, state_list_tensor.shape)
    # next_state = torch.sparse.mm(state_list_tensor, M_sparse).cpu().numpy().reshape(-1)

    # M_sparse = sp.csr_matrix(ev_traffic.M_)
    # state_list_sparse = sp.csr_matrix(state_list)
    # next_state = (state_list_sparse @ M_sparse).toarray().reshape(-1)

    avg_station_charge = sum(average_station_charge) / np.sum(C_list)
    # state_list = torch.tensor(state_list).to(device)
    # display(pd.DataFrame(ev_traffic.M_))
    # exit()
    next_state = state_list @ ev_traffic.M_
    state_list = next_state
    C_list, D_list, conjection_list = utils.extract_state_list(state_list, EV_num, 101)
    print(np.sum(conjection_list))
    # print(len(C_list), C_list[0].shape)
    C_dist, D_dist, total_dist = utils.extract_EV_distribution(C_list, D_list)
    congestion_matrix = ev_traffic.conjestion_M
    assert np.sum(C_dist) <=1 and np.sum(D_dist) <=1 and np.sum(total_dist) <= 1
    # print(np.sum(C_dist), np.sum(D_dist), np.sum(total_dist))
    # print(total_dist)
    print(
        f'time_step: {int(i / 4) % 24}, control_signal: {ev_control_list[i % len(ev_control_list)]} total_avg_charge: {sum(total_avg_charge)} average_station_charge: {sum(average_station_charge)} total_EV_action: {sum(EV_action)},'
        f'total_net_charge: {sum(total_net_charge)}, \n total_next_charge: {sum(total_next_charge)}, avg_station_charge: {avg_station_charge}')
    if i % 12 == 0:
        plt.plot(C_dist, label='C_dist')
        plt.plot(D_dist, label='D_dist')
        plt.plot(total_dist, label='total_dist')
        plt.legend()
        plt.title(f"time: {int(i / 4) % 24}")
        plt.show()
    # plt.plot(C_list[0], label='C_list')
    # plt.plot(D_list[0], label='D_list')
    # plt.legend()
    # plt.show()
plt.plot(station_charge_list)
plt.show()
print(f'time: {time.time() - time_start}')

