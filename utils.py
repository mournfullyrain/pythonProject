import pandapower as pn
import pandas as pd
import numpy as np
import torch
from paramiko.util import PFilter


def basic_param(net):
    """Gather basic info about a power system
    The transformers are considered as line and ext_grid is considered as reference bus (a gen)"""
    bus_num = net.bus.shape[0]
    gen_num = net.gen.shape[0] + net.ext_grid.shape[0] + net.storage.shape[0] + net.sgen.shape[0]
    line_num = net.line.shape[0] + net.trafo.shape[0]

    return bus_num, gen_num, line_num
#(net)是pandapower的网络。ext_grid外部电网，它是一个虚拟的"电源"，用于表示外部电源注入或吸收功率，以保持整个模拟电网的平衡，作为slack bus。
# storage：电车被视为储存能源. sgen：风光能源作为正功率发电机

def gather_gen(net):
    # bus_num, gen_num, line_num = basic_param(net)
    gen_loc = net.gen.iloc[:, 1] #iloc[:, 1] 选择第二列（索引 1），该列表示每个发电机所连接的母线（节点）。
    gen_list_temp = pd.concat([gen_loc, net.res_gen.iloc[:, 0], net.gen.loc[:, 'max_p_mw']], axis=1).to_numpy()
    #gen_loc: Bus locations.
    #net.res_gen.iloc[:, 0]: 当前有功功率输出（单位：兆瓦），来自潮流模拟的结果（res_gen保存计算结果）。
    #net.gen.loc[:, 'max_p_mw']: 根据发电机规格确定的最大有功功率容量（单位：兆瓦）。
    #.to_numpy() 将 DataFrame 转换为 NumPy 数组，以便稍后更轻松地进行堆叠。
    # print(gen_list_temp)

    ext_grid_loc = net.ext_grid.iloc[:, 1]
    ext_grid_list = pd.concat([ext_grid_loc, net.res_ext_grid.iloc[:, 0], net.ext_grid.iloc[:, 6]], axis=1).to_numpy()
    #当前仿真结果输出（net.res_ext_grid.iloc[:, 0]）。
    #最大容量（net.ext_grid.iloc[:, 6]，即 PandaPower 的 ext_grid DataFrame 中的 'max_p_mw' 列）。
    # renewable_loc = net.sgen.iloc[:, 1]
    # renewable_list_temp = pd.concat([renewable_loc, net.res_sgen.iloc[:, 0], net.sgen.loc[:, 'max_p_mw']], axis=1).to_numpy()

    EV_grid_loc = net.storage.iloc[:, 1]
    EV_output_list = net.res_storage.iloc[:, 0].clip(upper=0)
    #（存储过程中的正值表示充电/吸收功率；负值表示放电/发电。）
    EV_output_list = - EV_output_list
    #- EV_output_list：对截断值取反，将负放电转换为正“发电”（因此电动汽车在放电时被视为发电机）。
    EV_grid_list = pd.concat([EV_grid_loc, EV_output_list, net.storage.iloc[:, 7]], axis=1).to_numpy()
    #连接：总线、调整后的输出（放电时为正）、最大放电功率（net.storage.iloc[:, 7]，放电时可能为'max_p_mw'）。
    #print(gen_list_temp, ext_grid_list, EV_grid_list)
    # print(ext_grid_list)
    # gen_list = pd.concat([gen_list_temp, ext_grid_list], ignore_index=True).sort_values(by=['bus'], axis=0,
    #                                                                                     ignore_index=True)
    gen_list = pd.DataFrame(np.vstack([ext_grid_list, gen_list_temp, EV_grid_list]))
    # print(gen_list)

    return gen_list

#获得所有外部电网，发电机，电车的位置，功率，和最大功率
def gather_gen_1(net):
    # bus_num, gen_num, line_num = basic_param(net)
    gen_loc = net.gen.iloc[:, 1]
    gen_list_temp = pd.concat([gen_loc, net.res_gen.iloc[:, 0], net.gen.loc[:, 'max_p_mw']], axis=1).to_numpy()
    # print(gen_list_temp)
    ext_grid_loc = net.ext_grid.iloc[:, 1]
    ext_grid_list = pd.concat([ext_grid_loc, net.res_ext_grid.iloc[:, 0], net.ext_grid.iloc[:, 6]], axis=1).to_numpy()

    renewable_loc = net.sgen.iloc[:, 1]
    renewable_list_temp = pd.concat([renewable_loc, net.res_sgen.iloc[:, 0], net.sgen.loc[:, 'max_p_mw']], axis=1).to_numpy()

    EV_grid_loc = net.storage.iloc[:, 1]
    EV_output_list = net.res_storage.iloc[:, 0].clip(upper=0)
    EV_output_list = - EV_output_list
    EV_grid_list = pd.concat([EV_grid_loc, EV_output_list, net.storage.iloc[:, 7]], axis=1).to_numpy()
    # print(gen_list_temp, ext_grid_list, EV_grid_list)
    # print(ext_grid_list)
    # gen_list = pd.concat([gen_list_temp, ext_grid_list], ignore_index=True).sort_values(by=['bus'], axis=0,
    #                                                                                     ignore_index=True)
    gen_list = pd.DataFrame(np.vstack([ext_grid_list, gen_list_temp, renewable_list_temp, EV_grid_list]))
    # print(gen_list)

    return np.clip(gen_list, a_min=0, a_max=None)
#获得所有外部电网，发电机，风光能,电车的位置，功率，和最大功率，并把最小值自动设为0

def gather_line(net):
    line_loc = pd.DataFrame(np.vstack([net.line.iloc[:, 2:4].to_numpy(), net.trafo.iloc[:, 2:4].to_numpy()]))
    line_value = pd.DataFrame(np.vstack([net.res_line.iloc[:, 0:1].to_numpy(), net.res_trafo.iloc[:, 0:1].to_numpy()]))
    line_loss = pd.DataFrame(np.vstack([net.res_line.iloc[:, 4:5].to_numpy(), net.res_trafo.iloc[:, 4:5].to_numpy()]))
    line_info = pd.concat([line_loc, line_value, line_loss], axis=1)
    for i in range(net.line.shape[0]):
        if line_info.iloc[i, 2] < 0:
            temp1 = line_info.iloc[i, 1]
            line_info.iloc[i, 1] = line_info.iloc[i, 0]
            line_info.iloc[i, 0] = temp1
            line_info.iloc[i, 2] = -line_info.iloc[i, 2]

    return line_info
#获得所有line和transformerd 起始和终点位置，功率，线损，输送功率永远为正

def calculate_next_i(charge_curve, i):
    """Calculate next SoC based on charging curve
    用了一个分段去解释电量的增加
    """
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
#已阅

def charging_curve(i_num):
    """The SoC is divided into 100 stage according to the charging time
            At fast charge, every unit time (15 min) the EV will charge:
            6 unit for SoC from 0 to 20
            10 unit for SoC from 21 to 50
            8 unit from 51 to 70
            6 unit from 71 to 80
            5 unit from 81 to 90
            2 unit from 90 to 95
            1 unit from 96 to 100

            New setting
            2 unit for SoC from 0 to 20
            6 unit for SoC from 21 to 70
            3 unit from 71 to 90
            2 unit from 90 to 95
            1 unit from 96 to 100

            At normal charge, every unit time (15 min) the EV will charge:
            2 unit from 0 to 10
            3 unit from 11 to 90
            2 unit from 91 to 95
            1 unit from 96 to 100

            While discharging, every unit time (15 min) the EV will discharge:
            EV cannot discharge with SoC from 0 to 20, which will be limited by transition probability
            For SoC, the discharge rate:
            2 unit for all SoC
            """
    fast_charge_rate = np.concatenate(
        (np.ones(11) * 3, np.ones(50) * 15, np.ones(20) * 10, np.ones(15) * 3, np.ones(5) * 1))
    normal_charge_rate = np.concatenate((np.ones(11) * 2, np.ones(80) * 3, np.ones(5) * 2, np.ones(5 * 1)))
    # fast_charge_rate = np.ones(i_num) * 1
    # normal_charge_rate = np.ones(i_num) * 1
    discharge_charge_rate = np.ones(i_num) * 10

    fast_next_list = np.zeros(i_num)  # 快充：下一步到哪个 SoC
    normal_next_list = np.zeros(i_num)  # 慢充：下一步到哪个 SoC
    fast_charge_list = np.zeros(i_num)  # 快充：实际充了多少
    normal_charge_list = np.zeros(i_num)  # 慢充：实际充了多少

    discharge_next_list = np.zeros(i_num)  # 放电：下一步到哪个 SoC
    discharge_charge_list = np.zeros(i_num)  # 放电：实际放了多少


    for i in range(i_num):
        next_i_fast = calculate_next_i(fast_charge_rate, i)
        actual_charge_fast = next_i_fast - i
        fast_next_list[i] = next_i_fast
        fast_charge_list[i] = actual_charge_fast

        next_i_normal = calculate_next_i(normal_charge_rate, i)
        actual_charge_normal = next_i_normal - i
        normal_next_list[i] = next_i_normal
        normal_charge_list[i] = actual_charge_normal

        next_discharge = max(i - discharge_charge_rate[i], 60)
        discharge_amount = max(i - next_discharge, 0)
        discharge_next_list[i] = next_discharge if i > 60 else i
        discharge_charge_list[i] = discharge_amount


    fast_charge_info = np.vstack([fast_charge_rate, fast_next_list, fast_charge_list])
    normal_charge_info = np.vstack([normal_charge_rate, normal_next_list, normal_charge_list])
    discharge_info = np.vstack([discharge_charge_rate, discharge_next_list, discharge_charge_list])

    return fast_charge_info, normal_charge_info, discharge_info
#已阅 创建包含快充，普充，放电的充电速率，充电下一时间步电量和充电曲线 列表

def control_discharge_curve(control_signal, discharge_info):
    """
    有V2G的放电表3X101
    Control signal is a signal ranging from -1 to 0
    discharge_info 3X101
    """
    i_num = discharge_info.shape[1]
    discharge_rate = control_signal * 10
    discharge_info[0, :] = discharge_rate

    for i in range(i_num):
        next_discharge = max(i + discharge_info[0, i], 60)
        discharge_amount = max(i - next_discharge, 0)
        discharge_info[1, i] = next_discharge
        discharge_info[2, i] = discharge_amount

    return discharge_info
#已阅

def check_positive(x):
    if x > 0:
        return 1
    else:
        return 0
#已阅

def calculate_charge(C_list, D_list, p_list, u_list, v_list, i_num, fp, st, p_run, charge_curve_fast, charge_curve_normal, discharge_curve):
    # total_charge = np.sum(np.multiply(np.multiply(C_list, np.multiply(
    #     (np.ones(i_num) - u_list), (np.ones(i_num) - v_list))),
    #                                   fp * charge_curve_fast[0, :] * (1 - fp) * charge_curve_normal[0, :]))
    average_charging_rate = fp * charge_curve_fast[2, :] + (1 - fp) * charge_curve_normal[2, :]
    average_run_rate = p_run + 2 * (1 - p_run)
    total_charge = np.sum(np.multiply(C_list, np.multiply(average_charging_rate, np.multiply(
        (np.ones(i_num) - u_list), (np.ones(i_num) - v_list)))))
    total_discharge = np.sum(np.multiply(C_list, np.multiply(discharge_curve[2, :], v_list)))
    total_use = np.sum(np.multiply(D_list, (np.ones(i_num) - p_list) * (1 - st))) * average_run_rate

    return total_charge, total_use, total_discharge
#返回不同i的总充电，不同i的总放电，不同i的运行使用电量

def calculate_charge_control(C_list, D_list, p_list, u_list, v_list, i_num, fp, st, p_run, charge_curve_fast, charge_curve_normal, discharge_curve):
    # total_charge = np.sum(np.multiply(np.multiply(C_list, np.multiply(
    #     (np.ones(i_num) - u_list), (np.ones(i_num) - v_list))),
    #                                   fp * charge_curve_fast[0, :] * (1 - fp) * charge_curve_normal[0, :]))
    average_charging_rate = fp * charge_curve_fast[2, :] + (1 - fp) * charge_curve_normal[2, :]
    average_run_rate = p_run + 2 * (1 - p_run)
    total_charge = np.sum(np.multiply(C_list, np.multiply(average_charging_rate, np.multiply(
        (np.ones(i_num) - u_list), (np.ones(i_num) - v_list)))))
    total_discharge = np.sum(np.multiply(C_list, np.multiply(discharge_curve[2, :], np.multiply(v_list, (np.ones(i_num) - u_list)))))
    total_use = np.sum(np.multiply(D_list, (np.ones(i_num) - p_list) * (1 - st))) * average_run_rate

    return total_charge, total_use, total_discharge
#同上

def return_list(state_list, i_num):
    return state_list[:i_num], state_list[i_num:]


def solve_lrp(P):
    P_t = np.transpose(P)

    # Set up the linear system
    A = P_t - np.identity(P.shape[0])
    b = np.zeros(P.shape[0])
    A[-1, :] = np.ones(P.shape[0])
    b[-1] = 1

    # Solve the linear system
    steady_state_vector = np.linalg.solve(A, b)

    return steady_state_vector
#不用看

def solve_lrp_gpu(P):
    # Check if a GPU is available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move matrix P to the GPU (if available)
    P = torch.tensor(P, device=device)
    # P = P.to(device)

    # Transpose the matrix
    P_t = torch.transpose(P, 0, 1)

    # Set up the linear system
    A = P_t - torch.eye(P.shape[0], device=device, dtype=P.dtype)  # Identity matrix in PyTorch
    b = torch.zeros(P.shape[0], device=device, dtype=P.dtype)  # Zero vector in PyTorch

    # Modify the last row of A and b
    A[-1, :] = torch.ones(P.shape[0], device=device)
    b[-1] = 1

    # Solve the linear system
    steady_state_vector = torch.linalg.solve(A, b)

    # Move the result back to CPU (optional, for output or further processing)
    steady_state_vector_cpu = steady_state_vector.to('cpu').numpy()

    return steady_state_vector_cpu

import torch
import torch.sparse

def solve_lrp_gpu_sparse(P):
    # Check if a GPU is available
    device = torch.device('cuda')

    # Move matrix P to the GPU (if available) and convert it to a sparse tensor
    P_sparse = torch.tensor(P, device=device).to_sparse()

    # Transpose the sparse matrix
    P_t_sparse = torch.transpose(P_sparse, 0, 1)

    # Set up the linear system
    I = torch.eye(P.shape[0], device=device, dtype=P.dtype).to_sparse()
    A_sparse = P_t_sparse - I  # Sparse identity matrix subtraction

    # The right-hand side vector (b)
    b = torch.zeros(P.shape[0], device=device, dtype=P.dtype)  # Zero vector in PyTorch

    # Modify the last row of A and b to enforce the probability constraint
    A_dense = A_sparse.to_dense()  # Converting back to dense for row modification
    A_dense[-1, :] = torch.ones(P.shape[0], device=device)
    b[-1] = 1

    # Convert modified A back to sparse format (if large enough)
    A_sparse = A_dense.to_sparse()

    # Use an iterative solver like Conjugate Gradient (CG) for sparse matrix solving
    # torch.linalg.solve does not support sparse tensors, so we use CG for sparse systems
    def matvec(x):
        return torch.sparse.mm(A_sparse, x.unsqueeze(1)).squeeze(1)

    x0 = torch.randn(P.shape[0], device=device, dtype=P.dtype)  # Initial guess
    steady_state_vector, _ = torch.optim.cg(matvec, b, x0=x0, tol=1e-6, maxiter=1000)

    # Move the result back to CPU (optional, for output or further processing)
    steady_state_vector_cpu = steady_state_vector.to('cpu').numpy()

    return steady_state_vector_cpu


def modify_case33(net, gen_list, EV_list, max_pw_list, PV_list, max_pv_list):
    for i in range(len(gen_list)):
        pn.create.create_gen(net, gen_list[i], 0, 1.05, max_p_mw=max_pw_list[i], type='diesel')
        pn.create.create_storage(net, EV_list[i], 0, 1000)
        pn.create.create_gen(net, PV_list[i], 0, 1.05, max_p_mw=max_pv_list[i], type='PV')

    # pn.create.create_gen(net, 18, 20, 1.05, max_p_mw=100)
    # pn.create.create_gen(net, 22, 20, 1.05, max_p_mw=100)
    # pn.create.create_gen(net, 25, 20, 1.05, max_p_mw=100)
    # pn.crea te.create_gen(net, 33, 20, 1.05, max_p_mw=100)



    return net


def GCI_curve(max_e, x, k, nomial_GCI):
    efficiency_list = []
    for i in range(101):
        efficiency = max_e / (1 + np.exp(- k * (i/100 - x)))
        efficiency_list.append(efficiency)
    efficiency_list = np.array(efficiency_list) / 100
    input_list = 1 / efficiency_list
    average_input = np.mean(input_list)
    scaling_factor = nomial_GCI / average_input
    GCI_curve_list = input_list * scaling_factor

    return efficiency_list, GCI_curve_list


def update_obs(obs, action, this_obs, this_action):
    """update observation based on this obs and this action"""
    index_ = np.arange(len(obs) - 1)
    obs[index_ + 1] = obs[index_]
    obs[0] = this_obs

    action[index_ + 1] = action[index_]
    action[0] = this_action

    obs_ = np.hstack([obs, action])

    return obs_


def process_multi_action(action_list):
    # print(action_list)
    diesel_output = action_list[0]
    ev_control_signal = []
    for i in range(len(action_list) - 1):
        ev_control_signal.append(action_list[i + 1].item())
    # print(diesel_output, ev_control_signal)

    return diesel_output, np.array(ev_control_signal)


def extract_state_list(state_list, EV_num, i_num):
    C_list = []
    D_list = []
    conjection_list = []
    for i in range(EV_num):
        C_list.append(state_list[i * i_num * 3 : i * i_num * 3 + i_num])
        D_list.append(state_list[i * i_num * 3 + i_num : i * i_num * 3 + i_num * 2])
        conjection_list.append(state_list[i * i_num * 3 + i_num * 2 : i * i_num * 3 + i_num * 3])
    D_list.append(state_list[-101:])

    return C_list, D_list, conjection_list


def formulate_transition_matrix(time_stamp, EV_num, CBD_list, residential_list):
    """Time stamp is an integer to distinguish the time. One day has 96 15 min, so time stamp [0, 96]"""
    trans_M = np.zeros([EV_num + 1, EV_num + 1])
    """The case that limited cars need to transit
    The majority cars will stay at its original regions"""
    if 4 * 19 < time_stamp <= 24 * 4 or 0 <= time_stamp <= 4 * 6:
        for i in range(EV_num + 1):
            temp = 0.95
            trans_M[i, :] = (1 - temp) / (EV_num)
            trans_M[i, i] = temp
            st = 0.8
            x_p = 105
            x_u = 130
            stay_in = 0.95
    # Peak time, cars from residential to CBD
    elif 4 * 7 < time_stamp <= 4 * 10:
        st = 0.1
        x_p = 30
        x_u = 50
        stay_in = 0
        for i in residential_list:
            temp = 0.3
            # trans_M[-1, i] = 1 / len(residential_list)
            # trans_M[i, i] = temp / (len(residential_list) + 1)
            trans_M[i, -1] = temp / (len(residential_list) + 1)
            for j in CBD_list:
                trans_M[i, j] = (1 - temp) / len(CBD_list)

            for k in residential_list:
                trans_M[i, k] = temp / (len(residential_list) + 1)

        for i in CBD_list:
            # trans_M[-1, i] = 1 / len(CBD_list)
            for j in CBD_list:
                temp = 0.7
                trans_M[i, j] = temp / (len(CBD_list))

            for k in residential_list:
                trans_M[i, k] = (1 - temp) / len(residential_list + 1)
            trans_M[-1, i] = (1 - temp) / len(residential_list + 1)


        # for k in CBD_list:
        #         trans_M[-1, k] = 0.5 / len(CBD_list)
        for i in range(EV_num):
            trans_M[-1, i] = 1 / (EV_num + 1)
        trans_M[-1, -1] = 1 / (EV_num + 1)

    elif 4 * 17 < time_stamp <= 4 * 19:
        st = 0.1
        x_p = 20
        x_u = 50
        stay_in = 0
        for i in residential_list:
            temp = 0.9
            # trans_M[-1, i] = 1 / len(residential_list)
            # trans_M[i, i] = temp / (len(residential_list) + 1)
            trans_M[i, -1] = temp / (len(residential_list) + 1)
            for j in CBD_list:
                trans_M[i, j] = (1 - temp) / len(CBD_list)

            for k in residential_list:
                trans_M[i, k] = temp / (len(residential_list) + 1)

        for i in CBD_list:
            # trans_M[-1, i] = 1 / len(CBD_list)
            for j in CBD_list:
                temp = 0.1
                trans_M[i, j] = temp / (len(CBD_list))

            for k in residential_list:
                trans_M[i, k] = (1 - temp) / len(residential_list + 1)
            trans_M[-1, i] = (1 - temp) / len(residential_list + 1)

        # for k in CBD_list:
        #         trans_M[-1, k] = 0.5 / len(CBD_list)
        for i in range(EV_num):
            trans_M[-1, i] = 1 / (EV_num + 1)
        trans_M[-1, -1] = 1 / (EV_num + 1)

    # normal time, all cars are randomly walk
    else:
        x_p = 70
        st = 0.2
        x_u = 100
        stay_in = 0
        for i in range(EV_num + 1):
            temp = 0.9
            trans_M[i, :] = (1 - temp) / (EV_num)
            trans_M[i, i] = temp
        # trans_M = np.ones([EV_num + 1, EV_num + 1]) / (EV_num + 1)

    # trans_M[:, :-1] = trans_M[:, :-1] * np.clip(np.random.normal(1, 0.01, trans_M[:, :-1].shape), a_min=0.9, a_max=1.1)
    trans_M[:, -1] = 1 - np.sum(trans_M[:, :-1], 1)

    return trans_M, st, x_u, x_p, stay_in


def extract_EV_distribution(C_list, D_list):
    p_C_list, p_D_list, p_Conjection_list, total_P_list = [], [], [], []
    for i in range(len(C_list)):
        p_C = np.sum(C_list[i])
        p_D = np.sum(D_list[i])
        total_p = p_C + p_D
        p_C_list.append(p_C)
        p_D_list.append(p_D)
        total_P_list.append(total_p)

    return p_C_list, p_D_list, total_P_list


def update_C_dist(C_dist, new_dist):
    C_dist[1:, :] = C_dist[:-1, :]
    C_dist[0, :] = new_dist

    return C_dist


def defualt_QP_ratio(net):
    QP_ratio = net.load.iloc[:, 3] / net.load.iloc[:, 2]

    return QP_ratio


def normalize_dataframe(df):

        # Z-score Standardization: Rescale the data to have mean 0 and standard deviation 1
    df_normalized = (df - df.mean()) / df.std()

    return df_normalized




# def calculate_ev_state(ev_list):
#     M_table, C_table, D_table, lrp_table = [], [], [], []
#     for i in range(len(ev_list)):
#         M_table = np.append(M_table, ev_list[i].M, axis=2)
#         C_table = np.hstack([C_table, ev_list[i].Ci_list])
#         D_table = np.hstack([D_table, ev_list[i].Di_list])










# def formulate_Pg(net):
#     """Formulate Pg, an NxK matrix, N for node and K for gen_num"""
#     bus_num, gen_num, line_num = basic_param(net)
#     gen_list = gather_gen(net)
#     Pg = pd.DataFrame(np.zeros([bus_num, gen_num]))
#
#     j = 0
#     for i in range(gen_num):
#         Pg.iloc[gen_list.iloc[i, 0], j] = gen_list.iloc[i, 1]
#         j = j + 1
#
#     return Pg
#
# def formulate_Eg(GCI, gen_list):
#     """Rg: ECEF, ejected CEF, Kx1 colum vector"""
#     GCI = np.array(GCI)
#     # Eg = GCI * gen_list.iloc[:, 1].to_numpy()
#     # print(Eg)
#     return GCI





