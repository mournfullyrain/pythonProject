import numpy as np
import pandas as pd
import pyswarms as ps
from functools import partial
from Env_guided_study import Env_guided_study
import time




load_list = []
renewable_output_list = []
EV_list = []
expected_output_list = []
position = []
diesel_output_list = []
ext_grid_output = []
carbon_emission_list = []
penalty_list = []
load_info_list = []
storage_info_list = []
voltage_info_list = []
# Define the objective function (to be minimized)
def objective_function(action_batch, count):
    # Initialize the environment with a longer trajectory


    # Reset environment

    global load_info_list
    total_reward = []  # Initialize total reward for the episode
    total_pl = 0

    # next = True
    # diesel_output = 0
    # print(count)

    # Loop through each action (action_batch is a 2D array with shape (n_particles, 16))
    # print(len(action_batch))

    for action in action_batch:
        # action = np.random.uniform(low=-1, high=1, size=env.action_space.shape)
        obs, reward, done, truncate, info = env.step(action, count)  # Pass single action
        # next = False
        # print(reward)
        # Print the reward for the current step
        # print(f"Step {step + 1}, Reward: {reward}")
        load_list.append(info['load'])
        renewable_output_list.append(info['renewable_output'])
        EV_list.append(info['total_EV_output'])
        expected_output_list.append(info['expected_output'])
        position.append(info['position'])
        diesel_output_list.append(np.mean(info['diesel_output']))
        ext_grid_output.append(np.mean(info['total_ext_output']))
        carbon_emission_list.append(info['actual_carbon'])
        penalty_list.append(np.mean(info['penalty']))





        # print(load_info_list)


        # Accumulate the reward
        total_reward.append(-reward)
        # diesel_output += info['diesel_output']
        total_pl += info['expected_output']
        # print(info['position'])
        # print(info['total_EV_output'], (info['next_soc']))

        # If the episode is done or truncated, break out of the loop
        if done or truncate:
            break

    # print(f"iteration {count}, Reward: {total_reward / 20}")
    # total_reward = 0
    # print(total_pl)

    # We want to maximize the total reward over the trajectory, so we return the negative reward
    return total_reward


# Define bounds for the action space (16 dimensions, each between -1 and 1)
lower_bounds = np.full(11, -1)
upper_bounds = np.full(11, 1)

# Create a bounds object for pyswarms
bounds = (lower_bounds, upper_bounds)
env = Env_guided_study()
obs, _ = env.reset(test=True)

# Initialize PSO: GlobalBestPSO optimizer



cost_list = []
total_cost_list = []
carbon_list = []
time_start = time.time()
# Run PSO to optimize the action space
for i in range(96 * 7):
    optimizer = ps.single.GlobalBestPSO(n_particles=1, dimensions=11, options={'c1': 0.01, 'c2': 0.01, 'w': 0.01},
                                        bounds=bounds)
    # print(i)
    objective_with_params = partial(objective_function, count=i)
    best_cost, best_action = optimizer.optimize(objective_with_params, iters=1, verbose=0)
    obs, reward, done, truncate, info = env.step(best_action, count=i, next=True)
    if len(load_info_list) == 0:
        load_info_list = info['load_info']
        storage_info_list = info['storage_info']
    else:
        # j = 0
        # for i in np.array([9, 10, 19, 23, 27, 28]) - 1:
        #     # print(info['storage_info'][int(j)])
        #     info['load_info'][i] += info['storage_info'][int(j)]
        #     j += 1
        load_info_list = np.vstack((load_info_list, info['load_info']))
        storage_info_list = np.vstack((storage_info_list, info['storage_info']))
    # print(info['load_info'])
    # print(load_info_list.shape)
    cost_list.append(-best_cost)
    total_cost_list.append(-best_cost)
    carbon_list.append(info['actual_carbon'])
    voltage_info_list.append(np.min(info['voltage_info']))
    if (i + 1) % 1 == 0:
        time_end = time.time()
        print(f'average_reward: {np.mean(total_cost_list)}, episode_reward: {np.mean(cost_list)}, reward: {reward}, load: {info['load']}, position: {position[-1]} '
              f'renewable_output: {info['renewable_output']}, EV_output: {info['total_EV_output']}, expected_output: {info['expected_output']}, \n'
              f'time: {time_end - time_start}, diesel_output: {sum(info['diesel_output'])}, ext_grid_output: {info['total_ext_output']}, carbon_emission: {info['actual_carbon'], np.mean(carbon_list)}, '
              f'average_penalty: {np.mean(penalty_list)} \n')
        cost_list = []
        position = []
        expected_output_list = []
        load_list = []
        renewable_output_list = []
        EV_list = []
        diesel_output_list = []
        time_start = time.time()
        pd.DataFrame(np.array(cost_list)).to_csv('PSO_reward_benchmark.csv')
        pd.DataFrame(load_info_list).to_csv('load_info.csv')
        pd.DataFrame(storage_info_list).to_csv('storage_info.csv')
        pd.DataFrame(voltage_info_list).to_csv('voltage_info.csv')

    # print(f'count: {i}, reward: {-best_cost}')


