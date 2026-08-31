import numpy as np
from Model_MDRL import Model_MDRL
from dqn_Parameter import dqn_Parameter


def energy_cost(power, T_wd, c_e):
    """
    power : power consumed (kW)
    T_wd  : water delivery time (hours)
    c_e   : energy cost per kWh
    """
    E = power * T_wd  # energy in kWh
    C_energy = E * c_e
    return C_energy


def objfun(Soln):
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        for i in range(Soln.shape[0]):
            sol = Soln[i]
            dqn_Parameter.memory_size = int(sol[0])  # learning rate for actor
            dqn_Parameter.replace_target_iter = 200  # learning rate for critic
            dqn_Parameter.batch_size = int(sol[1])  # reward discount
            dqn_Parameter.learning_rate = 0.01  # soft replacement
            agent_reward_list, TDMA_reward_list, Total_reward = Model_MDRL(sol, dqn_Parameter.q_table)
            velocity = np.random.uniform(0.5, 5)  # m/s
            flow_rate = np.random.uniform(1, 10)  # L/s
            travel_time = dqn_Parameter.state / (velocity + 1e-9)
            pump_time = dqn_Parameter.action / (flow_rate + 1e-9)
            T_wd = travel_time + pump_time  # Water delivery time
            power = 1.0
            c_e = 0.1
            c_maint = 0.05
            c_misc = 0.02
            C_energy = energy_cost(power, T_wd, c_e)
            OperatingCost = C_energy + c_maint + c_misc
            Penalty = 0.5
            Fitn[i] = (1 / Total_reward) + Penalty + T_wd + OperatingCost
        return Fitn
    else:
        sol = Soln
        dqn_Parameter.memory_size = int(sol[0])  # learning rate for actor
        dqn_Parameter.replace_target_iter = 200  # learning rate for critic
        dqn_Parameter.batch_size = sol[1]  # reward discount
        dqn_Parameter.learning_rate = 0.01  # soft replacement
        agent_reward_list, TDMA_reward_list, Total_reward = Model_MDRL(sol, dqn_Parameter.q_table)
        velocity = np.random.uniform(0.5, 5)  # m/s
        flow_rate = np.random.uniform(1, 10)  # L/s
        travel_time = dqn_Parameter.state / (velocity + 1e-9)
        pump_time = dqn_Parameter.action / (flow_rate + 1e-9)
        T_wd = travel_time + pump_time  # Water delivery time
        power = 1.0
        c_e = 0.1
        c_maint = 0.05
        c_misc = 0.02
        C_energy = energy_cost(power, T_wd, c_e)
        OperatingCost = C_energy + c_maint + c_misc
        Penalty = 0.5
        Fitn = (1 / Total_reward) + Penalty + T_wd + OperatingCost
    return Fitn
