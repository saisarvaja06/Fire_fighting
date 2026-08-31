import os
from numpy import matlib
from ABOA import ABOA
from BlockChain import BlockChain
from DMO import DMO
from Model_DDPG import Model_DDPG
from Model_DRL import Model_DRL
from Model_MDRL import Model_MDRL
from Plot_Results import *
from Proposed import Proposed
from QSO import QSO
from TBA import TBA
from env_hypers import env_hypers
import numpy as np
from pypdf import PdfReader
from dqn_Parameter import dqn_Parameter
from Model_DQN import Model_DQN
from objfun import objfun, energy_cost

# Read Dataset
an = 0
if an == 1:
    Path = './Drawings/Drawings'
    outDir = os.listdir(Path)
    Data = []
    for n in range(len(outDir)):
        FileName = Path + '/' + outDir[n]
        reader = PdfReader(FileName)
        with open(FileName, "r", encoding="utf-8",
                  errors="ignore") as f:
            data = f.read()
            Data.append(data)
    np.save('Data.npy', np.reshape(np.asarray(Data), (-1, 1)))

# BlockChain
an = 0
if an == 1:
    Data = np.load('Data.npy', allow_pickle=True)
    SuData = BlockChain(Data)
    np.save('SecuredData', SuData["data"])

Vary_state_size = [15, 30, 45, 60, 75]

# Optimization for Reinforcement Learning
an = 0
if an == 1:
    Data = np.load('SecuredData.npy', allow_pickle=True)
    Algm = ['DMO', 'ABOA', 'QSO', 'TBA', 'Proposed']
    BestSol = []
    for n in range(len(Vary_state_size)):
        env_hypers.USER_NUM = Vary_state_size[n]
        Npop = 10
        ch_len = 2
        xmin = matlib.repmat([1000, 10000], Npop, 1)
        xmax = matlib.repmat([10000, 100000], Npop, 1)
        initsol = np.zeros(xmax.shape)
        for p1 in range(Npop):
            for p2 in range(ch_len):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        fname = objfun
        Max_iter = 50

        print("DMO...")
        env_hypers.alg = 1
        [bestfit1, fitness1, bestsol1, time] = DMO(initsol, fname, xmin, xmax, Max_iter)

        print("ABOA...")
        env_hypers.alg = 2
        [bestfit2, fitness2, bestsol2, time1] = ABOA(initsol, fname, xmin, xmax, Max_iter)

        print("QSO...")
        env_hypers.alg = 3
        [bestfit3, fitness3, bestsol3, time2] = QSO(initsol, fname, xmin, xmax, Max_iter)

        print("SRO...")
        env_hypers.alg = 4
        [bestfit4, fitness4, bestsol4, time3] = TBA(initsol, fname, xmin, xmax, Max_iter)

        print("Proposed...")
        env_hypers.alg = 5
        [bestfit5, fitness5, bestsol5, time4] = Proposed(initsol, fname, xmin, xmax, Max_iter)

        BestSol = [bestsol1, bestsol2, bestsol3, bestsol4, bestsol5]
    np.save('BestSol.npy', np.asarray(BestSol))

# Reinforcement Learning
an = 0
if an == 1:
    TDMA_Rewards = []
    Agent_Rewards = []
    Feature = np.load('SecuredData.npy', allow_pickle=True)
    BestSol = np.load('BestSol.npy', allow_pickle=True)
    env_hypers.USER_NUM = 5
    dqn_Parameter.memory_size = 500  # learning rate for actor
    dqn_Parameter.replace_target_iter = 200  # learning rate for critic
    dqn_Parameter.batch_size = 32  # reward discount
    dqn_Parameter.learning_rate = 0.01  # soft replacement
    power = 1.0
    c_e = 0.1
    c_maint = 0.05
    c_misc = 0.02
    max_iter = 50
    Learning_Rate = [0.11, 0.22, 0.33, 0.44]
    for Learn in range(len(Learning_Rate)):
        for j in range(BestSol.shape[0]):
            sol = np.round(BestSol[j, :]).astype(np.int16)
            dqn_Parameter.q_table = [dqn_Parameter.state, dqn_Parameter.action] * (
                    dqn_Parameter.reward + dqn_Parameter.gamma * max(dqn_Parameter.state, dqn_Parameter.state))
            agent_reward_list, TDMA_reward_list, Total_reward = Model_MDRL(Learning_Rate[Learn], sol, dqn_Parameter.state)
        agent_reward_listDRL, TDMA_reward_listDRL = Model_DRL(Learning_Rate[Learn], dqn_Parameter.state, dqn_Parameter.action)
        agent_reward_listDQN, TDMA_reward_listDQN = Model_DQN(Learning_Rate[Learn], max_iter, dqn_Parameter.q_table)
        agent_reward_listDDPG, TDMA_reward_listDDPG = Model_DDPG(Learning_Rate[Learn], dqn_Parameter.state, dqn_Parameter.action)
        agent_reward_list, TDMA_reward_list = Model_MDRL(Learning_Rate[Learn], dqn_Parameter.q_table)
        velocity = np.random.uniform(0.5, 5)  # m/s
        flow_rate = np.random.uniform(1, 10)  # L/s
        travel_time = dqn_Parameter.state / (velocity + 1e-9)
        pump_time = dqn_Parameter.action / (flow_rate + 1e-9)
        T_wd = travel_time + pump_time  # Water delivery time
        C_energy = energy_cost(power, T_wd, c_e)
        OperatingCost = C_energy + c_maint + c_misc
        TDMA_Rewards.append(agent_reward_list)
        Agent_Rewards.append(TDMA_reward_list)
    np.save('TDMA_Rewards.npy', np.asarray(TDMA_Rewards))
    np.save('Agent_Rewards.npy', np.asarray(Agent_Rewards))

plotConv()
Plots_Results()
Table()
plot_Rew_results()
plot_Penalty()
Plot_Proposed_Results()
