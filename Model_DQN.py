from dqn_Parameter import dqn_Parameter
from env import ENVIRONMENT
from Brain import DQN
import numpy as np
import time
import random


def Model_DQN(Learning_Rate, max_iter, q_table, sol=None):
    if sol is None:
        sol = [5]
    start = time.time()  # record time
    agent_reward_list = []  # record agent reward
    TDMA_reward_list = []
    reward_list = []  # record total reward
    agent_state_list = []
    agent_action_list = []
    env = ENVIRONMENT(state_size=60)
    state = env.reset()
    counter2 = 0
    a = 0
    max_iter = 100

    dqn_agent = DQN(env.state_size,  # the number of DRL state
                    env.n_actions,  # the number of DRL action
                    env.n_nodes,  # the number of nodes
                    state_action_memory_size=2 * (env.DRL_delay), memory_size=dqn_Parameter.memory_size, replace_target_iter=dqn_Parameter.replace_target_iter,
                    batch_size=dqn_Parameter.batch_size, learning_rate=Learning_Rate,
                    gamma=0.95, epsilon=sol, epsilon_min=0.001, epsilon_decay=0.996,
                    )

    for i in range(max_iter):
        agent_action = dqn_agent.choose_action(state)
        observation_, reward, agent_reward, TDMA_reward = env.step(agent_action)

        if i < env.DRL_delay * 2 - 1:
            next_state = env.reset()
        else:
            next_state = np.concatenate([agent_state_list[counter2][2:], [agent_action_list[counter2], observation_]])
            counter2 += 1

        if i >= env.DRL_delay * 2 - 1:
            dqn_agent.store_transition(state, agent_action, reward, next_state)

        agent_state_list.append(state)
        agent_action_list.append(agent_action)

        agent_reward_list.append(agent_reward)  # store agent reward
        TDMA_reward_list.append(TDMA_reward)  # store TDMA reward
        reward_list.append(reward)  # store total reward

        # --------------------------------------------------------------------------------------------------------------
        # We omit the adaptive training mechanism here.
        # --------------------------------------------------------------------------------------------------------------

        if i > 200 and a == 0:
            dqn_agent.learn()

        state = next_state

        print(i)

    with open('rewards/agent_len5e4_M40.txt', 'w') as my_agent:
        for i in agent_reward_list:
            my_agent.write(str(i) + '   ')
    with open('rewards/TDMA_len5e4_M40.txt', 'w') as my_TDMA:
        for i in TDMA_reward_list:
            my_TDMA.write(str(i) + '   ')
    Total_reward  = agent_reward_list[-2000:] + TDMA_reward_list[-2000:]
    return agent_reward_list[-2000:], TDMA_reward_list[-2000:], Total_reward


