import numpy as np
import random


def Model_DRL(Learning_Rate, states, actions, episodes=100, alpha=0.1, gamma=0.9, epsilon=0.1):
    """
    states  : number of states
    actions : number of actions
    returns : reward list, penalty list, Q-table
    """

    # Q-table initialization
    Q = np.zeros((states, actions))

    reward_list = []
    penalty_list = []

    for ep in range(episodes):

        state = random.randint(0, states - 1)
        total_reward = 0
        total_penalty = 0

        for step in range(50):  # steps per episode

            # epsilon-greedy action selection
            if random.random() < Learning_Rate:
                action = random.randint(0, actions - 1)
            else:
                action = np.argmax(Q[state])

            # environment simulation (example)
            next_state = random.randint(0, states - 1)

            # reward & penalty function
            reward = 1 if next_state > state else -1
            penalty = abs(reward) if reward < 0 else 0

            # Q-learning update
            Q[state, action] = Q[state, action] + alpha * (
                    reward + gamma * np.max(Q[next_state]) - Q[state, action]
            )

            state = next_state
            total_reward += reward
            total_penalty += penalty

        reward_list.append(total_reward)
        penalty_list.append(total_penalty)

    return reward_list, penalty_list
