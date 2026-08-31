import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def coordinate_attention(x, dim):
    # Global pooling along spatial dimensions (simulated for vector input)
    avg_pool = tf.reduce_mean(x, axis=1, keepdims=True)
    max_pool = tf.reduce_max(x, axis=1, keepdims=True)

    concat = tf.concat([avg_pool, max_pool], axis=1)

    ca = Dense(dim, activation='sigmoid')(concat)
    out = x * ca

    return out


def build_agent(Learning_Rate, state_dim, action_dim):
    s = Input(shape=(state_dim,))

    x = Dense(64, activation='relu')(s)

    # Coordinate Attention
    x = Lambda(lambda z: coordinate_attention(z, 64))(x)

    x = Dense(64, activation='relu')(x)
    a = Dense(action_dim, activation='tanh')(x)

    model = Model(s, a)
    model.compile(optimizer=Adam(Learning_Rate), loss='mse')

    return model


def Model_MDRL(Learning_Rate, sol=None, state_dim=8, num_agents=3, action_dim=2, gamma=0.95):
    if sol is None:
        sol = [1000, 10000]
    agents = [build_agent(Learning_Rate, state_dim, action_dim) for _ in range(num_agents)]

    reward_list = []
    penalty_list = []

    for ep in range(sol[1]):

        states = [np.random.randn(state_dim) for _ in range(num_agents)]
        total_reward = 0
        total_penalty = 0

        for step in range(sol[0]):

            actions = []
            for i in range(num_agents):
                action = agents[i].predict(states[i].reshape(1, -1), verbose=0)[0]
                actions.append(action)

            # -------- Environment Simulation --------
            next_states = [np.random.randn(state_dim) for _ in range(num_agents)]

            # reward & penalty (multi-agent cooperative rule)
            reward = -np.mean([np.sum(a ** 2) for a in actions])  # minimize energy/action
            penalty = abs(reward) if reward < 0 else 0

            total_reward += reward
            total_penalty += penalty
            for i in range(num_agents):
                target = reward + gamma * np.mean(actions[i])
                agents[i].train_on_batch(states[i].reshape(1, -1),
                                         np.ones((1, action_dim)) * target)

            states = next_states

        reward_list.append(total_reward)
        penalty_list.append(total_penalty)

    return reward_list, penalty_list
