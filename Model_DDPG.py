import numpy as np
import random
from collections import deque
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
import tensorflow as tf


def build_actor(state_dim, action_dim):
    s = Input(shape=(state_dim,))
    x = Dense(64, activation='relu')(s)
    x = Dense(64, activation='relu')(x)
    a = Dense(action_dim, activation='tanh')(x)
    return Model(s, a)


def build_critic(state_dim, action_dim):
    s = Input(shape=(state_dim,))
    a = Input(shape=(action_dim,))
    x = tf.concat([s, a], axis=1)
    x = Dense(64, activation='relu')(x)
    x = Dense(64, activation='relu')(x)
    q = Dense(1)(x)
    return Model([s, a], q)


def Model_DDPG(Learning_Rate, state_dim=4, action_dim=1, episodes=50, gamma=0.99, tau=0.005):
    # Actor & Critic Networks
    actor = build_actor(state_dim, action_dim)
    critic = build_critic(state_dim, action_dim)
    target_actor = build_actor(state_dim, action_dim)
    target_critic = build_critic(state_dim, action_dim)

    actor_optimizer = Adam(Learning_Rate)
    critic_optimizer = Adam(Learning_Rate)

    # Copy weights to target networks
    target_actor.set_weights(actor.get_weights())
    target_critic.set_weights(critic.get_weights())

    # Replay Buffer
    memory = deque(maxlen=10000)

    reward_list = []
    penalty_list = []

    for ep in range(episodes):

        state = np.random.randn(state_dim)
        total_reward = 0
        total_penalty = 0

        for step in range(50):

            # Actor chooses action
            action = actor.predict(state.reshape(1, -1), verbose=0)[0]
            action = action + np.random.normal(0, 0.1, size=action_dim)  # exploration noise

            # Environment (dummy simulation)
            next_state = np.random.randn(state_dim)
            reward = -np.sum(np.square(action))  # reward function
            penalty = abs(reward) if reward < 0 else 0

            done = step == 49

            memory.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward
            total_penalty += penalty

            # Training
            if len(memory) > 64:
                batch = random.sample(memory, 64)
                states = np.array([b[0] for b in batch])
                actions = np.array([b[1] for b in batch])
                rewards = np.array([b[2] for b in batch]).reshape(-1, 1)
                next_states = np.array([b[3] for b in batch])
                dones = np.array([b[4] for b in batch]).reshape(-1, 1)

                next_actions = target_actor.predict(next_states, verbose=0)
                target_q = target_critic.predict([next_states, next_actions], verbose=0)
                y = rewards + gamma * target_q * (1 - dones)

                # Critic update
                with tf.GradientTape() as tape:
                    q_values = critic([states, actions])
                    critic_loss = tf.reduce_mean(tf.square(y - q_values))
                grads = tape.gradient(critic_loss, critic.trainable_variables)
                critic_optimizer.apply_gradients(zip(grads, critic.trainable_variables))

                # Actor update
                with tf.GradientTape() as tape:
                    actions_pred = actor(states)
                    actor_loss = -tf.reduce_mean(critic([states, actions_pred]))
                grads = tape.gradient(actor_loss, actor.trainable_variables)
                actor_optimizer.apply_gradients(zip(grads, actor.trainable_variables))

                # Soft update target networks
                for target, source in zip(target_actor.variables, actor.variables):
                    target.assign(tau * source + (1 - tau) * target)
                for target, source in zip(target_critic.variables, critic.variables):
                    target.assign(tau * source + (1 - tau) * target)

        reward_list.append(total_reward)
        penalty_list.append(total_penalty)

    return reward_list, penalty_list
