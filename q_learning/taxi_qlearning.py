"""Q-learning on Taxi-v4.

Run:            python3 taxi_qlearning.py
Watch agent:    python3 taxi_qlearning.py --watch
"""
import sys

import gymnasium as gym
import numpy as np
from tqdm import tqdm

# ---------------- Hyperparameters ----------------
# Training
n_training_episodes = 250000
learning_rate = 0.7

# Evaluation
n_eval_episodes = 100
# Each seed gives a specific starting state, so everyone evaluates on the same starts
eval_seed = [16,54,165,177,191,191,120,80,149,178,48,38,6,125,174,73,50,172,100,148,146,6,25,40,68,148,49,167,9,97,164,176,61,7,54,55,
 161,131,184,51,170,12,120,113,95,126,51,98,36,135,54,82,45,95,89,59,95,124,9,113,58,85,51,134,121,169,105,21,30,11,50,65,12,43,82,145,152,97,106,55,31,85,38,
 112,102,168,123,97,21,83,158,26,80,63,5,81,32,11,28,148]

# Environment
env_id = "Taxi-v4"
max_steps = 99
gamma = 0.95

# Exploration
max_epsilon = 1.0
min_epsilon = 0.05
decay_rate = 0.005


# ---------------- Q-learning ----------------
def create_Q_table(obs_space, act_space):
    return np.zeros((obs_space, act_space))


def greedy_policy(Q_table, state):
    return int(np.argmax(Q_table[state]))


def epsilon_greedy_policy(env, Q_table, state, epsilon):
    if np.random.random() > epsilon:
        return greedy_policy(Q_table, state)   # exploit
    return env.action_space.sample()           # explore


def train(n_training_episodes, min_epsilon, max_epsilon, decay_rate, env, max_steps, Q_table):
    for episode in tqdm(range(n_training_episodes)):
        epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        state, info = env.reset()

        for step in range(max_steps):
            action = epsilon_greedy_policy(env, Q_table, state, epsilon)
            new_state, reward, terminated, truncated, info = env.step(action)

            # Q(s,a) <- Q(s,a) + lr * [r + gamma * max_a' Q(s',a') - Q(s,a)]
            Q_table[state, action] += learning_rate * (
                reward + gamma * np.max(Q_table[new_state]) - Q_table[state, action]
            )

            if terminated or truncated:
                break
            state = new_state

    return Q_table


def evaluate_agent(env, max_steps, n_eval_episodes, Q_table, seed):
    episode_rewards = []
    for episode in tqdm(range(n_eval_episodes)):
        if seed:
            state, info = env.reset(seed=seed[episode])
        else:
            state, info = env.reset()

        total_reward = 0
        for step in range(max_steps):
            action = greedy_policy(Q_table, state)
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        episode_rewards.append(total_reward)

    return np.mean(episode_rewards), np.std(episode_rewards)


def watch_agent(Q_table, n_episodes=3):
    env = gym.make(env_id, render_mode="human")
    try:
        for _ in range(n_episodes):
            state, info = env.reset()
            for step in range(max_steps):
                state, reward, terminated, truncated, info = env.step(greedy_policy(Q_table, state))
                if terminated or truncated:
                    break
    finally:
        env.close()  # closes the pygame window cleanly


if __name__ == "__main__":
    env = gym.make(env_id)  # no render_mode -> fast training
    print("Observation space:", env.observation_space.n, "| Action space:", env.action_space.n)

    Q_table = create_Q_table(env.observation_space.n, env.action_space.n)
    Q_table = train(n_training_episodes, min_epsilon, max_epsilon, decay_rate, env, max_steps, Q_table)

    mean_reward, std_reward = evaluate_agent(env, max_steps, n_eval_episodes, Q_table, eval_seed)
    print(f"Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")

    np.save("taxi_q_table.npy", Q_table)
    print("Saved Q-table to taxi_q_table.npy")
    env.close()

    if "--watch" in sys.argv:
        watch_agent(Q_table)
