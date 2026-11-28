"""Q-learning on Taxi-v4.

Train a fresh agent (overwrites the Q-table):
    python3 taxi_qlearning.py train
    python3 taxi_qlearning.py train --episodes 50000 --output my_table.npy --watch

Run an existing agent (read-only, never writes the Q-table):
    python3 taxi_qlearning.py run
    python3 taxi_qlearning.py run --episodes 5
    python3 taxi_qlearning.py run --no-watch
    python3 taxi_qlearning.py run --q-table my_table.npy
"""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from tqdm import tqdm

# Default Q-table location: next to this script, regardless of where it's run from
DEFAULT_Q_TABLE_PATH = Path(__file__).resolve().parent / "taxi_q_table.npy"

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


# ---------------- Modes ----------------
def train_fresh(args):
    """Train a new Q-table from scratch, evaluate it, and save it to args.output."""
    env = gym.make(env_id)  # no render_mode -> fast training
    print("Observation space:", env.observation_space.n, "| Action space:", env.action_space.n)

    Q_table = create_Q_table(env.observation_space.n, env.action_space.n)
    Q_table = train(args.episodes, min_epsilon, max_epsilon, decay_rate, env, max_steps, Q_table)

    mean_reward, std_reward = evaluate_agent(env, max_steps, n_eval_episodes, Q_table, eval_seed)
    print(f"Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")
    env.close()

    # np.save appends ".npy" when it's missing; mirror that so the message shows the real path
    output = args.output if args.output.suffix == ".npy" else args.output.with_name(args.output.name + ".npy")
    np.save(output, Q_table)
    print(f"Saved Q-table to {output}")

    if args.watch:
        watch_agent(Q_table)


def run_existing(args):
    """Load a saved Q-table, report its evaluation score, and optionally watch it play.

    Read-only: this never writes to the Q-table file.
    """
    if not args.q_table.exists():
        sys.exit(f"No Q-table found at {args.q_table}. Train one first: python3 {Path(__file__).name} train")

    Q_table = np.load(args.q_table)
    print(f"Loaded Q-table from {args.q_table}")

    env = gym.make(env_id)
    expected_shape = (env.observation_space.n, env.action_space.n)
    if Q_table.shape != expected_shape:
        env.close()
        sys.exit(f"Q-table shape {Q_table.shape} does not match {env_id} {expected_shape}.")

    mean_reward, std_reward = evaluate_agent(env, max_steps, n_eval_episodes, Q_table, eval_seed)
    print(f"Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")
    env.close()

    if not args.no_watch:
        watch_agent(Q_table, n_episodes=args.episodes)


def parse_args():
    parser = argparse.ArgumentParser(description=f"Q-learning on {env_id}.")
    subparsers = parser.add_subparsers(dest="mode", required=True, metavar="{train,run}")

    train_parser = subparsers.add_parser("train", help="train a fresh agent and save its Q-table (overwrites)")
    train_parser.add_argument("--episodes", type=int, default=n_training_episodes,
                              help=f"number of training episodes (default: {n_training_episodes})")
    train_parser.add_argument("--output", type=Path, default=DEFAULT_Q_TABLE_PATH,
                              help=f"where to save the Q-table (default: {DEFAULT_Q_TABLE_PATH.name} next to this script)")
    train_parser.add_argument("--watch", action="store_true", help="watch the agent play after training")
    train_parser.set_defaults(func=train_fresh)

    run_parser = subparsers.add_parser("run", help="evaluate and watch a saved agent (read-only)")
    run_parser.add_argument("--q-table", type=Path, default=DEFAULT_Q_TABLE_PATH,
                            help=f"Q-table to load (default: {DEFAULT_Q_TABLE_PATH.name} next to this script)")
    run_parser.add_argument("--episodes", type=int, default=3, help="number of episodes to watch (default: 3)")
    run_parser.add_argument("--no-watch", action="store_true", help="only print the evaluation score, don't open a window")
    run_parser.set_defaults(func=run_existing)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.func(args)
