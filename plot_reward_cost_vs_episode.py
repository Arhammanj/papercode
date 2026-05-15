#!/usr/bin/env python3

import json
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from src.mg_env import MicroGridEnv
from src.q_agent import QAgent
from src.loops import train, plot_reward_cost_curves
from src.utils import set_seed
from src.config import TENSORBOARD_LOG_DIR


def _moving_avg(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1:
        return x.astype(np.float64)
    if x.size < w:
        return np.array([], dtype=np.float64)
    return np.convolve(x, np.ones(w, dtype=np.float64) / w, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and plot reward/cost vs episode")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--moving-avg", type=int, default=100)
    parser.add_argument(
        "--hparams",
        type=str,
        default="saved_agents/MgProject1/2/hparams.json",
        help="Path to hparams.json (relative to repo root)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Output directory for CSV/PNG (relative to repo root)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    hparams_path = (repo_root / args.hparams).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(hparams_path, "r", encoding="utf-8") as f:
        hparams = json.load(f)

    env_name = "MgProject1"
    env = MicroGridEnv()
    set_seed(env, args.seed)

    agent = QAgent(env, log_dir=str(TENSORBOARD_LOG_DIR / env_name / "plot_run"), **hparams)

    rewards, costs = train(
        agent,
        env,
        n_episodes=args.episodes,
        log_dir=TENSORBOARD_LOG_DIR / env_name / "plot_run",
        report_interval=100,
    )

    rewards_np = np.asarray(rewards, dtype=np.float64)
    costs_np = np.asarray(costs, dtype=np.float64)

    reward_ma = _moving_avg(rewards_np, args.moving_avg)
    cost_ma = _moving_avg(costs_np, args.moving_avg)

    df = pd.DataFrame(
        {
            "episode": np.arange(1, len(rewards_np) + 1),
            "reward": rewards_np,
            "cost": costs_np,
        }
    )

    if reward_ma.size > 0:
        df.loc[args.moving_avg - 1 :, "reward_ma"] = reward_ma
        df.loc[args.moving_avg - 1 :, "cost_ma"] = cost_ma

    csv_path = out_dir / f"reward_cost_{args.episodes}_episodes.csv"
    png_path = out_dir / f"reward_cost_{args.episodes}_episodes.png"

    df.to_csv(csv_path, index=False)

    plot_reward_cost_curves(
        reward_per_episode=rewards,
        operation_cost_per_episode=costs,
        moving_avg_window=args.moving_avg,
        save_path=png_path,
    )

    print(f"Saved CSV: {csv_path}")
    print(f"Saved PNG: {png_path}")


if __name__ == "__main__":
    main()
