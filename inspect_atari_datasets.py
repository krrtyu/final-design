"""
Atari Minari 数据集检查工具。

用途：
1) 查看每个数据集的 episode 数、步数统计、回报统计
2) 查看观测与动作形状、动作分布、奖励稀疏度
3) 帮助选择适合论文实验的数据集

示例：
  python inspect_atari_datasets.py
  python inspect_atari_datasets.py --datasets atari/battlezone/expert-v0,atari/pong/expert-v0
  python inspect_atari_datasets.py --max-episodes 0 --save-csv atari_dataset_report.csv
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import minari


DEFAULT_DATASETS = [
    "atari/battlezone/expert-v0",
    "atari/bowling/expert-v0",
    "atari/breakout/expert-v0",
    "atari/pong/expert-v0",
]


def _to_array_obs(obs):
    if isinstance(obs, dict):
        if "state" in obs:
            obs = obs["state"]
        elif "observation" in obs:
            obs = obs["observation"]
        elif len(obs) > 0:
            obs = list(obs.values())[0]
    return np.asarray(obs)


def inspect_dataset(name: str, max_episodes: int = 0):
    try:
        dataset = minari.load_dataset(name)
    except Exception as e:
        return {"dataset": name, "status": f"load_failed: {e}"}

    ep_lens = []
    ep_returns = []
    action_counter = Counter()
    action_unique_set = set()
    nonzero_reward_steps = 0
    total_steps = 0

    first_obs_shape = None
    first_obs_dtype = None
    first_action_shape = None
    first_action_dtype = None

    episode_count = 0
    for ep in dataset.iterate_episodes():
        if max_episodes > 0 and episode_count >= max_episodes:
            break

        obs = _to_array_obs(ep.observations)
        actions = np.asarray(ep.actions)
        rewards = np.asarray(ep.rewards)

        if first_obs_shape is None:
            first_obs_shape = tuple(obs.shape)
            first_obs_dtype = str(obs.dtype)
        if first_action_shape is None:
            first_action_shape = tuple(actions.shape)
            first_action_dtype = str(actions.dtype)

        ep_len = int(min(len(actions), len(rewards)))
        if ep_len == 0:
            continue

        actions = actions[:ep_len]
        rewards = rewards[:ep_len]

        ep_lens.append(ep_len)
        ep_returns.append(float(np.sum(rewards)))

        total_steps += ep_len
        nonzero_reward_steps += int(np.sum(np.abs(rewards) > 1e-8))

        if actions.ndim == 1:
            acts_int = actions.astype(np.int64)
            action_unique_set.update(acts_int.tolist())
            action_counter.update(acts_int.tolist())
        else:
            # 连续动作时用字符串 key 聚合（Atari 通常不会走到这里）
            for row in actions:
                key = tuple(np.asarray(row).round(4).tolist())
                action_counter[key] += 1

        episode_count += 1

    if episode_count == 0:
        return {"dataset": name, "status": "empty"}

    ep_lens_arr = np.asarray(ep_lens, dtype=np.float64)
    ep_returns_arr = np.asarray(ep_returns, dtype=np.float64)

    # top-5 动作及频率
    top_actions = action_counter.most_common(5)
    top_actions_text = "; ".join([f"{k}:{v}" for k, v in top_actions])

    out = {
        "dataset": name,
        "status": "ok",
        "episodes_scanned": int(episode_count),
        "steps_total": int(total_steps),
        "ep_len_mean": float(np.mean(ep_lens_arr)),
        "ep_len_std": float(np.std(ep_lens_arr)),
        "ep_len_min": int(np.min(ep_lens_arr)),
        "ep_len_max": int(np.max(ep_lens_arr)),
        "return_mean": float(np.mean(ep_returns_arr)),
        "return_std": float(np.std(ep_returns_arr)),
        "return_min": float(np.min(ep_returns_arr)),
        "return_max": float(np.max(ep_returns_arr)),
        "reward_nonzero_ratio": float(nonzero_reward_steps / max(total_steps, 1)),
        "obs_shape_first_episode": str(first_obs_shape),
        "obs_dtype_first_episode": first_obs_dtype,
        "action_shape_first_episode": str(first_action_shape),
        "action_dtype_first_episode": first_action_dtype,
        "action_unique_count": int(len(action_unique_set)) if len(action_unique_set) > 0 else int(len(action_counter)),
        "top5_actions": top_actions_text,
    }
    return out


def print_dataset_details(row: dict):
    print("\n" + "#" * 90)
    print(f"数据集: {row['dataset']}")
    print("#" * 90)
    print(f"状态: {row['status']}")
    if row["status"] != "ok":
        return
    print(f"扫描 episodes: {row['episodes_scanned']}")
    print(f"总步数: {row['steps_total']}")
    print(f"每回合步数: mean={row['ep_len_mean']:.2f}, std={row['ep_len_std']:.2f}, min={row['ep_len_min']}, max={row['ep_len_max']}")
    print(f"每回合回报: mean={row['return_mean']:.2f}, std={row['return_std']:.2f}, min={row['return_min']:.2f}, max={row['return_max']:.2f}")
    print(f"奖励稀疏度(非零奖励步占比): {row['reward_nonzero_ratio']:.6f}")
    print(f"观测信息(首条): shape={row['obs_shape_first_episode']}, dtype={row['obs_dtype_first_episode']}")
    print(f"动作信息(首条): shape={row['action_shape_first_episode']}, dtype={row['action_dtype_first_episode']}")
    print(f"动作唯一值个数: {row['action_unique_count']}")
    print(f"Top-5 动作频次: {row['top5_actions']}")


def choose_recommendation(df: pd.DataFrame):
    if len(df) == 0:
        return
    ok_df = df[df["status"] == "ok"].copy()
    if len(ok_df) == 0:
        return

    print("\n" + "=" * 90)
    print("数据集可用性建议")
    print("=" * 90)

    # 简单评分：episodes 多、总步数多、奖励非零占比更高更好
    eps_norm = ok_df["episodes_scanned"] / ok_df["episodes_scanned"].max()
    step_norm = ok_df["steps_total"] / ok_df["steps_total"].max()
    rew_norm = ok_df["reward_nonzero_ratio"] / max(ok_df["reward_nonzero_ratio"].max(), 1e-8)
    score = 0.45 * eps_norm + 0.35 * step_norm + 0.20 * rew_norm
    ok_df["recommend_score"] = score

    show_cols = [
        "dataset",
        "episodes_scanned",
        "steps_total",
        "reward_nonzero_ratio",
        "return_mean",
        "return_std",
        "recommend_score",
    ]
    print(ok_df.sort_values("recommend_score", ascending=False)[show_cols].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="检查 Atari Minari 数据集信息")
    parser.add_argument(
        "--datasets",
        type=str,
        default=",".join(DEFAULT_DATASETS),
        help="逗号分隔的数据集列表",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="每个数据集最多扫描多少个 episodes（0 表示全量）",
    )
    parser.add_argument(
        "--save-csv",
        type=str,
        default="",
        help="可选，保存汇总 CSV 路径",
    )
    args = parser.parse_args()

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    rows = []
    for ds in datasets:
        row = inspect_dataset(ds, max_episodes=args.max_episodes)
        rows.append(row)
        print_dataset_details(row)

    df = pd.DataFrame(rows)
    choose_recommendation(df)

    if args.save_csv:
        out_path = Path(args.save_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"\n已保存 CSV: {out_path}")


if __name__ == "__main__":
    main()
