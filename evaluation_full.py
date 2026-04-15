"""
离线强化学习算法综合评估系统 - 完整版
支持 Atari, MuJoCo 两大环境类型的算法性能对比

使用方法:
    python evaluation_full.py

数据集配置:
- Atari (4): battlezone, bowling, breakout, pong (expert-v0)
- MuJoCo (9): halfcheetah/hopper/walker2d (expert/medium/simple-v0)

注意: 
- Atari 使用离散动作空间算法 (DiscreteBCQ, DiscreteCQL, DecisionTransformer)
- MuJoCo 使用连续动作空间算法 (BCQ, CQL, IQL, DecisionTransformer)
"""

import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import seaborn as sns
import minari
import time
import pandas as pd
import warnings
import json
from collections import defaultdict
from pathlib import Path
from scipy.stats import entropy
import statistics
from sklearn.neighbors import KernelDensity
from discrete_decision_transformer import DiscreteDecisionTransformer

warnings.filterwarnings("ignore")

try:
    from d3rlpy.dataset import MDPDataset
    from d3rlpy.algos import BCQ, CQL, IQL, DecisionTransformer
    from d3rlpy.algos import DiscreteBCQ, DiscreteCQL
    from d3rlpy.algos.qlearning.bcq import BCQConfig, DiscreteBCQConfig
    from d3rlpy.algos.qlearning.cql import CQLConfig, DiscreteCQLConfig
    from d3rlpy.algos.qlearning.iql import IQLConfig
    from d3rlpy.algos import DecisionTransformerConfig
    from d3rlpy.preprocessing import ClipRewardScaler
    D3RLPY_AVAILABLE = True
    CLIP_REWARD_SCALER_AVAILABLE = True
except ImportError as e:
    D3RLPY_AVAILABLE = False
    CLIP_REWARD_SCALER_AVAILABLE = False
    print(f"警告: d3rlpy导入失败: {e}")

try:
    import warnings as _warnings
    _warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
    import ale_py
    import gymnasium as gym
    gym.register_envs(ale_py)
    ALE_AVAILABLE = True
except ImportError:
    ALE_AVAILABLE = False
    print("警告: ale_py未安装，Atari环境将不可用")

plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (12, 6)
sns.set_style("whitegrid")

RESULTS_DIR = Path("./evaluation_results_full")
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
TABLES_DIR = RESULTS_DIR / "tables"
TABLES_DIR.mkdir(exist_ok=True)

# ==================== 完整训练配置 ====================
class Config:
    N_TRAIN_STEPS = 10000
    N_STEPS_PER_EPOCH = 500
    NUM_SEEDS = 3
    NUM_EVAL_EPISODES = 10
    EVAL_EPOCH_INTERVAL = 2
    SAVE_PER_SEED_RESULTS = False
    EVAL_SEED_BASE = 202604
    DISCRETE_EVAL_EPSILON = 0.03
    ATARI_NOOP_MAX = 30
    
    DATASETS = {
        "mujoco": {
            "games": ["halfcheetah", "hopper", "walker2d"],
            "suffixes": ["expert-v0", "medium-v0", "simple-v0"],
            "env_type": "continuous",
        },
        "atari": {
            "games": ["battlezone", "bowling", "breakout", "pong"],
            "suffix": "expert-v0",
            "env_type": "discrete",
        },
    }
    
    CONTINUOUS_ALGOS = ["DecisionTransformer", "BCQ", "CQL", "IQL"]
    DISCRETE_ALGOS = ["DecisionTransformer", "BCQ", "CQL"]
    
    REF_SCORES = {
        "halfcheetah": {"random": -280.0, "expert": 12135.0},
        "hopper": {"random": -20.0, "expert": 3234.3},
        "walker2d": {"random": -1.6, "expert": 4592.3},
        "battlezone": {"random": 0.0, "expert": 5000.0},
        "bowling": {"random": 0.0, "expert": 200.0},
        "breakout": {"random": 1.7, "expert": 50.0},
        "pong": {"random": -20.7, "expert": 20.0},
    }
    
    DT_TARGET_RETURNS = {
        "halfcheetah/expert-v0": 12135.0,
        "halfcheetah/medium-v0": 8000.0,
        "halfcheetah/simple-v0": 4000.0,
        "hopper/expert-v0": 3234.3,
        "hopper/medium-v0": 2500.0,
        "hopper/simple-v0": 1500.0,
        "walker2d/expert-v0": 4592.3,
        "walker2d/medium-v0": 3500.0,
        "walker2d/simple-v0": 2000.0,
        "battlezone/expert-v0": 5000.0,
        "bowling/expert-v0": 200.0,
        "breakout/expert-v0": 50.0,
        "pong/expert-v0": 20.0,
    }
    
    MAX_ATARI_EPISODES = 10
    ATARI_TARGET_DIM = 256
    ENABLE_DEBUG_LOG = False


def preprocess_atari_obs(obs):
    """预处理 Atari 观测，兼容单步与序列输入。"""
    obs = np.asarray(obs)
    if Config.ENABLE_DEBUG_LOG:
        print(f"    [DEBUG] 原始 obs shape: {obs.shape}, dtype: {obs.dtype}")

    if obs.ndim == 4:
        if obs.shape[-1] in (1, 3, 4):
            obs = np.mean(obs, axis=-1)
        elif obs.shape[1] in (1, 3, 4):
            obs = np.mean(obs, axis=1)
        obs = obs.reshape(obs.shape[0], -1)
        if obs.shape[1] > Config.ATARI_TARGET_DIM:
            idx = np.linspace(0, obs.shape[1] - 1, Config.ATARI_TARGET_DIM, dtype=int)
            obs = obs[:, idx]
        if Config.ENABLE_DEBUG_LOG:
            print(f"    [DEBUG] 展平后 obs shape: {obs.shape}")
        return obs.astype(np.float32)

    if obs.ndim == 3:
        if obs.shape[-1] in (1, 3, 4):
            obs = np.mean(obs, axis=-1)
        elif obs.shape[0] in (1, 3, 4):
            obs = np.mean(obs, axis=0)
        obs = obs.reshape(-1)
    elif obs.ndim == 2:
        obs = obs.reshape(-1)
    elif obs.ndim == 1:
        obs = obs.reshape(-1)
    else:
        obs = np.array([obs.item()], dtype=np.float32)

    obs = obs.astype(np.float32)
    if Config.ENABLE_DEBUG_LOG:
        print(f"    [DEBUG] 展平后 obs shape: {obs.shape}")

    if obs.shape[0] > Config.ATARI_TARGET_DIM:
        idx = np.linspace(0, obs.shape[0] - 1, Config.ATARI_TARGET_DIM, dtype=int)
        obs = obs[idx]
        if Config.ENABLE_DEBUG_LOG:
            print(f"    [DEBUG] 降采样后 obs shape: {obs.shape}")

    return obs


class ScoreNormalizer:
    @classmethod
    def normalize(cls, raw_score, game):
        ref = Config.REF_SCORES.get(game, {"random": -280, "expert": 12000})
        normalized = 100.0 * (raw_score - ref["random"]) / (ref["expert"] - ref["random"])
        return np.clip(normalized, 0.0, 100.0)


def load_minari_dataset(dataset_name, max_episodes=None):
    print(f"\n加载数据集: {dataset_name}")
    
    is_atari = dataset_name.startswith("atari/")
    max_eps = Config.MAX_ATARI_EPISODES if is_atari else max_episodes
    
    try:
        dataset = minari.load_dataset(dataset_name)
    except Exception as e:
        print(f"加载数据集失败: {e}")
        return None
    
    ep_iterator = dataset.iterate_episodes()
    try:
        first_ep = next(ep_iterator)
    except StopIteration:
        print("数据集为空，无法训练")
        return None
    first_acts = np.array(first_ep.actions)
    is_continuous = first_acts.ndim > 1 or first_acts.max() >= 100
    
    obs_list, act_list, rew_list, term_list, ep_returns = [], [], [], [], []
    ep_cnt = 0
    
    for ep in dataset.iterate_episodes():
        if max_eps and ep_cnt >= max_eps:
            break
        
        obs, acts, rewards = ep.observations, ep.actions, ep.rewards
        
        if isinstance(obs, dict):
            obs = obs.get('state') or obs.get('observation') or (list(obs.values())[0] if obs else None)
        if obs is None:
            continue
        
        obs = np.asarray(obs)
        acts = np.asarray(acts)
        rewards = np.asarray(rewards)
        
        if is_atari:
            obs = preprocess_atari_obs(obs)
        
        if obs.ndim == 0:
            obs = np.array([[obs.item()]], dtype=np.float32)
        elif obs.ndim == 1:
            if is_atari:
                obs = obs.reshape(1, -1).astype(np.float32)
            else:
                obs = obs.reshape(-1, 1).astype(np.float32)
        elif obs.ndim >= 3:
            obs = obs.reshape(obs.shape[0], -1).astype(np.float32)
        
        if is_continuous:
            if acts.ndim == 1:
                acts = acts.reshape(-1, 1)
            acts = acts.reshape(acts.shape[0], -1).astype(np.float32)
        else:
            if acts.ndim > 1:
                acts = acts.flatten()
            acts = acts.astype(np.int32)
        
        min_len = min(len(obs), len(acts), len(rewards))
        obs, acts, rewards = obs[:min_len], acts[:min_len], rewards[:min_len]
        
        terminals = np.zeros(len(acts), dtype=bool)
        terminals[-1] = True
        
        obs_list.append(obs.astype(np.float32))
        act_list.append(acts)
        rew_list.append(rewards.astype(np.float32))
        term_list.append(terminals)
        ep_returns.append(np.sum(rewards))
        ep_cnt += 1
        
        if ep_cnt % 10 == 0:
            print(f"  已处理 {ep_cnt} 个episodes...")
    
    obs_concat = np.concatenate(obs_list, axis=0).astype(np.float32)
    act_concat = np.concatenate(act_list, axis=0).astype(np.float32) if is_continuous else np.concatenate(act_list, axis=0).astype(np.int32)
    rew_concat = np.concatenate(rew_list, axis=0).astype(np.float32)
    term_concat = np.concatenate(term_list, axis=0).astype(bool)
    
    if obs_concat.ndim == 1:
        obs_concat = obs_concat.reshape(-1, 1)
    
    print(f"  样本数: {len(obs_concat)}, Episodes: {ep_cnt}")
    print(f"  回报: mean={np.mean(ep_returns):.2f}, std={np.std(ep_returns):.2f}")
    print(f"  观测维度: {obs_concat.shape[1] if obs_concat.ndim > 1 else 1}")
    if is_atari and ep_cnt < 30:
        print("  [警告] Atari 可用 episode 较少，结果方差会偏大，部分算法可能出现退化。")
    
    return {
        "obs": obs_concat, "act": act_concat, "rew": rew_concat,
        "term": term_concat, "ep_returns": ep_returns, "is_continuous": is_continuous
    }


def create_mdp_dataset(data):
    return MDPDataset(
        observations=data["obs"],
        actions=data["act"],
        rewards=data["rew"],
        terminals=data["term"]
    )


class MetricsCollector:
    def __init__(self, algo_name, dataset_name, env_type):
        self.algo_name = algo_name
        self.dataset_name = dataset_name
        self.env_type = env_type
        self.epoch_returns = []
        self.epoch_steps = []
        self.final_returns = []
        self.final_normalized = []
        self.actions_history = []
        self.train_time = 0
        self.episode_lengths = []
        self.internal_metrics = defaultdict(list)
        self.q_values_history = []
        self.loss_history = []
        self.ood_actions = []
        self.policy_entropies = []
        self.all_seed_raw_returns = []
    
    def add_epoch(self, epoch, steps, ret):
        self.epoch_returns.append(ret)
        self.epoch_steps.append(steps)
    
    def add_eval(self, raw, norm, actions, length):
        self.final_returns.append(raw)
        self.final_normalized.append(norm)
        if actions is not None:
            self.actions_history.extend(actions)
        self.episode_lengths.append(length)
    
    def add_internal(self, name, value):
        self.internal_metrics[name].append(value)
    
    def add_q_value(self, q_val):
        self.q_values_history.append(q_val)
    
    def add_loss(self, loss_val):
        self.loss_history.append(loss_val)
    
    def add_ood_ratio(self, ratio):
        self.ood_actions.append(ratio)
    
    def add_policy_entropy(self, entropy_val):
        self.policy_entropies.append(entropy_val)
    
    def add_seed_returns(self, raw_returns):
        self.all_seed_raw_returns.extend(raw_returns)
    
    def summary(self):
        if not self.final_returns:
            return {}
        norm = np.array(self.final_normalized)
        raw = np.array(self.final_returns)
        return {
            "IQM": compute_iqm(norm),
            "Mean": np.mean(norm),
            "Median": np.median(norm),
            "Std": np.std(norm),
            "Min": np.min(norm),
            "Max": np.max(norm),
            "P25": np.percentile(norm, 25),
            "P75": np.percentile(norm, 75),
            "Raw_Mean": np.mean(raw),
            "Raw_Std": np.std(raw),
            "TrainTime": self.train_time,
        }
    
    def dynamics(self):
        if not self.epoch_returns:
            return {}
        rets = np.array(self.epoch_returns)
        steps = np.array(self.epoch_steps)
        
        best_return = np.max(rets)
        threshold = 0.9 * best_return
        convergence_step = None
        for i, ret in enumerate(rets):
            if ret >= threshold:
                convergence_step = steps[i]
                break
        
        final_10_pct = rets[-max(1, len(rets)//10):] if len(rets) > 0 else [0]
        denom = max(abs(best_return), 1e-6)
        final_vs_best = np.mean(final_10_pct) / denom
        
        return {
            "best": np.max(rets),
            "final": rets[-1] if len(rets) > 0 else 0,
            "variance": np.var(rets),
            "std": np.std(rets),
            "convergence_step": convergence_step if convergence_step is not None else steps[-1],
            "final_vs_best_ratio": final_vs_best,
            "learning_steps": steps.tolist(),
            "returns": rets.tolist(),
        }
    
    def internal(self):
        metrics = {}
        
        metrics["mean_episode_len"] = np.mean(self.episode_lengths) if self.episode_lengths else 0
        
        if len(self.actions_history) > 0:
            try:
                arr = np.array(self.actions_history)
                if len(arr.shape) > 1:
                    hist, _ = np.histogramdd(arr[:, :min(5, arr.shape[1])], bins=5)
                    hist = hist.flatten()
                    hist = hist[hist > 0] / hist.sum()
                    metrics["action_entropy"] = entropy(hist) if len(hist) > 1 else 0.0
                    if len(arr) > 1:
                        diffs = np.diff(arr, axis=0)
                        metrics["action_smoothness"] = np.mean(np.sqrt(np.sum(diffs**2, axis=1)))
                else:
                    unique, counts = np.unique(arr, return_counts=True)
                    probs = counts / counts.sum()
                    metrics["action_entropy"] = entropy(probs) if len(unique) > 1 else 0.0
                    metrics["action_smoothness"] = np.mean(np.abs(np.diff(arr))) if len(arr) > 1 else 0.0
            except:
                metrics["action_entropy"] = 0.0
                metrics["action_smoothness"] = 0.0
        
        metrics["mean_ood_ratio"] = np.mean(self.ood_actions) if self.ood_actions else 0.0
        metrics["mean_policy_entropy"] = np.mean(self.policy_entropies) if self.policy_entropies else 0.0
        
        if len(self.q_values_history) > 0:
            metrics["mean_q_value"] = np.mean(self.q_values_history)
            metrics["max_q_value"] = np.max(self.q_values_history)
            metrics["q_value_std"] = np.std(self.q_values_history) if len(self.q_values_history) > 1 else 0.0
        
        if len(self.loss_history) > 0:
            metrics["final_loss"] = self.loss_history[-1] if self.loss_history else 0.0
            metrics["loss_decrease"] = (self.loss_history[0] - self.loss_history[-1]) if len(self.loss_history) > 1 else 0.0
        
        for k, v in self.internal_metrics.items():
            if v:
                metrics[k] = np.mean(v)
        
        return metrics


def compute_iqm(scores):
    if len(scores) == 0:
        return 0.0
    sorted_scores = sorted(scores.tolist() if hasattr(scores, 'tolist') else list(scores))
    n = len(sorted_scores)
    start = int(np.ceil(0.25 * n))
    end = int(np.floor(0.75 * n))
    if end <= start:
        return statistics.mean(sorted_scores)
    return statistics.mean(sorted_scores[start:end])


def make_env(env_type, game_name):
    try:
        if env_type == "discrete":
            if ALE_AVAILABLE:
                atari_env_map = {
                    'battlezone': 'BattleZone',
                    'bowling': 'Bowling',
                    'breakout': 'Breakout',
                    'pong': 'Pong',
                }
                env_name = atari_env_map.get(game_name.lower(), game_name.title())
                candidates = [
                    f"{env_name}NoFrameskip-v4",
                    f"ALE/{env_name}-v5",
                    f"ALE/{env_name}-v4",
                ]
                for env_id in candidates:
                    try:
                        return gym.make(env_id)
                    except Exception:
                        continue
                print(f"创建 Atari 环境失败，尝试过: {candidates}")
            return None
        elif env_type == "continuous":
            env_map = {
                'halfcheetah': 'HalfCheetah',
                'hopper': 'Hopper',
                'walker2d': 'Walker2d',
            }
            correct_name = env_map.get(game_name.lower(), game_name.title())
            return gym.make(f"{correct_name}-v4")
    except Exception as e:
        print(f"创建环境失败: {e}")
        return None


def _js_divergence(p, q, eps=1e-8):
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= np.sum(p)
    q /= np.sum(q)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def compute_ood_ratio(actions, dataset_actions, threshold=2.5):
    """计算动作分布偏移分数（基于 JS divergence，值越大偏移越强）。"""
    if len(dataset_actions) == 0 or len(actions) == 0:
        return 0.0
    try:
        dataset_arr = np.asarray(dataset_actions)
        action_arr = np.asarray(actions)

        is_discrete = np.issubdtype(dataset_arr.dtype, np.integer)
        if is_discrete:
            d = dataset_arr.reshape(-1).astype(np.int64)
            a = action_arr.reshape(-1).astype(np.int64)
            support = np.union1d(np.unique(d), np.unique(a))
            if len(support) == 0:
                return 0.0
            d_counts = np.array([(d == x).sum() for x in support], dtype=np.float64)
            a_counts = np.array([(a == x).sum() for x in support], dtype=np.float64)
            return max(_js_divergence(a_counts, d_counts), 1e-6)

        d = dataset_arr[: min(5000, len(dataset_arr))]
        a = action_arr
        if d.ndim == 1:
            d = d.reshape(-1, 1)
        if a.ndim == 1:
            a = a.reshape(-1, 1)

        feat_dim = min(d.shape[1], a.shape[1], 6)
        js_scores = []
        for i in range(feat_dim):
            d_i = d[:, i]
            a_i = a[:, i]
            lo = float(min(np.min(d_i), np.min(a_i)))
            hi = float(max(np.max(d_i), np.max(a_i)))
            if np.isclose(lo, hi):
                continue
            bins = np.linspace(lo, hi, 31)
            d_hist, _ = np.histogram(d_i, bins=bins)
            a_hist, _ = np.histogram(a_i, bins=bins)
            js_scores.append(_js_divergence(a_hist, d_hist))

        if not js_scores:
            return 0.0
        return max(float(np.mean(js_scores)), 1e-6)
    except Exception:
        return 0.0


def compute_policy_entropy(actions):
    """计算策略熵"""
    if len(actions) == 0:
        return 0.0
    try:
        arr = np.array(actions)
        if arr.ndim > 1:
            hist, _ = np.histogramdd(arr[:, :min(5, arr.shape[1])], bins=5)
        else:
            hist, _ = np.histogram(arr, bins=5)
        hist = hist.flatten()
        hist = hist[hist > 0] / hist.sum()
        return entropy(hist) if len(hist) > 1 else 0.0
    except:
        return 0.0


def train_algo(algo_name, mdp_dataset, env_type, game_name, n_steps, n_per_epoch, device, target_return=None, dataset_actions=None):
    print(f"\n训练 {algo_name}...")
    
    collector = MetricsCollector(algo_name, game_name, env_type)

    if env_type == "discrete" and algo_name == "DecisionTransformer":
        try:
            if not isinstance(dataset_actions, dict):
                raise ValueError("离散 DT 训练需要包含 obs/act 的原始数据字典")
            if "obs" not in dataset_actions or "act" not in dataset_actions:
                raise ValueError("离散 DT 训练数据缺少 obs 或 act 字段")

            state_dim = int(dataset_actions["obs"].shape[1])
            if len(dataset_actions["act"]) == 0:
                raise ValueError("离散 DT 训练动作数据为空")
            action_size = int(np.max(dataset_actions["act"])) + 1
            algo = DiscreteDecisionTransformer(
                state_dim=state_dim,
                action_size=action_size,
                device=device,
                context_len=20,
                hidden_size=128,
                n_heads=4,
                n_layers=2,
                lr=3e-4,
                batch_size=64,
            )
        except Exception as e:
            print(f"离散 DT 初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return None, collector

        start = time.time()
        last_eval_epoch = -1

        def callback_dt(algo_obj, epoch, total_step):
            nonlocal last_eval_epoch
            if epoch > 0 and epoch % Config.EVAL_EPOCH_INTERVAL == 0 and epoch != last_eval_epoch:
                last_eval_epoch = epoch
                env = None
                try:
                    env = make_env(env_type, game_name)
                    if env is None:
                        return
                    rets = []
                    for _ in range(3):
                        obs, _ = env.reset()
                        obs = preprocess_atari_obs(obs)
                        ret = 0
                        done = truncated = False
                        steps = 0
                        stateful = algo_obj.as_stateful_wrapper(
                            target_return=target_return if target_return is not None else 1000.0
                        )
                        stateful.reset()
                        reward = 0.0
                        while not (done or truncated) and steps < 2000:
                            action = int(stateful.predict(obs, reward))
                            obs, reward, done, truncated, _ = env.step(action)
                            obs = preprocess_atari_obs(obs)
                            ret += reward
                            steps += 1
                        rets.append(ret)
                    collector.add_epoch(epoch, total_step, np.mean(rets))
                    print(f"  Epoch {epoch}: {np.mean(rets):.2f}")
                except Exception as e:
                    print(f"  评估出错 (Epoch {epoch}): {e}")
                finally:
                    if env is not None:
                        try:
                            env.close()
                        except Exception:
                            pass

            if hasattr(algo_obj, "loss_history") and algo_obj.loss_history:
                collector.add_loss(algo_obj.loss_history[-1])

        try:
            if dataset_actions is None:
                raise ValueError("离散 DT 训练需要原始数据字典")
            algo.fit_from_dataset(dataset_actions, n_steps=n_steps, n_steps_per_epoch=n_per_epoch, callback=callback_dt)
        except Exception as e:
            print(f"训练出错: {e}")

        collector.train_time = time.time() - start
        return algo, collector
    
    if not D3RLPY_AVAILABLE:
        return None, collector
    
    if env_type == "continuous":
        configs = {
            "BCQ": BCQConfig(batch_size=256),
            "CQL": CQLConfig(batch_size=256),
            "IQL": IQLConfig(batch_size=256),
            "DecisionTransformer": DecisionTransformerConfig(batch_size=64),
        }
        algo_map = {
            "BCQ": BCQ,
            "CQL": CQL,
            "IQL": IQL,
            "DecisionTransformer": DecisionTransformer,
        }
    else:
        discrete_common_kwargs = {
            "batch_size": 256,
            "learning_rate": 1e-4,
        }
        if CLIP_REWARD_SCALER_AVAILABLE:
            discrete_common_kwargs["reward_scaler"] = ClipRewardScaler(-1.0, 1.0)

        configs = {
            "BCQ": DiscreteBCQConfig(**discrete_common_kwargs),
            "CQL": DiscreteCQLConfig(alpha=0.1, **discrete_common_kwargs),
            "DecisionTransformer": DecisionTransformerConfig(batch_size=64),
        }
        algo_map = {
            "BCQ": DiscreteBCQ,
            "CQL": DiscreteCQL,
            "DecisionTransformer": DecisionTransformer,
        }
    
    config = configs.get(algo_name)
    algo_cls = algo_map.get(algo_name)
    
    if config is None or algo_cls is None:
        raise ValueError(f"未知算法: {algo_name}")
    
    try:
        if algo_name == "DecisionTransformer":
            try:
                algo = algo_cls(config=config, device=device, enable_ddp=False)
            except TypeError:
                try:
                    algo = algo_cls(config, device, False)
                except TypeError:
                    algo = algo_cls(config=config)
        else:
            algo = algo_cls(config=config, device=device, enable_ddp=False)
        algo.build_with_dataset(mdp_dataset)
    except Exception as e:
        print(f"算法初始化失败: {e}")
        return None, collector
    
    start = time.time()
    last_eval_epoch = -1
    
    def callback(algo, epoch, total_step):
        nonlocal last_eval_epoch
        if epoch > 0 and epoch % Config.EVAL_EPOCH_INTERVAL == 0 and epoch != last_eval_epoch:
            last_eval_epoch = epoch
            env = None
            try:
                env = make_env(env_type, game_name)
                if env is None:
                    return
                rets = []
                for _ in range(3):
                    obs, _ = env.reset()
                    if env_type == "discrete":
                        obs = preprocess_atari_obs(obs)
                    ret = 0
                    done = truncated = False
                    max_steps = 500 if env_type == "continuous" else 2000
                    steps = 0
                    stateful = None
                    reward = 0.0
                    if algo_name == "DecisionTransformer":
                        stateful = algo.as_stateful_wrapper(
                            target_return=target_return if target_return is not None else 1000.0
                        )
                        stateful.reset()
                    while not (done or truncated) and steps < max_steps:
                        if algo_name == "DecisionTransformer":
                            action = stateful.predict(obs, reward)
                            if env_type == "discrete":
                                action = int(np.asarray(action).reshape(-1)[0])
                            else:
                                action = np.asarray(action, dtype=np.float32).reshape(-1)
                            obs, r, done, truncated, _ = env.step(action)
                            reward = r
                        else:
                            action = algo.predict(obs.reshape(1, -1))[0]
                            if env_type == "discrete":
                                action = int(np.asarray(action).reshape(-1)[0])
                            obs, r, done, truncated, _ = env.step(action)
                        if env_type == "discrete":
                            obs = preprocess_atari_obs(obs)
                        ret += r
                        steps += 1
                    rets.append(ret)
                collector.add_epoch(epoch, total_step, np.mean(rets))
                print(f"  Epoch {epoch}: {np.mean(rets):.2f}")

                if hasattr(algo, 'impl') and algo.impl is not None:
                    if hasattr(algo.impl, 'q_function') and algo_name in ["BCQ", "CQL", "IQL"]:
                        try:
                            with torch.no_grad():
                                dummy_obs = torch.randn(1, mdp_dataset.get_observation_shape()[0])
                                q_val = algo.impl.q_function(dummy_obs)[0].item()
                                collector.add_q_value(q_val)
                        except Exception:
                            pass

                    if hasattr(algo, 'loss_history') and len(algo.loss_history) > 0:
                        collector.add_loss(algo.loss_history[-1])
            except Exception as e:
                print(f"  评估出错 (Epoch {epoch}): {e}")
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
    
    try:
        algo.fit(mdp_dataset, n_steps=n_steps, n_steps_per_epoch=n_per_epoch,
                 show_progress=True, callback=callback)
    except Exception as e:
        print(f"训练出错: {e}")
    
    collector.train_time = time.time() - start
    return algo, collector


def evaluate_algo(algo, algo_name, env_type, game_name, num_episodes, target_return=None, dataset_actions=None):
    env = make_env(env_type, game_name)
    if env is None:
        return [], [], [], []
    
    raw, norm, actions, lengths = [], [], [], []
    
    print(f"评估 {algo_name}...")
    
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=Config.EVAL_SEED_BASE + ep)
        if env_type == "discrete" and Config.ATARI_NOOP_MAX > 0:
            noop_steps = np.random.randint(0, Config.ATARI_NOOP_MAX + 1)
            for _ in range(noop_steps):
                obs, _, done0, trunc0, _ = env.step(0)
                if done0 or trunc0:
                    obs, _ = env.reset(seed=Config.EVAL_SEED_BASE + ep + 1000)
                    break
        
        if env_type == "discrete":
            obs = preprocess_atari_obs(obs)
        
        ret = 0
        done = truncated = False
        ep_actions = []
        steps = 0
        max_steps = 500 if env_type == "continuous" else 2000
        
        if algo_name == "DecisionTransformer":
            stateful = algo.as_stateful_wrapper(target_return=target_return if target_return is not None else 1000.0)
            stateful.reset()
            reward = 0.0
            while not (done or truncated) and steps < max_steps:
                action = stateful.predict(obs, reward)
                if env_type == "discrete":
                    action = int(np.asarray(action).reshape(-1)[0])
                    if np.random.rand() < Config.DISCRETE_EVAL_EPSILON:
                        action = int(env.action_space.sample())
                ep_actions.append(action)
                obs, reward, done, truncated, _ = env.step(action)
                if env_type == "discrete":
                    obs = preprocess_atari_obs(obs)
                ret += reward
                steps += 1
        else:
            while not (done or truncated) and steps < max_steps:
                action = algo.predict(obs.reshape(1, -1))[0]
                if env_type == "discrete":
                    action = int(np.asarray(action).reshape(-1)[0])
                    if np.random.rand() < Config.DISCRETE_EVAL_EPSILON:
                        action = int(env.action_space.sample())
                ep_actions.append(action)
                obs, r, done, truncated, _ = env.step(action)
                if env_type == "discrete":
                    obs = preprocess_atari_obs(obs)
                ret += r
                steps += 1
        
        raw.append(ret)
        norm.append(ScoreNormalizer.normalize(ret, game_name))
        actions.extend(ep_actions)
        lengths.append(steps)
        
        use_ood = isinstance(dataset_actions, np.ndarray)
        ood_ratio = compute_ood_ratio(ep_actions, dataset_actions) if use_ood else 0.0
        policy_ent = compute_policy_entropy(ep_actions)
        
        print(f"  Episode {ep+1}: raw={ret:.2f}, norm={norm[-1]:.2f}, ood={ood_ratio:.3f}, entropy={policy_ent:.3f}")
    
    env.close()
    return raw, norm, actions, lengths


def run_dataset(dataset_name, env_type, game_name, n_steps, n_per_epoch, num_seeds):
    print(f"\n{'#'*80}")
    print(f"# 数据集: {dataset_name}")
    print(f"{'#'*80}")
    
    data = load_minari_dataset(dataset_name)
    if data is None:
        return {}
    
    mdp_dataset = create_mdp_dataset(data)
    device = 0 if torch.cuda.is_available() else -1
    algos = Config.CONTINUOUS_ALGOS if env_type == "continuous" else Config.DISCRETE_ALGOS
    
    key_for_target = f"{game_name}/{dataset_name.split('/')[-1]}"
    target_return = Config.DT_TARGET_RETURNS.get(key_for_target)
    print(f"  target_return: {target_return}")
    
    ood_dataset_actions = data["act"]
    trainer_payload = data if env_type == "discrete" else ood_dataset_actions
    
    results = {}
    
    for algo_name in algos:
        all_seed_returns = []
        all_seed_norm = []
        all_seed_summaries = []
        all_seed_dynamics = []
        all_seed_internal = []
        all_seed_times = []
        per_seed_records = []
        
        for seed in range(num_seeds):
            np.random.seed(seed)
            torch.manual_seed(seed)
            
            collector = MetricsCollector(algo_name, dataset_name, env_type)
            
            try:
                algo, collector = train_algo(
                    algo_name, mdp_dataset, env_type, game_name,
                    n_steps, n_per_epoch, device, target_return, trainer_payload
                )
                
                if algo is not None:
                    raw, norm, actions, lengths = evaluate_algo(
                        algo, algo_name, env_type, game_name,
                        num_episodes=Config.NUM_EVAL_EPISODES,
                        target_return=target_return,
                        dataset_actions=ood_dataset_actions
                    )
                    
                    action_cursor = 0
                    for i in range(len(raw)):
                        ep_len = int(lengths[i])
                        ep_actions = actions[action_cursor: action_cursor + ep_len]
                        action_cursor += ep_len
                        collector.add_eval(raw[i], norm[i], ep_actions, ep_len)
                    
                    collector.add_seed_returns(raw)
                    
                    ood_ratio = compute_ood_ratio(actions, ood_dataset_actions) if ood_dataset_actions is not None else 0.0
                    policy_ent = compute_policy_entropy(actions)
                    collector.add_ood_ratio(ood_ratio)
                    collector.add_policy_entropy(policy_ent)

                    seed_summary = collector.summary()
                    seed_dynamics = collector.dynamics()
                    seed_internal = collector.internal()

                    all_seed_returns.extend(raw)
                    all_seed_norm.extend(norm)
                    all_seed_summaries.append(seed_summary)
                    all_seed_dynamics.append(seed_dynamics)
                    all_seed_internal.append(seed_internal)
                    all_seed_times.append(collector.train_time)

                    if Config.SAVE_PER_SEED_RESULTS:
                        per_seed_records.append(
                            {
                                "seed": int(seed),
                                "raw_returns": [float(x) for x in raw],
                                "normalized_returns": [float(x) for x in norm],
                                "summary": seed_summary,
                                "dynamics": seed_dynamics,
                                "internal": seed_internal,
                                "train_time": float(collector.train_time),
                            }
                        )
                    
            except Exception as e:
                print(f"训练 {algo_name} seed {seed} 失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if all_seed_summaries:
            avg_summary = {
                "IQM": np.mean([s["IQM"] for s in all_seed_summaries]),
                "Std_IQM": np.std([s["IQM"] for s in all_seed_summaries]),
                "Mean": np.mean([s["Mean"] for s in all_seed_summaries]),
                "Std_Mean": np.std([s["Mean"] for s in all_seed_summaries]),
                "Median": np.mean([s["Median"] for s in all_seed_summaries]),
                "Std": np.mean([s["Std"] for s in all_seed_summaries]),
                "Raw_Mean": np.mean([s["Raw_Mean"] for s in all_seed_summaries]),
                "Raw_Std": np.mean([s["Raw_Std"] for s in all_seed_summaries]),
            }
            
            conv_steps = [d.get("convergence_step", 0) for d in all_seed_dynamics if d]
            variances = [d.get("variance", 0) for d in all_seed_dynamics if d]
            stds = [d.get("std", 0) for d in all_seed_dynamics if d]
            final_vs_best = [d.get("final_vs_best_ratio", 0) for d in all_seed_dynamics if d]
            
            results[algo_name] = {
                "returns": all_seed_returns,
                "normalized": all_seed_norm,
                "summary": avg_summary,
                "dynamics": {
                    "best": np.mean([d.get("best", 0) for d in all_seed_dynamics]),
                    "final": np.mean([d.get("final", 0) for d in all_seed_dynamics]),
                    "variance": np.mean(variances),
                    "std": np.mean(stds) if stds else 0,
                    "convergence_step": np.mean(conv_steps) if conv_steps else 0,
                    "final_vs_best_ratio": np.mean(final_vs_best),
                    "learning_curves": np.mean([d.get("returns", []) for d in all_seed_dynamics], axis=0).tolist() if all_seed_dynamics else [],
                },
                "internal": {k: np.mean([d.get(k, 0) for d in all_seed_internal]) for k in all_seed_internal[0].keys()} if all_seed_internal else {},
                "train_time": np.mean(all_seed_times),
            }

            if Config.SAVE_PER_SEED_RESULTS:
                results[algo_name]["per_seed"] = per_seed_records

    return results


def plot_performance_comparison(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    
    data = []
    labels = []
    colors = []
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        for ds in datasets:
            if algo in all_results[ds]:
                data.append(all_results[ds][algo]["summary"]["Mean"])
                labels.append(f"{ds}/{algo}")
                colors.append(color_palette[i])
    
    if not data:
        return
    
    x = np.arange(len(data))
    bars = ax.bar(x, data, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel("Normalized Score")
    ax.set_title(f"Algorithm Performance Comparison ({env_type.upper()})")
    ax.set_ylim(0, 100)
    
    for bar, val in zip(bars, data):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    
    legend_patches = [plt.Rectangle((0,0),1,1, facecolor=color_palette[i], label=algos[i]) for i in range(len(algos))]
    ax.legend(handles=legend_patches, title="Algorithm")
    
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_performance_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_performance_comparison.png")


def plot_with_std(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(16, 8))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    x = np.arange(len(datasets))
    width = 0.2
    
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        means = []
        stds = []
        for ds in datasets:
            if algo in all_results[ds]:
                means.append(all_results[ds][algo]["summary"]["Mean"])
                stds.append(all_results[ds][algo]["summary"].get("Std_Mean", 0))
            else:
                means.append(0)
                stds.append(0)
        ax.bar(x + i * width, means, width, label=algo, yerr=stds, capsize=3, color=color_palette[i])
    
    ax.set_xticks(x + width * (len(algos) - 1) / 2)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_ylabel("Normalized Score")
    ax.set_title(f"Performance with Standard Deviation ({env_type.upper()})")
    ax.set_ylim(0, 100)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_performance_with_std.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_performance_with_std.png")


def plot_convergence(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        conv_steps = []
        for ds in datasets:
            if algo in all_results[ds]:
                conv_steps.append(all_results[ds][algo]["dynamics"]["convergence_step"])
            else:
                conv_steps.append(0)
        ax.bar(np.arange(len(datasets)) + i * 0.25, conv_steps, 0.25, label=algo, color=color_palette[i])
    
    ax.set_xticks(np.arange(len(datasets)) + 0.375)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_ylabel("Steps to 90% Best Performance")
    ax.set_title(f"Convergence Speed Comparison ({env_type.upper()})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_convergence_speed.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_convergence_speed.png")


def plot_learning_curves(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        for ds in datasets:
            if algo in all_results[ds]:
                curve = all_results[ds][algo]["dynamics"]["learning_curves"]
                if curve:
                    label = f"{ds}/{algo}"
                    ax.plot(curve, label=label, color=color_palette[i], alpha=0.8)
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Return")
    ax.set_title(f"Learning Curves ({env_type.upper()})")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_learning_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_learning_curves.png")


def plot_internal_metrics(all_results, env_type, save_dir):
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    
    metrics_to_plot = ["action_entropy", "action_smoothness", "mean_ood_ratio", "mean_policy_entropy"]
    metric_titles = ["Action Entropy", "Action Smoothness", "OOD Ratio", "Policy Entropy"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    datasets = list(all_results.keys())
    x = np.arange(len(datasets))
    width = 0.2
    color_palette = sns.color_palette("Set2", len(algos))
    
    for idx, (metric, title) in enumerate(zip(metrics_to_plot, metric_titles)):
        ax = axes[idx]
        for i, algo in enumerate(algos):
            values = []
            for ds in datasets:
                if algo in all_results[ds]:
                    values.append(all_results[ds][algo]["internal"].get(metric, 0))
                else:
                    values.append(0)
            ax.bar(x + i * width, values, width, label=algo, color=color_palette[i])
        
        ax.set_xticks(x + width * (len(algos) - 1) / 2)
        ax.set_xticklabels(datasets, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(fontsize=8)
    
    plt.suptitle(f"Internal Metrics ({env_type.upper()})", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_internal_metrics.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_internal_metrics.png")


def plot_training_variance(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(14, 6))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    
    x = np.arange(len(datasets))
    width = 0.2
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        variances = []
        for ds in datasets:
            if algo in all_results[ds]:
                variances.append(all_results[ds][algo]["dynamics"]["variance"])
            else:
                variances.append(0)
        ax.bar(x + i * width, variances, width, label=algo, color=color_palette[i])
    
    ax.set_xticks(x + width * (len(algos) - 1) / 2)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_ylabel("Training Variance")
    ax.set_title(f"Training Variance Comparison ({env_type.upper()})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_training_variance.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_training_variance.png")


def plot_final_vs_best(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(14, 6))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    
    x = np.arange(len(datasets))
    width = 0.2
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        ratios = []
        for ds in datasets:
            if algo in all_results[ds]:
                ratios.append(all_results[ds][algo]["dynamics"]["final_vs_best_ratio"])
            else:
                ratios.append(0)
        ax.bar(x + i * width, ratios, width, label=algo, color=color_palette[i])
    
    ax.set_xticks(x + width * (len(algos) - 1) / 2)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_ylabel("Final/Best Performance Ratio")
    ax.set_title(f"Final vs Best Performance Ratio ({env_type.upper()})")
    ax.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Perfect')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_final_vs_best.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_final_vs_best.png")


def plot_iqm_comparison(all_results, env_type, save_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    
    datasets = list(all_results.keys())
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    
    x = np.arange(len(datasets))
    width = 0.2
    color_palette = sns.color_palette("Set2", len(algos))
    
    for i, algo in enumerate(algos):
        iqms = []
        std_iqms = []
        for ds in datasets:
            if algo in all_results[ds]:
                iqms.append(all_results[ds][algo]["summary"]["IQM"])
                std_iqms.append(all_results[ds][algo]["summary"].get("Std_IQM", 0))
            else:
                iqms.append(0)
                std_iqms.append(0)
        ax.bar(x + i * width, iqms, width, label=algo, yerr=std_iqms, capsize=3, color=color_palette[i])
    
    ax.set_xticks(x + width * (len(algos) - 1) / 2)
    ax.set_xticklabels(datasets, rotation=45, ha='right')
    ax.set_ylabel("IQM Normalized Score")
    ax.set_title(f"IQM Performance Comparison ({env_type.upper()})")
    ax.set_ylim(0, 100)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{env_type}_iqm_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: {env_type}_iqm_comparison.png")


def save_tables(all_results, env_type, save_dir):
    rows = []
    rows_iqm = []
    
    for ds, algos_results in all_results.items():
        for algo, res in algos_results.items():
            s = res["summary"]
            d = res["dynamics"]
            i = res["internal"]
            rows.append({
                "Dataset": ds,
                "Algorithm": algo,
                "Normalized Score": f"{s['Mean']:.2f}",
                "Std": f"{s.get('Std_Mean', 0):.2f}",
                "Raw Return": f"{s.get('Raw_Mean', 0):.2f}",
                "Raw Std": f"{s.get('Raw_Std', 0):.2f}",
                "IQM": f"{s['IQM']:.2f}",
                "Best Return": f"{d['best']:.2f}",
                "Final Return": f"{d['final']:.2f}",
                "Convergence Step": f"{d['convergence_step']:.0f}",
                "Final/Best Ratio": f"{d.get('final_vs_best_ratio', 0):.3f}",
                "Train Time (s)": f"{res['train_time']:.1f}",
                "Action Entropy": f"{i.get('action_entropy', 0):.4f}",
                "OOD Ratio": f"{i.get('mean_ood_ratio', 0):.4f}",
                "OOD Ratio (6dp)": f"{i.get('mean_ood_ratio', 0):.6f}",
                "Policy Entropy": f"{i.get('mean_policy_entropy', 0):.4f}",
            })
            rows_iqm.append({
                "Dataset": ds,
                "Algorithm": algo,
                "IQM": s['IQM'],
                "Std_IQM": s.get('Std_IQM', 0),
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(save_dir / f"{env_type}_full_results.csv", index=False)
    print(f"已保存: {env_type}_full_results.csv")
    
    df_iqm = pd.DataFrame(rows_iqm)
    df_iqm.to_csv(save_dir / f"{env_type}_iqm_results.csv", index=False)
    print(f"已保存: {env_type}_iqm_results.csv")
    
    return df


def save_all_results_json(all_results, save_path):
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(i) for i in obj]
        return obj
    
    with open(save_path, 'w') as f:
        json.dump(convert_to_serializable(all_results), f, indent=2)
    print(f"已保存JSON: {save_path}")


def generate_summary_report(all_results, env_type, save_dir):
    """生成汇总报告"""
    algos = list(set().union(*[set(r.keys()) for r in all_results.values()]))
    algos.sort()
    datasets = list(all_results.keys())
    
    rows = []
    for algo in algos:
        algo_data = []
        for ds in datasets:
            if algo in all_results[ds]:
                algo_data.append(all_results[ds][algo]["summary"]["IQM"])
        
        if algo_data:
            rows.append({
                "Algorithm": algo,
                "IQM_Mean_Across_Datasets": np.mean(algo_data),
                "IQM_Std": np.std(algo_data),
                "Best_Dataset": datasets[np.argmax([all_results[ds][algo]["summary"]["IQM"] if algo in all_results[ds] else 0 for ds in datasets])],
                "Worst_Dataset": datasets[np.argmin([all_results[ds][algo]["summary"]["IQM"] if algo in all_results[ds] else 100 for ds in datasets])],
            })
    
    df_summary = pd.DataFrame(rows)
    df_summary.to_csv(save_dir / f"{env_type}_summary.csv", index=False)
    print(f"已保存: {env_type}_summary.csv")
    
    return df_summary


def main():
    print("="*80)
    print("离线强化学习算法综合评估系统 - 完整版")
    print("="*80)
    print(f"训练步数: {Config.N_TRAIN_STEPS}")
    print(f"评估episode: {Config.NUM_EVAL_EPISODES}")
    print(f"随机种子: {Config.NUM_SEEDS}")
    print("="*80)
    
    if not ALE_AVAILABLE:
        print("\n警告: ale_py未安装，Atari环境将不可用，跳过Atari实验")
        print("先运行 MuJoCo 实验...\n")
        atari_cfg = None
    else:
        atari_cfg = Config.DATASETS.get("atari")
    
    all_results = {}
    dataset_count = 0
    
    if atari_cfg:
        print(f"\n{'='*40}")
        print("开始 ATARI 实验")
        print(f"{'='*40}")
        
        games = atari_cfg.get("games", [])
        suffix = atari_cfg.get("suffix", "")
        
        for game in games:
            ds_name = f"atari/{game}/{suffix}" if suffix else f"atari/{game}"
            
            results = run_dataset(
                ds_name, "discrete", game,
                Config.N_TRAIN_STEPS, Config.N_STEPS_PER_EPOCH,
                Config.NUM_SEEDS
            )
            
            if results:
                all_results[ds_name] = results
                dataset_count += 1
    
    mujoco_cfg = Config.DATASETS.get("mujoco")
    if mujoco_cfg:
        print(f"\n{'='*40}")
        print("开始 MUJOCO 实验")
        print(f"{'='*40}")
        
        games = mujoco_cfg.get("games", [])
        suffixes = mujoco_cfg.get("suffixes", [])
        
        for game in games:
            for suffix in suffixes:
                ds_name = f"mujoco/{game}/{suffix}"
                
                results = run_dataset(
                    ds_name, "continuous", game,
                    Config.N_TRAIN_STEPS, Config.N_STEPS_PER_EPOCH,
                    Config.NUM_SEEDS
                )
                
                if results:
                    all_results[ds_name] = results
                    dataset_count += 1
    
    print(f"\n共处理 {dataset_count} 个数据集")
    
    print("\n" + "="*80)
    print("生成可视化...")
    print("="*80)
    
    for env_type in ["atari", "mujoco"]:
        cfg = Config.DATASETS.get(env_type)
        if not cfg:
            continue
        env_results = {k: v for k, v in all_results.items() if k.startswith(env_type)}
        if not env_results:
            continue
        
        plot_performance_comparison(env_results, env_type, FIGURES_DIR)
        plot_with_std(env_results, env_type, FIGURES_DIR)
        plot_convergence(env_results, env_type, FIGURES_DIR)
        plot_learning_curves(env_results, env_type, FIGURES_DIR)
        plot_internal_metrics(env_results, env_type, FIGURES_DIR)
        plot_training_variance(env_results, env_type, FIGURES_DIR)
        plot_final_vs_best(env_results, env_type, FIGURES_DIR)
        plot_iqm_comparison(env_results, env_type, FIGURES_DIR)
        df = save_tables(env_results, env_type, TABLES_DIR)
        
        save_all_results_json(env_results, TABLES_DIR / f"{env_type}_results.json")
        
        generate_summary_report(env_results, env_type, TABLES_DIR)
        
        print(f"\n{env_type.upper()} 结果:")
        print(df.to_string(index=False))
    
    save_all_results_json(all_results, RESULTS_DIR / "all_results.json")
    
    print("\n" + "="*80)
    print("实验完成!")
    print(f"结果目录: {RESULTS_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()
