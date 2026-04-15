"""
Atari 环境检测脚本
用于检测 ale_py 和相关依赖是否正确安装

使用方法:
    python check_atari_env.py
"""

import sys

def check_ale_py():
    print("=" * 60)
    print("Atari 环境检测")
    print("=" * 60)
    
    results = []
    
    # 1. 检测 ale_py
    print("\n[1] 检测 ale_py...")
    try:
        import ale_py
        print(f"    ale_py 版本: {ale_py.__version__}")
        results.append(("ale_py", True, f"版本 {ale_py.__version__}"))
    except ImportError as e:
        print(f"    [失败] ale_py 未安装: {e}")
        print("    安装命令: pip install ale-py")
        results.append(("ale_py", False, str(e)))
    
    # 2. 检测 gymnasium
    print("\n[2] 检测 gymnasium...")
    try:
        import gymnasium
        print(f"    gymnasium 版本: {gymnasium.__version__}")
        results.append(("gymnasium", True, f"版本 {gymnasium.__version__}"))
    except ImportError as e:
        print(f"    [失败] gymnasium 未安装: {e}")
        results.append(("gymnasium", False, str(e)))
    
    # 3. 检测 shimmery (ale_py 的依赖)
    print("\n[3] 检测 ale_py.roms...")
    try:
        from ale_py import roms
        available_roms = [name for name in dir(roms) if not name.startswith('_')]
        print(f"    可用的 ROMs 数量: {len(available_roms)}")
        if available_roms:
            print(f"    示例 ROMs: {available_roms[:5]}...")
        results.append(("ale_py.roms", True, f"{len(available_roms)} 个 ROMs"))
    except ImportError as e:
        print(f"    [失败] ale_py.roms 导入失败: {e}")
        results.append(("ale_py.roms", False, str(e)))
    
    # 4. 检测 gymnasium 的 ale_py 注册
    print("\n[4] 检测 gymnasium ale_py 环境注册...")
    try:
        import warnings as _warnings
        _warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
        import ale_py
        import gymnasium as gym
        gym.register_envs(ale_py)
        
        # 检查 registry 中的 Atari/ALE 环境
        env_ids = list(getattr(gym.envs, "registry", {}).keys())
        atari_envs = [eid for eid in env_ids if "ale/" in eid.lower() or "noframeskip" in eid.lower()]
        print(f"    Atari 相关环境: {len(atari_envs)}")
        if atari_envs:
            print(f"    示例: {atari_envs[:5]}")
        results.append(("gym.atari", True, f"{len(atari_envs)} 个环境"))
    except Exception as e:
        print(f"    [失败] {e}")
        results.append(("gym.atari", False, str(e)))
    
    # 5. 尝试创建 Atari 环境
    print("\n[5] 尝试创建 Battlezone 环境...")
    try:
        import warnings as _warnings
        _warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
        import ale_py
        import gymnasium as gym
        gym.register_envs(ale_py)
        
        candidates = [
            "BattleZoneNoFrameskip-v4",
            "ALE/BattleZone-v5",
            "ALE/BattleZone-v4",
        ]

        env = None
        created_env_id = None
        for env_id in candidates:
            try:
                env = gym.make(env_id)
                created_env_id = env_id
                break
            except Exception:
                continue

        if env is None:
            raise RuntimeError(f"候选环境都不可用: {candidates}")

        print(f"    [成功] Battlezone 环境创建成功! ({created_env_id})")
        print(f"    动作空间: {env.action_space}")
        print(f"    观测空间: {env.observation_space}")
        env.close()
        results.append(("Battlezone env", True, "环境可用"))
    except Exception as e:
        print(f"    [失败] 无法创建 Battlezone 环境: {e}")
        results.append(("Battlezone env", False, str(e)))
    
    # 6. 尝试创建其他 Atari 环境
    print("\n[6] 检测其他 Atari 游戏...")
    test_games = ["BowlingNoFrameskip-v4", "BreakoutNoFrameskip-v4", "PongNoFrameskip-v4"]
    available_games = []

    try:
        import warnings as _warnings
        _warnings.filterwarnings("ignore", message=".*Gym has been unmaintained.*")
        import ale_py
        import gymnasium as gym
        gym.register_envs(ale_py)
        gym_available = True
    except Exception as e:
        gym_available = False
        print(f"    环境未就绪，跳过批量游戏检测: {e}")

    if gym_available:
        for game in test_games:
            try:
                env = gym.make(game)
                print(f"    {game}: [可用]")
                available_games.append(game)
                env.close()
            except Exception as e:
                print(f"    {game}: [不可用] {str(e)[:50]}")
    
    if available_games:
        results.append(("其他Atari游戏", True, f"{len(available_games)}/{len(test_games)} 可用"))
    else:
        results.append(("其他Atari游戏", False, "无一可用"))
    
    # 总结
    print("\n" + "=" * 60)
    print("检测结果总结")
    print("=" * 60)
    
    all_passed = all(r[1] for r in results)
    
    for name, passed, detail in results:
        status = "[通过]" if passed else "[失败]"
        print(f"  {status} {name}: {detail}")
    
    print()
    if all_passed:
        print("所有检测通过! Atari 环境已正确安装。")
        print("现在可以运行: python evaluation_quick.py")
    else:
        print("部分检测未通过，请安装缺失的依赖。")
        print("\n安装命令:")
        print("  pip install ale-py")
        print("  pip install gymnasium[accept-rom-license]")
        print("\n或使用 conda:")
        print("  conda install -c conda-forge ale-py")
        print("  conda install -c conda-forge gymnasium")
    
    print("\n" + "=" * 60)
    
    return all_passed


if __name__ == "__main__":
    success = check_ale_py()
    sys.exit(0 if success else 1)
