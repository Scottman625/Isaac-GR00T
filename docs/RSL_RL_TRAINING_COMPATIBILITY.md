# RSL-RL 訓練腳本兼容性分析

## ✅ 結論：**完全適合**訓練您的自定義雙足機器人

`IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py` **完全支持**您的自定義雙足機器人環境。您只需要創建一個 RSL-RL 代理配置文件即可開始訓練。

---

## 📋 當前狀態檢查

### ✅ 已完成的部分

1. **環境已註冊**：`Isaac-Biped-FeetInPlace-v0` 和 `Isaac-Biped-SteppingRecovery-v0` 已註冊到 Gym
2. **環境配置**：`BipedEnvCfg` 繼承自 `DirectRLEnvCfg`，符合要求
3. **環境實現**：`BipedEnv` 繼承自 `DirectRLEnv`，符合要求

### ❌ 缺少的部分

**RSL-RL 代理配置文件**：需要創建一個 RSL-RL 代理配置，指定：
- 網路架構（Actor-Critic）
- 訓練超參數（學習率、批次大小等）
- 算法參數（PPO、SAC 等）

---

## 🔧 需要做的修改

### 步驟 1：創建 RSL-RL 代理配置文件

創建 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/agents/rsl_rl_ppo_cfg.py`：

```python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for custom biped robot."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BipedPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO configuration for custom biped robot."""
    
    num_steps_per_env = 24  # 每個環境的步數
    max_iterations = 3000   # 最大迭代次數
    save_interval = 50      # 保存間隔
    experiment_name = "biped_custom"  # 實驗名稱
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,  # 初始動作雜訊標準差
        actor_obs_normalization=True,   # Actor 觀察歸一化
        critic_obs_normalization=True, # Critic 觀察歸一化
        actor_hidden_dims=[512, 256, 128],  # Actor 網路隱藏層
        critic_hidden_dims=[512, 256, 128], # Critic 網路隱藏層
        activation="elu",  # 激活函數
    )
    
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,      # 價值損失係數
        use_clipped_value_loss=True,  # 使用裁剪的價值損失
        clip_param=0.2,            # PPO 裁剪參數
        entropy_coef=0.01,         # 熵係數（鼓勵探索）
        num_learning_epochs=5,    # 每次更新的學習輪數
        num_mini_batches=4,        # 小批次數量
        learning_rate=3.0e-4,     # 學習率
        schedule="adaptive",       # 學習率調度器
        gamma=0.99,               # 折扣因子
        lam=0.95,                 # GAE lambda
        desired_kl=0.01,          # 期望 KL 散度
        max_grad_norm=1.0,        # 梯度裁剪
    )
```

### 步驟 2：更新 `agents/__init__.py`

修改 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/agents/__init__.py`：

```python
"""Agent configurations for custom biped robot"""

from .rsl_rl_ppo_cfg import BipedPPORunnerCfg

__all__ = ["BipedPPORunnerCfg"]
```

### 步驟 3：更新任務註冊（添加 RSL-RL 配置入口點）

修改 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/__init__.py`，在註冊任務時添加 `rsl_rl_cfg_entry_point`：

```python
# Register FeetInPlace task
_feet_in_place_kwargs = {
    "env_cfg_entry_point": "biped_env_cfg:BipedFeetInPlaceEnvCfg",
    "robomimic_bc_cfg_entry_point": _robomimic_bc_cfg,
    # ============ 新增：RSL-RL 配置入口點 ============
    "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BipedPPORunnerCfg",
    # ============ 新增結束 ============
}
gym.register(
    id="Isaac-Biped-FeetInPlace-v0",
    entry_point="isaaclab.envs:DirectRLEnv",
    disable_env_checker=True,
    kwargs=_feet_in_place_kwargs,
)

# Register SteppingRecovery task
_stepping_recovery_kwargs = {
    "env_cfg_entry_point": "biped_env_cfg:BipedSteppingRecoveryEnvCfg",
    "robomimic_bc_cfg_entry_point": _robomimic_bc_cfg,
    # ============ 新增：RSL-RL 配置入口點 ============
    "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BipedPPORunnerCfg",
    # ============ 新增結束 ============
}
gym.register(
    id="Isaac-Biped-SteppingRecovery-v0",
    entry_point="isaaclab.envs:DirectRLEnv",
    disable_env_checker=True,
    kwargs=_stepping_recovery_kwargs,
)
```

---

## 🚀 開始訓練

完成上述修改後，您可以使用以下命令開始訓練：

### 基本訓練命令

```powershell
.\isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-v0 `
    --headless `
    --num_envs 4096 `
    --max_iterations 3000
```

### 從 BC 模型繼續訓練（微調）

如果您已經訓練了 BC 模型並轉換為 RSL-RL 格式：

```powershell
.\isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-v0 `
    --headless `
    --num_envs 4096 `
    --max_iterations 3000 `
    --resume `
    --load_run biped_custom_pretrained `
    --checkpoint model_0.pt
```

### 帶視頻錄製的訓練

```powershell
.\isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-v0 `
    --headless `
    --num_envs 4096 `
    --max_iterations 3000 `
    --video `
    --video_interval 1000 `
    --video_length 200
```

---

## 📊 RSL-RL 訓練腳本的工作流程

1. **加載配置**：通過 Hydra 加載環境和代理配置
2. **創建環境**：使用 `gym.make()` 創建環境實例
3. **包裝環境**：使用 `RslRlVecEnvWrapper` 包裝環境
4. **創建 Runner**：創建 `OnPolicyRunner` 或 `DistillationRunner`
5. **訓練**：調用 `runner.learn()` 開始訓練
6. **保存檢查點**：定期保存模型檢查點

---

## ⚙️ 可調整的參數

### 環境參數（通過 CLI）

- `--num_envs`: 並行環境數量（建議 4096 或更多）
- `--seed`: 隨機種子
- `--device`: 設備（cuda:0, cpu 等）

### 代理參數（在配置文件中）

- `num_steps_per_env`: 每個環境的步數（影響批次大小）
- `max_iterations`: 最大迭代次數
- `learning_rate`: 學習率
- `actor_hidden_dims`: Actor 網路架構
- `critic_hidden_dims`: Critic 網路架構
- `clip_param`: PPO 裁剪參數
- `entropy_coef`: 熵係數（探索 vs 利用）

### 通過 CLI 覆蓋代理參數

```powershell
.\isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-v0 `
    --headless `
    --num_envs 4096 `
    --max_iterations 5000 `
    agent.algorithm.learning_rate=1.0e-4 `
    agent.policy.actor_hidden_dims=[256,256,256]
```

---

## 🔍 驗證配置是否正確

### 測試 1：檢查任務是否註冊

```python
import gymnasium as gym
import isaaclab_tasks  # 確保任務已註冊

# 檢查任務是否在註冊表中
if "Isaac-Biped-FeetInPlace-v0" in gym.envs.registry:
    print("✅ 任務已註冊")
    spec = gym.spec("Isaac-Biped-FeetInPlace-v0")
    print(f"   Entry point: {spec.entry_point}")
    print(f"   Kwargs keys: {list(spec.kwargs.keys())}")
else:
    print("❌ 任務未註冊")
```

### 測試 2：檢查配置是否能加載

```python
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

# 測試環境配置
env_cfg = load_cfg_from_registry("Isaac-Biped-FeetInPlace-v0", "env_cfg_entry_point")
print(f"✅ 環境配置加載成功: {type(env_cfg)}")

# 測試代理配置
agent_cfg = load_cfg_from_registry("Isaac-Biped-FeetInPlace-v0", "rsl_rl_cfg_entry_point")
print(f"✅ 代理配置加載成功: {type(agent_cfg)}")
```

---

## ⚠️ 注意事項

1. **觀察空間維度**：確保 RSL-RL 配置中的網路輸入維度與環境觀察空間匹配
   - 當前觀察空間：`2 + 4*N + 5`（N 是關節數）
   - 如果添加了指令系統：`2 + 4*N + 15`

2. **動作空間維度**：確保動作空間與關節數量匹配
   - 當前動作空間：`N`（關節數）

3. **記憶體使用**：大量並行環境（4096+）需要足夠的 GPU 記憶體
   - 如果記憶體不足，減少 `num_envs` 或 `num_steps_per_env`

4. **訓練時間**：RL 訓練通常需要數小時到數天
   - 建議使用 `--headless` 模式以獲得最佳性能

---

## 📝 總結

**`rsl_rl/train.py` 完全適合訓練您的自定義雙足機器人**，只需要：

1. ✅ 創建 RSL-RL 代理配置文件
2. ✅ 更新任務註冊以包含 `rsl_rl_cfg_entry_point`
3. ✅ 運行訓練命令

您的環境已經完全符合要求，只需要添加代理配置即可開始訓練！
