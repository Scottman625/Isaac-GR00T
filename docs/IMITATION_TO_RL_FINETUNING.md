# 從模仿學習到強化學習微調完整指南

本指南說明如何將模仿學習（Behavior Cloning）訓練的模型用於強化學習（Reinforcement Learning）微調。

## 流程概述

```
模仿學習 (BC) → 模型轉換 → 強化學習微調 (RL)
     ↓              ↓              ↓
Robomimic      RSL-RL格式      PPO/其他RL算法
```

## 步驟 1: 訓練模仿學習模型

首先使用收集的數據訓練 BC 模型：

```bash
# 使用 Robomimic 訓練
isaaclab.bat -p IsaacLab/scripts/imitation_learning/robomimic/train.py \
    --task Isaac-Biped-FeetInPlace-v0 \
    --algo bc \
    --dataset ./biped_robot_data/generated_dataset.hdf5 \
    --output_dir ./logs/robomimic/biped_bc
```

訓練完成後，模型會保存在 `./logs/robomimic/biped_bc/model.pth`

## 步驟 2: 轉換模型格式

將 BC 模型轉換為 RSL-RL 可用的格式：

```bash
python scripts/convert_bc_to_rsl_rl.py \
    --bc_model_path ./logs/robomimic/biped_bc/model.pth \
    --output_path ./logs/rsl_rl/biped_pretrained/model_0.pt \
    --obs_dim 47 \
    --action_dim 18 \
    --hidden_dims 256 256 256
```

**參數說明：**
- `--bc_model_path`: BC 模型路徑
- `--output_path`: 輸出的 RSL-RL 檢查點路徑
- `--obs_dim`: 觀察空間維度（根據您的環境調整）
- `--action_dim`: 動作空間維度（根據機器人關節數調整）
- `--hidden_dims`: 網絡隱藏層維度（需與 BC 模型匹配）

## 步驟 3: 強化學習微調

使用 RSL-RL 進行微調：

```bash
isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Biped-FeetInPlace-v0 \
    --resume \
    --load_run biped_pretrained \
    --checkpoint model_0.pt \
    --headless \
    --num_envs 4096 \
    --max_iterations 1000
```

**關鍵參數：**
- `--resume`: 啟用從檢查點恢復訓練
- `--load_run`: 運行目錄名稱（對應 `--output_path` 的父目錄）
- `--checkpoint`: 檢查點文件名（對應 `--output_path` 的文件名）
- `--num_envs`: 並行環境數量（越多訓練越快，但需要更多 GPU 內存）
- `--max_iterations`: 最大訓練迭代次數

## 完整自動化流程

使用 `finetune_with_rl.py` 腳本自動化整個流程：

```bash
python scripts/finetune_with_rl.py \
    --bc_model_path ./logs/robomimic/biped_bc/model.pth \
    --output_dir ./logs/rsl_rl/biped_pretrained \
    --obs_dim 47 \
    --action_dim 18 \
    --task Isaac-Biped-FeetInPlace-v0 \
    --num_envs 4096 \
    --max_iterations 1000 \
    --headless
```

## 網絡結構匹配

**重要：** 確保 RSL-RL 的網絡結構與 BC 模型匹配。

### 檢查 BC 模型結構

```python
import torch

# 加載 BC 模型
bc_model = torch.load('./logs/robomimic/biped_bc/model.pth', map_location='cpu')
print(bc_model.keys())  # 查看模型結構
```

### 配置 RSL-RL 網絡

在任務配置文件中設置匹配的網絡結構：

```yaml
# IsaacLab/source/isaaclab_tasks/.../biped_env_cfg.py
agent:
  policy:
    actor_hidden_dims: [256, 256, 256]  # 需與 BC 模型匹配
    critic_hidden_dims: [256, 256, 256]
    activation: "elu"
```

## 微調策略建議

### 1. 學習率調整

從較小的學習率開始，避免破壞預訓練權重：

```yaml
agent:
  algorithm:
    learning_rate: 1e-5  # 比從頭訓練更小的學習率
```

### 2. 探索策略

初始階段減少探索，利用預訓練策略：

```yaml
agent:
  policy:
    init_noise_std: 0.1  # 較小的初始噪聲
```

### 3. 訓練進度監控

使用 TensorBoard 監控訓練：

```bash
tensorboard --logdir ./logs/rsl_rl/biped_pretrained
```

## 常見問題

### Q1: 權重不匹配錯誤

**問題：** `RuntimeError: Error(s) in loading state_dict`

**解決：**
1. 檢查網絡結構是否匹配（隱藏層維度、激活函數等）
2. 使用 `--hidden_dims` 參數確保與 BC 模型一致
3. 檢查觀察和動作空間維度是否正確

### Q2: 訓練不穩定

**問題：** 微調時性能下降或不穩定

**解決：**
1. 降低學習率（嘗試 1e-5 或更小）
2. 增加 `num_steps_per_env` 以獲得更多樣本
3. 使用較小的 `clip_param`（例如 0.1）

### Q3: 無法加載檢查點

**問題：** `FileNotFoundError` 或檢查點路徑錯誤

**解決：**
1. 確認 `--load_run` 是目錄名，不是完整路徑
2. 確認 `--checkpoint` 是文件名，不是完整路徑
3. 檢查點應在 `logs/rsl_rl/{experiment_name}/{load_run}/{checkpoint}`

## 進階技巧

### 1. 部分權重加載

只加載 actor 網絡，critic 從頭訓練：

```python
# 在 convert_bc_to_rsl_rl.py 中修改
checkpoint = {
    'model_state_dict': {
        'a2c_network.actor_mlp': actor.state_dict(),  # 只加載 actor
        # critic 不包含，將從頭初始化
    },
}
```

### 2. 凍結部分層

在 RSL-RL 配置中凍結底層特徵提取器：

```yaml
agent:
  policy:
    freeze_backbone: true  # 如果支持
```

### 3. 漸進式微調

分階段微調：
1. 第一階段：低學習率，凍結底層
2. 第二階段：解凍所有層，正常學習率
3. 第三階段：提高學習率，進一步優化

## 參考資源

- [RSL-RL 文檔](https://github.com/leggedrobotics/rsl_rl)
- [Isaac Lab 強化學習指南](https://isaac-sim.github.io/IsaacLab/)
- [Robomimic 文檔](https://robomimic.github.io/)

## 示例配置

完整的任務配置文件示例：

```python
# biped_env_cfg.py
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoCfg

@configclass
class BipedFeetInPlaceEnvCfg(ManagerBasedRLEnvCfg):
    # ... 環境配置 ...
    
    # RL 配置
    class RslRlCfg(RslRlOnPolicyRunnerCfg):
        experiment_name = "biped_feet_in_place"
        run_name = ""
        
        # 策略配置（需與 BC 模型匹配）
        policy: RslRlPpoActorCriticCfg = RslRlPpoActorCriticCfg(
            actor_hidden_dims=[256, 256, 256],
            critic_hidden_dims=[256, 256, 256],
            activation="elu",
            init_noise_std=0.1,  # 較小的初始探索
        )
        
        # 算法配置
        algorithm: RslRlPpoCfg = RslRlPpoCfg(
            learning_rate=1e-5,  # 較小的學習率用於微調
            num_learning_epochs=5,
            clip_param=0.1,
        )
```
