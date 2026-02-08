# 自定義雙足機器人環境微調指南

本指南說明如何使用 `biped_env_cfg.py` 和 `biped_env.py` 定義的自定義雙足機器人環境，對 `isaac_lab_collector.py` 收集的數據訓練的模型進行強化學習微調。

## 環境配置分析

### 觀察空間維度

根據 `biped_env.py`，觀察空間的計算公式為：

```python
obs_dim = 2 + 4 * num_joints + 5
```

**組成部分：**
- `2`: roll, pitch（軀幹姿態）
- `4 * num_joints`: 
  - `num_joints`: 關節角度
  - `num_joints`: 關節速度
  - `num_joints`: 目標誤差（當前關節角度 - 目標姿勢）
  - `num_joints`: 上一個動作
- `5`: 
  - `3`: 角速度（ang_vel）
  - `1`: 左腳接觸（l_contact）
  - `1`: 右腳接觸（r_contact）

**示例計算（12 個關節）：**
- 觀察空間：`2 + 4*12 + 5 = 55` 維

### 動作空間維度

動作空間等於關節數量：
- 動作空間：`num_joints` 維（例如 12 維）

### 關節配置

根據 `biped_env_cfg.py`，目標姿勢包含 12 個關節：
1. L_Hip_Yaw, R_Hip_Yaw
2. L_Hip_Roll, R_Hip_Roll
3. L_Hip_Pitch, R_Hip_Pitch
4. L_Knee, R_Knee
5. L_Ankle_Pitch, R_Ankle_Pitch
6. L_Ankle_Roll, R_Ankle_Roll

## 數據格式對齊

### 問題：數據收集器 vs 環境觀察空間

`isaac_lab_collector.py` 收集的數據格式：
```python
observation_state = [
    joint_pos,      # N 維
    joint_vel,      # N 維
    linear_vel,     # 3 維
    angular_vel,    # 3 維
    root_quat,      # 4 維
    foot_contact    # 2 維
]
# 總計：2*N + 3 + 3 + 4 + 2 = 2*N + 12 維
```

`biped_env.py` 的觀察空間：
```python
obs = [
    roll,           # 1 維
    pitch,          # 1 維
    joint_angles,   # N 維
    joint_velocities, # N 維
    target_error,   # N 維
    last_action,    # N 維
    ang_vel,        # 3 維
    l_contact,      # 1 維
    r_contact       # 1 維
]
# 總計：2 + 4*N + 5 維
```

**關鍵差異：**
1. 數據收集器使用 `linear_vel` 和 `root_quat`，環境使用 `roll, pitch`
2. 環境包含 `target_error` 和 `last_action`，數據收集器沒有
3. 接觸感測器格式不同

## 解決方案

### 方案 1: 修改數據轉換腳本（推薦）

創建一個適配器，將收集的數據轉換為環境期望的格式：

```python
# 在 convert_to_hdf5.py 中添加格式轉換
def convert_observation_format(obs_state, num_joints):
    """
    將 isaac_lab_collector 的觀察格式轉換為 biped_env 的格式
    
    Args:
        obs_state: [joint_pos(N), joint_vel(N), linear_vel(3), angular_vel(3), root_quat(4), foot_contact(2)]
        num_joints: 關節數量
    
    Returns:
        [roll(1), pitch(1), joint_angles(N), joint_vel(N), target_error(N), last_action(N), ang_vel(3), l_contact(1), r_contact(1)]
    """
    # 解析輸入
    joint_pos = obs_state[:num_joints]
    joint_vel = obs_state[num_joints:2*num_joints]
    linear_vel = obs_state[2*num_joints:2*num_joints+3]
    angular_vel = obs_state[2*num_joints+3:2*num_joints+6]
    root_quat = obs_state[2*num_joints+6:2*num_joints+10]
    foot_contact = obs_state[2*num_joints+10:2*num_joints+12]
    
    # 轉換四元數到歐拉角（roll, pitch）
    w, x, y, z = root_quat[0], root_quat[1], root_quat[2], root_quat[3]
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(2*(w*y - z*x))
    
    # 目標誤差（假設目標姿勢為零，或從配置中獲取）
    target_pose = np.zeros(num_joints)  # 或從 biped_env_cfg.py 的 target_pose 獲取
    target_error = joint_pos - target_pose
    
    # 上一個動作（假設為零，因為我們沒有歷史）
    last_action = np.zeros(num_joints)
    
    # 接觸感測器
    l_contact = foot_contact[0]
    r_contact = foot_contact[1]
    
    # 構建輸出
    obs = np.concatenate([
        [roll, pitch],
        joint_pos,
        joint_vel,
        target_error,
        last_action,
        angular_vel,
        [l_contact, r_contact]
    ])
    
    return obs
```

### 方案 2: 修改環境觀察空間（不推薦）

修改 `biped_env.py` 以匹配數據收集器的格式，但這會改變環境行為，不推薦。

## 完整微調流程

### 步驟 1: 檢查實際關節數量

首先確認您的機器人實際關節數量：

```python
# 檢查 URDF 或運行環境
import gymnasium as gym
from biped_env import BipedEnv
from biped_env_cfg import BipedEnvCfg

cfg = BipedEnvCfg()
env = BipedEnv(cfg)
print(f"關節數量: {env._num_joints}")
print(f"觀察空間: {env.cfg.observation_space}")
print(f"動作空間: {env.cfg.action_space}")
env.close()
```

### 步驟 2: 更新數據轉換腳本

修改 `scripts/convert_to_hdf5.py`，添加觀察格式轉換：

```python
# 在 convert_to_hdf5.py 的 convert_to_hdf5 函數中添加
def convert_observation_to_biped_env_format(obs_state, num_joints, target_pose=None):
    """轉換觀察格式以匹配 biped_env.py"""
    # ... (使用上面的轉換函數)
    pass
```

### 步驟 3: 轉換數據格式

```powershell
# 使用更新後的轉換腳本
python scripts/convert_to_hdf5.py `
    --input_dir ./biped_long_run_headless `
    --output ./biped_long_run_headless/dataset.hdf5 `
    --num_joints 12 `
    --target_pose_file biped_env_cfg.py
```

### 步驟 4: 註冊自定義環境

確保您的自定義環境已註冊到 Gymnasium。檢查 `biped_env.py` 和 `biped_env_cfg.py` 是否在正確的位置：

```python
# 如果環境文件在項目根目錄，需要創建註冊文件
# 例如：創建 IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped_custom/__init__.py

import gymnasium as gym
import sys
from pathlib import Path

# 添加項目根目錄到路徑
project_root = Path(__file__).parent.parent.parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from biped_env import BipedEnv
from biped_env_cfg import BipedFeetInPlaceEnvCfg, BipedSteppingRecoveryEnvCfg

# 註冊任務 A：原地穩定
gym.register(
    id="Isaac-Biped-FeetInPlace-Custom-v0",
    entry_point="biped_env:BipedEnv",
    disable_env_checker=True,
    kwargs={"cfg": BipedFeetInPlaceEnvCfg()},
)

# 註冊任務 B：跨步恢復
gym.register(
    id="Isaac-Biped-SteppingRecovery-Custom-v0",
    entry_point="biped_env:BipedEnv",
    disable_env_checker=True,
    kwargs={"cfg": BipedSteppingRecoveryEnvCfg()},
)
```

### 步驟 5: 訓練 BC 模型

```powershell
cd IsaacLab
.\isaaclab.bat -p scripts/imitation_learning/robomimic/train.py `
    --task Isaac-Biped-FeetInPlace-Custom-v0 `
    --algo bc `
    --dataset ../biped_long_run_headless/dataset.hdf5 `
    --log_dir ../logs/robomimic/biped_custom_bc `
    --epochs 1000 `
    --normalize_training_actions
```

### 步驟 6: 轉換模型格式

根據實際觀察和動作空間維度：

```powershell
# 假設 12 個關節
# 觀察空間：2 + 4*12 + 5 = 55 維
# 動作空間：12 維

python scripts/convert_bc_to_rsl_rl.py `
    --bc_model_path ./logs/robomimic/biped_custom_bc/models/model_epoch_1000.pth `
    --output_path ./logs/rsl_rl/biped_custom_pretrained/model_0.pt `
    --obs_dim 55 `
    --action_dim 12 `
    --hidden_dims 256 256 256
```

### 步驟 7: RL 微調

```powershell
cd IsaacLab
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-Custom-v0 `
    --resume `
    --load_run biped_custom_pretrained `
    --checkpoint model_0.pt `
    --headless `
    --num_envs 4096 `
    --max_iterations 1000
```

## 自動化腳本

創建針對自定義環境的快速開始腳本：

```powershell
# scripts/quick_start_custom_biped_rl.ps1
param(
    [string]$DataDir = "./biped_long_run_headless",
    [int]$NumJoints = 12,
    [string]$TaskName = "Isaac-Biped-FeetInPlace-Custom-v0",
    [int]$BCEpochs = 1000,
    [int]$RLIterations = 1000,
    [int]$NumEnvs = 4096
)

# 計算觀察空間維度
$ObsDim = 2 + 4 * $NumJoints + 5
$ActionDim = $NumJoints

Write-Host "環境配置:" -ForegroundColor Cyan
Write-Host "  關節數量: $NumJoints" -ForegroundColor Gray
Write-Host "  觀察空間: $ObsDim 維" -ForegroundColor Gray
Write-Host "  動作空間: $ActionDim 維" -ForegroundColor Gray

# 步驟 1: 轉換數據
Write-Host "`n[步驟 1/4] 轉換數據格式..." -ForegroundColor Yellow
python scripts/convert_to_hdf5.py --input_dir $DataDir --output "$DataDir/dataset.hdf5" --num_joints $NumJoints

# 步驟 2: 訓練 BC
Write-Host "`n[步驟 2/4] 訓練 BC 模型..." -ForegroundColor Yellow
cd IsaacLab
.\isaaclab.bat -p scripts/imitation_learning/robomimic/train.py `
    --task $TaskName `
    --algo bc `
    --dataset "../$DataDir/dataset.hdf5" `
    --log_dir "../logs/robomimic/biped_custom_bc" `
    --epochs $BCEpochs `
    --normalize_training_actions

# 步驟 3: 轉換模型
Write-Host "`n[步驟 3/4] 轉換模型格式..." -ForegroundColor Yellow
cd ..
python scripts/convert_bc_to_rsl_rl.py `
    --bc_model_path "./logs/robomimic/biped_custom_bc/models/model_epoch_$BCEpochs.pth" `
    --output_path "./logs/rsl_rl/biped_custom_pretrained/model_0.pt" `
    --obs_dim $ObsDim `
    --action_dim $ActionDim `
    --hidden_dims 256 256 256

# 步驟 4: RL 微調
Write-Host "`n[步驟 4/4] RL 微調..." -ForegroundColor Yellow
cd IsaacLab
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py `
    --task $TaskName `
    --resume `
    --load_run biped_custom_pretrained `
    --checkpoint model_0.pt `
    --headless `
    --num_envs $NumEnvs `
    --max_iterations $RLIterations
```

## 驗證觀察/動作空間

在開始訓練前，驗證觀察和動作空間是否匹配：

```python
# scripts/verify_env_spaces.py
import gymnasium as gym
import sys
from pathlib import Path

# 添加項目根目錄
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from biped_env import BipedEnv
from biped_env_cfg import BipedFeetInPlaceEnvCfg

# 創建環境
cfg = BipedFeetInPlaceEnvCfg()
cfg.scene.num_envs = 1  # 單環境用於測試
env = BipedEnv(cfg)

# 獲取空間信息
obs, info = env.reset()
print(f"觀察空間形狀: {obs['policy'].shape}")
print(f"動作空間形狀: {env.action_space.shape}")

# 檢查數據集
import h5py
with h5py.File('biped_long_run_headless/dataset.hdf5', 'r') as f:
    demo = f['data/demo_0']
    print(f"\n數據集觀察形狀: {demo['obs/state'].shape}")
    print(f"數據集動作形狀: {demo['actions'].shape}")

env.close()
```

## 常見問題

### Q1: 觀察空間維度不匹配

**錯誤：** `RuntimeError: size mismatch, expected 55 but got 48`

**解決：**
1. 確認實際關節數量：`num_joints`
2. 計算正確的觀察空間：`2 + 4*num_joints + 5`
3. 更新轉換腳本和模型轉換參數

### Q2: 目標姿勢不匹配

**問題：** 數據中的目標姿勢與環境配置不一致

**解決：**
1. 從 `biped_env_cfg.py` 的 `target_pose` 獲取目標姿勢
2. 在數據轉換時使用相同的目標姿勢計算 `target_error`

### Q3: 環境未註冊

**錯誤：** `gym.error.UnregisteredEnv: No registered env with id: Isaac-Biped-FeetInPlace-Custom-v0`

**解決：**
1. 確保環境註冊文件在正確位置
2. 在訓練前導入環境模組：`import biped_env`
3. 檢查 `sys.path` 是否包含項目根目錄

## 參考文件

- `biped_env_cfg.py` - 環境配置
- `biped_env.py` - 環境實現
- `scripts/isaac_lab_collector.py` - 數據收集器
- `docs/DATA_TO_RL_FINETUNING.md` - 通用微調指南
