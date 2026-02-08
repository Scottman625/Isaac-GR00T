# Robomimic 訓練腳本完整指南

## `robomimic/train.py` 文件解析

### 文件結構概述

`robomimic/train.py` 是 Isaac Lab 中進行模仿學習（Behavior Cloning）訓練的主入口腳本。它整合了 Robomimic 框架與 Isaac Lab 環境。

### 核心流程

```
啟動 Isaac Sim
    ↓
解析命令行參數
    ↓
加載任務配置（從 Gym 註冊表）
    ↓
創建環境（從數據集元數據）
    ↓
創建模型（根據算法配置）
    ↓
加載訓練數據（HDF5 格式）
    ↓
訓練循環（多個 Epoch）
    ↓
保存檢查點
```

### 關鍵函數解析

#### 1. `main(args)` - 主入口函數

```python
# 行 350-422
功能：
- 從 Gym 註冊表獲取任務配置
- 查找 robomimic_{algo}_cfg_entry_point
- 加載 JSON 配置文件
- 創建 Config 對象
- 調用 train() 函數
```

**關鍵步驟：**
- 行 359: 構建配置入口點鍵名 `robomimic_{algo}_cfg_entry_point`
- 行 365: 從 Gym 註冊表獲取配置路徑
- 行 384-390: 加載並更新配置

#### 2. `train(config, device, log_dir, ckpt_dir, video_dir)` - 訓練函數

```python
# 行 138-347
功能：
- 初始化環境和模型
- 加載數據集
- 執行訓練循環
- 保存檢查點
```

**關鍵步驟：**
- 行 176-179: 從 HDF5 數據集加載環境元數據和形狀元數據
- 行 196-204: 創建環境（用於驗證）
- 行 210-216: 使用 `algo_factory` 創建模型
- 行 227: 加載訓練和驗證數據集
- 行 271-344: 訓練循環（多個 Epoch）

#### 3. `normalize_hdf5_actions(config, log_dir)` - 動作標準化

```python
# 行 92-135
功能：
- 將 HDF5 數據集中的動作標準化到 [-1, 1] 範圍
- 保存標準化參數（min, max）
```

### 命令行參數

```bash
--task: 任務名稱（必須，例如 "Isaac-Biped-FeetInPlace-v0"）
--algo: 算法名稱（必須，例如 "bc"）
--dataset: 數據集路徑（可選，覆蓋配置中的路徑）
--name: 實驗名稱（可選）
--log_dir: 日誌目錄（默認: "robomimic"）
--normalize_training_actions: 是否標準化動作
--epochs: 訓練輪數（可選，覆蓋配置）
```

## 使用自定義 `robot.usda` 進行訓練

### 步驟 1: 創建任務配置文件

創建 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/biped_env_cfg.py`:

```python
"""雙足機器人環境配置（使用自定義 robot.usda）"""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils
from pathlib import Path

# 自定義機器人 USD 路徑（相對於項目根目錄）
CUSTOM_ROBOT_USD_PATH = Path(__file__).parent.parent.parent.parent.parent.parent.parent / "Robot.usd"


@configclass
class CustomBipedSceneCfg(InteractiveSceneCfg):
    """自定義雙足機器人場景配置"""
    
    # 地面
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0))
    )
    
    # 燈光
    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    
    # 自定義機器人
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(CUSTOM_ROBOT_USD_PATH),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.9, 0.9))
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0),  # 初始位置（高度 1 米）
            joint_pos={".*": 0.0}  # 所有關節初始位置為 0
        ),
        actuators={
            "default": ImplicitActuatorCfg(
                joint_names_expr=[".*"],  # 控制所有關節
                stiffness=100.0,
                damping=10.0,
                effort_limit=500.0,
                velocity_limit=10.0
            )
        }
    )
    
    # 攝像機（用於視覺觀察）
    camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 1.0e5)
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(2.0, 0.0, 1.5),
            rot=(0.9659, 0.0, 0.2588, 0.0),  # 30度俯視角
            convention="ros"
        )
    )


@configclass
class CustomBipedEnvCfg(DirectRLEnvCfg):
    """自定義雙足機器人環境配置"""
    
    # 場景配置
    scene: CustomBipedSceneCfg = CustomBipedSceneCfg(num_envs=4096, env_spacing=2.0)
    
    # 模擬配置
    sim: SimulationCfg = SimulationCfg(dt=0.01, substeps=1)
    
    # 觀察空間配置
    # 這裡需要根據您的機器人實際關節數調整
    # 假設有 18 個關節，觀察空間為：
    # - 關節位置: 18 維
    # - 關節速度: 18 維
    # - 線性速度: 3 維
    # - 角速度: 3 維
    # - 四元數: 4 維
    # - 腳部接觸: 2 維
    # 總計: 50 維
    
    # 動作空間配置
    # 根據機器人關節數設置（例如 18 個關節）
    actions: dict = {
        "joint_pos": {
            "scale": 1.0,
            "offset": 0.0
        }
    }
    
    # 獎勵配置（簡化示例）
    rewards: dict = {
        "alive": {"weight": 1.0},
        "upright": {"weight": 0.5},
        "forward_velocity": {"weight": 1.0}
    }
    
    # 終止條件
    terminations: dict = {
        "fall": {"threshold": 0.3}  # 高度低於 0.3 米視為跌倒
    }
    
    # Episode 長度
    max_episode_length: int = 1000
```

### 步驟 2: 註冊任務到 Gym

創建 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/__init__.py`:

```python
"""自定義雙足機器人任務註冊"""

import gymnasium as gym
from . import agents

# 註冊任務
gym.register(
    id="Isaac-Biped-Custom-v0",
    entry_point="isaaclab.envs:DirectRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.biped_env_cfg:CustomBipedEnvCfg",
        # Robomimic 配置入口點
        "robomimic_bc_cfg_entry_point": f"{agents.__name__}:robomimic/bc_rnn_low_dim.json",
    },
)
```

### 步驟 3: 創建 Robomimic 配置文件

創建 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/agents/robomimic/bc_rnn_low_dim.json`:

```json
{
    "algo_name": "bc",
    "experiment": {
        "name": "bc_rnn_low_dim_custom_biped",
        "validate": true,
        "logging": {
            "terminal_output_to_txt": true,
            "log_tb": true
        },
        "save": {
            "enabled": true,
            "every_n_seconds": null,
            "every_n_epochs": 50,
            "epochs": [],
            "on_best_validation": true,
            "on_best_rollout_return": false,
            "on_best_rollout_success_rate": false
        },
        "epoch_every_n_steps": 100,
        "env": null,
        "additional_envs": null,
        "render": false,
        "render_video": false,
        "rollout": {
            "enabled": false
        }
    },
    "train": {
        "data": null,
        "num_data_workers": 4,
        "hdf5_cache_mode": "all",
        "hdf5_use_swmr": true,
        "hdf5_normalize_obs": false,
        "hdf5_filter_key": null,
        "hdf5_validation_filter_key": null,
        "seq_length": 10,
        "dataset_keys": [
            "actions"
        ],
        "goal_mode": null,
        "cuda": true,
        "batch_size": 100,
        "num_epochs": 2000,
        "seed": 101
    },
    "algo": {
        "optim_params": {
            "policy": {
                "optimizer_type": "adam",
                "learning_rate": {
                    "initial": 0.001,
                    "decay_factor": 0.1,
                    "epoch_schedule": [],
                    "scheduler_type": "multistep"
                },
                "regularization": {
                    "L2": 0.0
                }
            }
        },
        "loss": {
            "l2_weight": 1.0,
            "l1_weight": 0.0,
            "cos_weight": 0.0
        },
        "actor_layer_dims": [256, 256, 256],
        "gmm": {
            "enabled": false,
            "num_modes": 5,
            "min_std": 0.0001,
            "std_activation": "softplus",
            "low_noise_eval": true
        },
        "rnn": {
            "enabled": true,
            "horizon": 10,
            "hidden_dim": 400,
            "rnn_type": "LSTM",
            "num_layers": 2,
            "open_loop": false,
            "kwargs": {
                "bidirectional": false
            }
        },
        "transformer": {
            "enabled": false
        }
    },
    "observation": {
        "modalities": {
            "obs": {
                "low_dim": [
                    "joint_positions",
                    "joint_velocities",
                    "linear_velocity",
                    "angular_velocity",
                    "quaternion",
                    "foot_contact"
                ],
                "rgb": [],
                "depth": [],
                "scan": []
            }
        }
    }
}
```

### 步驟 4: 創建 agents 目錄結構

```bash
IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/
├── __init__.py
├── biped_env_cfg.py
├── biped_env.py  # 環境實現（如果需要）
└── agents/
    └── robomimic/
        └── bc_rnn_low_dim.json
```

創建 `agents/__init__.py`:

```python
"""Agent configurations for custom biped robot"""
```

### 步驟 5: 準備數據集

確保您的數據集是 HDF5 格式，包含以下結構：

```
dataset.hdf5
├── data/
│   ├── demo_0/
│   │   ├── actions          # (T, action_dim) - 動作序列
│   │   ├── states           # (T, state_dim) - 狀態序列
│   │   └── ...
│   ├── demo_1/
│   └── ...
└── meta/
    └── env_meta             # 環境元數據
```

**注意：** 數據集應由 `isaac_lab_collector.py` 或 `collect_sim_data.py` 生成，然後轉換為 HDF5 格式。

### 步驟 6: 運行訓練

```bash
# 使用自定義機器人訓練
isaaclab.bat -p IsaacLab/scripts/imitation_learning/robomimic/train.py \
    --task Isaac-Biped-Custom-v0 \
    --algo bc \
    --dataset ./biped_robot_data/dataset.hdf5 \
    --log_dir robomimic \
    --epochs 1000
```

## 完整文件結構示例

```
IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/
├── __init__.py                    # 任務註冊
├── biped_env_cfg.py               # 環境配置（使用 robot.usda）
├── biped_env.py                   # 環境實現（可選）
└── agents/
    ├── __init__.py
    └── robomimic/
        ├── bc_rnn_low_dim.json    # BC 配置
        └── bc.json                 # 簡單 BC 配置（可選）
```

## 關鍵配置說明

### 1. 機器人 USD 路徑配置

```python
# 在 biped_env_cfg.py 中
CUSTOM_ROBOT_USD_PATH = Path(__file__).parent.parent.parent.parent.parent.parent.parent / "Robot.usd"

# 或者使用絕對路徑
CUSTOM_ROBOT_USD_PATH = Path("D:/code/Research/Isaac-GR00T/Robot.usd")
```

### 2. 關節配置

```python
# 如果您的機器人有特定關節名稱，可以精確指定
actuators={
    "legs": ImplicitActuatorCfg(
        joint_names_expr=["left_hip.*", "right_hip.*", "left_knee.*", "right_knee.*"],
        stiffness=100.0,
        damping=10.0
    ),
    "arms": ImplicitActuatorCfg(
        joint_names_expr=["left_shoulder.*", "right_shoulder.*"],
        stiffness=50.0,
        damping=5.0
    )
}
```

### 3. 觀察空間配置

根據您的 `robot.usda` 實際結構調整觀察空間：

```python
# 如果機器人有 18 個關節
obs_space = {
    "joint_positions": 18,      # 關節位置
    "joint_velocities": 18,     # 關節速度
    "linear_velocity": 3,       # 線性速度
    "angular_velocity": 3,      # 角速度
    "quaternion": 4,            # 方向四元數
    "foot_contact": 2           # 腳部接觸
}
# 總計: 48 維
```

## 常見問題

### Q1: 如何確認機器人關節名稱？

```python
# 在環境初始化後打印
robot = scene["robot"]
print("關節名稱:", robot.joint_names)
print("關節數量:", len(robot.joint_names))
```

### Q2: 數據集格式不匹配？

確保數據集的觀察和動作維度與環境配置一致：

```python
# 檢查數據集
import h5py
with h5py.File("dataset.hdf5", "r") as f:
    demo = f["data/demo_0"]
    print("動作形狀:", demo["actions"].shape)
    print("狀態形狀:", demo["states"].shape)
```

### Q3: 如何調試環境配置？

使用交互式腳本測試：

```python
# test_biped_env.py
from isaaclab.app import AppLauncher
app_launcher = AppLauncher(headless=False)
simulation_app = app_launcher.app

import gymnasium as gym
import isaaclab_tasks  # 註冊任務

env = gym.make("Isaac-Biped-Custom-v0")
obs = env.reset()
print("觀察空間:", obs)
env.close()
```

## 完整訓練命令示例

### PowerShell 語法（Windows）

```powershell
# 1. 收集數據（使用自定義機器人）
isaaclab.bat -p scripts/isaac_lab_collector.py `
    --urdf Robot.usd `
    --episodes 50 `
    --length 200 `
    --output ./biped_custom_data `
    --enable_cameras

# 或者使用單行命令（推薦）
isaaclab.bat -p scripts/isaac_lab_collector.py --urdf Robot.usd --episodes 50 --length 200 --output ./biped_custom_data --enable_cameras

# 2. 轉換數據為 HDF5
python scripts/convert_to_hdf5.py --input_dir ./biped_custom_data --output ./biped_custom_data/dataset.hdf5

# 3. 訓練模型（使用反引號續行）
isaaclab.bat -p IsaacLab/scripts/imitation_learning/robomimic/train.py `
    --task Isaac-Biped-Custom-v0 `
    --algo bc `
    --dataset ./biped_custom_data/dataset.hdf5 `
    --log_dir robomimic `
    --epochs 1000 `
    --normalize_training_actions

# 或者使用單行命令（推薦）
isaaclab.bat -p IsaacLab/scripts/imitation_learning/robomimic/train.py --task Isaac-Biped-Custom-v0 --algo bc --dataset ./biped_custom_data/dataset.hdf5 --log_dir robomimic --epochs 1000 --normalize_training_actions
```

### Bash 語法（Linux/Mac）

```bash
# 1. 收集數據（使用自定義機器人）
./isaaclab.sh -p scripts/isaac_lab_collector.py \
    --urdf Robot.usd \
    --episodes 50 \
    --length 200 \
    --output ./biped_custom_data \
    --enable_cameras

# 2. 轉換數據為 HDF5
python scripts/convert_to_hdf5.py \
    --input_dir ./biped_custom_data \
    --output ./biped_custom_data/dataset.hdf5

# 3. 訓練模型
./isaaclab.sh -p IsaacLab/scripts/imitation_learning/robomimic/train.py \
    --task Isaac-Biped-Custom-v0 \
    --algo bc \
    --dataset ./biped_custom_data/dataset.hdf5 \
    --log_dir robomimic \
    --epochs 1000 \
    --normalize_training_actions
```

**注意：** PowerShell 使用反引號 `` ` `` 作為續行符，而不是反斜杠 `\`。

## 下一步

訓練完成後，可以使用之前創建的 `convert_bc_to_rsl_rl.py` 將模型轉換為 RSL-RL 格式進行強化學習微調。
