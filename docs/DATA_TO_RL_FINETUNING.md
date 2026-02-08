# 從數據收集到強化學習微調完整指南

本指南說明如何將 `isaac_lab_collector.py` 收集的數據用於模仿學習訓練，然後進行強化學習微調。

## 流程概述

### 完整流程（從數據開始）

```
數據收集 → 格式轉換 → 模仿學習 (BC) → 模型轉換 → 強化學習微調 (RL)
    ↓           ↓            ↓              ↓              ↓
LeRobot     HDF5      Robomimic      RSL-RL格式      PPO/其他RL算法
格式      格式        訓練BC模型      檢查點轉換      微調訓練
```

### 快速流程（已有 BC 模型）

如果您已經有訓練好的 BC 模型（`.pth` 文件），可以跳過 BC 訓練步驟：

```
已有BC模型 → 模型轉換 → 強化學習微調 (RL)
    ↓            ↓              ↓
.pth文件    RSL-RL格式      PPO/其他RL算法
           檢查點轉換      微調訓練
```

**重要說明：**
- **HDF5 是數據格式**，用於訓練 BC 模型，不能用於直接進行 RL 微調
- **BC 模型（.pth）** 是訓練好的策略網絡，需要轉換為 RSL-RL 格式才能用於 RL 微調
- **RL 微調** 需要從預訓練模型（檢查點）開始，不能直接從 HDF5 數據開始

## 步驟 1: 檢查收集的數據

首先確認數據格式和內容：

```powershell
# 檢查數據目錄結構
ls biped_long_run_headless/data/chunk-000/
ls biped_long_run_headless/meta/
ls biped_long_run_headless/videos/chunk-000/observation.images.ego_view/

# 查看數據統計
cat biped_long_run_headless/meta/info.json
```

**預期結構：**
```
biped_long_run_headless/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet
│       ├── episode_000001.parquet
│       └── ...
├── videos/
│   └── chunk-000/
│       └── observation.images.ego_view/
│           ├── episode_000000.mp4
│           └── ...
└── meta/
    ├── info.json
    ├── episodes.jsonl
    └── tasks.jsonl
```

## 步驟 2: 轉換數據格式（LeRobot → HDF5）

將 LeRobot 格式（parquet + videos）轉換為 Robomimic 可用的 HDF5 格式：

### 標準格式（通用）

```powershell
# 使用轉換腳本
python scripts/convert_to_hdf5.py `
    --input_dir ./biped_long_run_headless `
    --output ./biped_long_run_headless/dataset.hdf5
```

### 自定義環境格式（biped_env.py）

如果您使用 `biped_env.py` 和 `biped_env_cfg.py` 定義的自定義環境，需要轉換觀察格式：

```powershell
# 轉換為 biped_env 格式（需要指定關節數量）
python scripts/convert_to_hdf5.py `
    --input_dir ./biped_long_run_headless `
    --output ./biped_long_run_headless/dataset.hdf5 `
    --num_joints 12 `
    --target_pose_file biped_env_cfg.py `
    --convert_to_biped_env_format
```

**參數說明：**
- `--input_dir`: LeRobot 格式數據目錄（包含 `data/`, `videos/`, `meta/`）
- `--output`: 輸出的 HDF5 文件路徑
- `--num_joints`: 關節數量（用於格式轉換）
- `--target_pose_file`: 目標姿勢配置文件（例如 `biped_env_cfg.py`）
- `--convert_to_biped_env_format`: 轉換為 `biped_env.py` 的觀察格式

**轉換過程會：**
1. 讀取所有 parquet 文件
2. 提取觀察（observation.state）和動作（action）
3. 如果使用 `--convert_to_biped_env_format`：
   - 將四元數轉換為 roll, pitch
   - 添加目標誤差（target_error）
   - 添加上一個動作（last_action）
   - 調整接觸感測器格式
4. 轉換為 Robomimic 標準 HDF5 格式

**詳細說明：** 見 `docs/CUSTOM_BIPED_RL_FINETUNING.md`

## 步驟 3: 訓練模仿學習模型（Behavior Cloning）

> **注意：** 如果您已經有訓練好的 BC 模型（`.pth` 文件），可以**跳過此步驟**，直接進行步驟 4（模型轉換）。

使用 Robomimic 訓練 BC 模型：

```powershell
# 進入 IsaacLab 目錄
cd IsaacLab

# 訓練 BC 模型（使用自定義雙足機器人任務）
.\isaaclab.bat -p scripts/imitation_learning/robomimic/train.py `
    --task Isaac-Biped-Custom-v0 `
    --algo bc `
    --dataset ../biped_long_run_headless/dataset.hdf5 `
    --log_dir ../logs/robomimic/biped_bc `
    --epochs 1000 `
    --normalize_training_actions

# 或者使用內建任務（如果已註冊）
.\isaaclab.bat -p scripts/imitation_learning/robomimic/train.py `
    --task Isaac-Biped-FeetInPlace-v0 `
    --algo bc `
    --dataset ../biped_long_run_headless/dataset.hdf5 `
    --log_dir ../logs/robomimic/biped_bc `
    --epochs 1000
```

**關鍵參數：**
- `--task`: 任務名稱（需與數據收集時的環境匹配）
- `--algo`: 算法（`bc` = Behavior Cloning）
- `--dataset`: HDF5 數據集路徑
- `--log_dir`: 模型和日誌保存目錄
- `--epochs`: 訓練輪數
- `--normalize_training_actions`: 標準化動作（推薦）

**訓練完成後，模型會保存在：**
```
logs/robomimic/biped_bc/
├── models/
│   └── model_epoch_1000.pth  # 最終模型
├── train.log
└── config.json
```

## 步驟 4: 轉換模型格式（BC → RSL-RL）

將 BC 模型（`.pth` 文件）轉換為 RSL-RL 可用的檢查點格式（`.pt` 文件）：

> **重要：** 此步驟需要 BC 模型文件（`.pth`），而不是 HDF5 數據文件。HDF5 是數據格式，不能用於直接進行 RL 微調。

```powershell
# 返回項目根目錄
cd ..

# 轉換模型
python scripts/convert_bc_to_rsl_rl.py `
    --bc_model_path ./logs/robomimic/biped_bc/models/model_epoch_1000.pth `
    --output_path ./logs/rsl_rl/biped_pretrained/model_0.pt `
    --obs_dim 47 `
    --action_dim 18 `
    --hidden_dims 256 256 256
```

**參數說明：**
- `--bc_model_path`: BC 模型路徑
- `--output_path`: 輸出的 RSL-RL 檢查點路徑（需包含 `model_0.pt` 文件名）
- `--obs_dim`: 觀察空間維度
  - 對於雙足機器人：`joint_pos (18) + joint_vel (18) + linear_vel (3) + angular_vel (3) + quat (4) + foot_contact (2) = 48`
  - 或根據實際環境調整
- `--action_dim`: 動作空間維度（機器人關節數，通常為 18）
- `--hidden_dims`: 網絡隱藏層維度（需與 BC 模型配置匹配）

**重要：** 確保 `obs_dim` 和 `action_dim` 與您的環境匹配。檢查方法：

```python
# 檢查數據維度
import h5py
with h5py.File('biped_long_run_headless/dataset.hdf5', 'r') as f:
    demo = f['data/demo_0']
    print("觀察形狀:", demo['obs/state'].shape)
    print("動作形狀:", demo['actions'].shape)
```

## 步驟 5: 強化學習微調

使用 RSL-RL 進行微調。**RL 微調需要從預訓練模型（檢查點）開始**，不能直接從 HDF5 數據開始。

> **重要：** 
> - RL 微調需要預訓練的模型檢查點（`.pt` 文件），不能直接使用 HDF5 數據
> - HDF5 數據僅用於訓練 BC 模型，不能直接用於 RL 訓練
> - 如果您想從頭開始訓練 RL（不使用預訓練模型），可以跳過步驟 3-4，直接進行 RL 訓練（但效果可能較差）

使用 RSL-RL 進行微調：

```powershell
# 進入 IsaacLab 目錄
cd IsaacLab

# 從預訓練模型開始微調
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-Custom-v0 `
    --resume `
    --load_run biped_pretrained `
    --checkpoint model_0.pt `
    --headless `
    --num_envs 4096 `
    --max_iterations 1000
```

**關鍵參數：**
- `--task`: 任務名稱（需與 BC 訓練時一致）
- `--resume`: 啟用從檢查點恢復訓練
- `--load_run`: 運行目錄名稱（對應 `--output_path` 的父目錄，如 `biped_pretrained`）
- `--checkpoint`: 檢查點文件名（如 `model_0.pt`）
- `--headless`: 無界面模式（訓練時推薦）
- `--num_envs`: 並行環境數量（越多訓練越快，但需要更多 GPU 內存）
- `--max_iterations`: 最大訓練迭代次數

**檢查點路徑結構：**
```
logs/rsl_rl/
└── biped_pretrained/          # --load_run 對應的目錄
    └── model_0.pt              # --checkpoint 對應的文件
```

## 從已有 BC 模型開始（跳過 BC 訓練）

如果您已經有訓練好的 BC 模型，可以跳過步驟 3（BC 訓練），直接進行模型轉換和 RL 微調：

```powershell
# 1. 轉換模型格式（從已有的 BC 模型）
python scripts/convert_bc_to_rsl_rl.py `
    --bc_model_path ./logs/robomimic/biped_bc/models/model_epoch_1000.pth `
    --output_path ./logs/rsl_rl/biped_pretrained/model_0.pt `
    --obs_dim 55 `
    --action_dim 12 `
    --hidden_dims 256 256 256

# 2. RL 微調（從轉換後的檢查點開始）
cd IsaacLab
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-Custom-v0 `
    --resume `
    --load_run biped_pretrained `
    --checkpoint model_0.pt `
    --headless `
    --num_envs 4096 `
    --max_iterations 1000
```

## 完整自動化流程

使用 `finetune_with_rl.py` 腳本自動化整個流程（步驟 4 + 5）：

```powershell
python scripts/finetune_with_rl.py `
    --bc_model_path ./logs/robomimic/biped_bc/models/model_epoch_1000.pth `
    --output_dir ./logs/rsl_rl/biped_pretrained `
    --obs_dim 47 `
    --action_dim 18 `
    --task Isaac-Biped-Custom-v0 `
    --num_envs 4096 `
    --max_iterations 1000 `
    --headless
```

## 網絡結構匹配

**重要：** 確保 RSL-RL 的網絡結構與 BC 模型匹配。

### 檢查 BC 模型結構

```python
import torch

# 加載 BC 模型
bc_model = torch.load('./logs/robomimic/biped_bc/models/model_epoch_1000.pth', map_location='cpu')
print("模型鍵:", bc_model.keys())

# 查看網絡結構
if 'model' in bc_model:
    model = bc_model['model']
    print("網絡結構:", model)
    
# 查看配置
if 'config' in bc_model:
    config = bc_model['config']
    print("隱藏層:", config.get('algo', {}).get('actor', {}).get('net', {}).get('common', {}).get('mlp_layer_dims'))
```

### 配置 RSL-RL 網絡

在 RSL-RL 配置文件中（通常在 `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/biped/agents/rsl_rl/`），確保網絡結構匹配：

```python
# 示例：確保 actor 網絡結構與 BC 模型匹配
actor_cfg = {
    "net": {
        "common": {
            "mlp_layer_dims": [256, 256, 256]  # 需與 BC 模型匹配
        }
    }
}
```

## 常見問題排查

### 0. HDF5 數據能否直接用於 RL 微調？

**問題：** 能否跳過 BC 訓練，直接使用 HDF5 數據進行 RL 微調？

**答案：** **不能**。原因：
1. **RL 需要策略網絡**：RL 算法（如 PPO）需要一個初始化的策略網絡（神經網絡），而不是原始數據
2. **HDF5 是數據格式**：HDF5 包含的是示範數據（觀察-動作對），不是訓練好的模型
3. **BC 模型是策略網絡**：BC 訓練會從數據中學習一個策略網絡（`.pth` 文件），這個網絡才是 RL 微調的起點

**正確流程：**
- 選項 A（推薦）：數據 → BC 訓練 → 模型轉換 → RL 微調
- 選項 B：已有 BC 模型 → 模型轉換 → RL 微調
- 選項 C（不推薦）：從頭開始 RL 訓練（不使用預訓練模型）

**如果沒有 BC 模型，想直接進行 RL 訓練：**
```powershell
# 從頭開始 RL 訓練（不使用預訓練模型）
cd IsaacLab
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py `
    --task Isaac-Biped-FeetInPlace-Custom-v0 `
    --headless `
    --num_envs 4096 `
    --max_iterations 1000
# 注意：不使用 --resume, --load_run, --checkpoint 參數
```

### 1. 觀察/動作維度不匹配

**錯誤：** `RuntimeError: size mismatch`

**解決：**
1. 檢查數據集的實際維度：
   ```python
   import h5py
   with h5py.File('biped_long_run_headless/dataset.hdf5', 'r') as f:
       demo = f['data/demo_0']
       print("觀察:", demo['obs/state'].shape)
       print("動作:", demo['actions'].shape)
   ```
2. 更新 `--obs_dim` 和 `--action_dim` 參數

### 2. 模型結構不匹配

**錯誤：** `KeyError 或權重形狀不匹配`

**解決：**
1. 檢查 BC 模型的網絡結構
2. 確保 `--hidden_dims` 與 BC 模型配置匹配
3. 檢查 RSL-RL 配置文件中的網絡結構

### 3. 檢查點路徑錯誤

**錯誤：** `FileNotFoundError: model_0.pt`

**解決：**
1. 確認 `--load_run` 對應的目錄存在
2. 確認 `--checkpoint` 文件名正確
3. 檢查路徑結構：
   ```
   logs/rsl_rl/{load_run}/{checkpoint}
   ```

### 4. 任務未註冊

**錯誤：** `gym.error.UnregisteredEnv`

**解決：**
1. 確保已創建並註冊自定義任務（見 `ROBOMIMIC_TRAIN_GUIDE.md`）
2. 或使用內建任務（如 `Isaac-Biped-FeetInPlace-v0`）

## 監控訓練進度

### BC 訓練監控

```powershell
# 查看訓練日誌
cat logs/robomimic/biped_bc/train.log

# 使用 TensorBoard（如果可用）
tensorboard --logdir logs/robomimic/biped_bc
```

### RL 微調監控

```powershell
# 查看訓練日誌
cat logs/rsl_rl/biped_pretrained/progress.csv

# 使用 TensorBoard
tensorboard --logdir logs/rsl_rl/biped_pretrained
```

## 評估訓練結果

### 評估 BC 模型

```powershell
cd IsaacLab
.\isaaclab.bat -p scripts/imitation_learning/robomimic/eval.py `
    --task Isaac-Biped-Custom-v0 `
    --checkpoint ../logs/robomimic/biped_bc/models/model_epoch_1000.pth `
    --num_rollouts 10
```

### 評估 RL 模型

```powershell
cd IsaacLab
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/play.py `
    --task Isaac-Biped-Custom-v0 `
    --checkpoint ../logs/rsl_rl/biped_pretrained/model_1000.pt
```

或使用您的評估腳本：

```powershell
python eval_isaac.py `
    --model_path ./logs/rsl_rl/biped_pretrained/model_1000.pt `
    --task Isaac-Biped-Custom-v0
```

## 快速開始（自動化腳本）

使用提供的 PowerShell 腳本自動化整個流程：

```powershell
# 使用默認參數
.\scripts\quick_start_rl_finetuning.ps1

# 或自定義參數
.\scripts\quick_start_rl_finetuning.ps1 `
    -DataDir "./biped_long_run_headless" `
    -TaskName "Isaac-Biped-Custom-v0" `
    -ObsDim 47 `
    -ActionDim 18 `
    -BCEpochs 1000 `
    -RLIterations 1000 `
    -NumEnvs 4096
```

## 完整命令示例（手動執行）

如果您想手動執行每個步驟：

```powershell
# 1. 轉換數據格式
python scripts/convert_to_hdf5.py --input_dir ./biped_long_run_headless --output ./biped_long_run_headless/dataset.hdf5

# 2. 訓練 BC 模型
cd IsaacLab
.\isaaclab.bat -p scripts/imitation_learning/robomimic/train.py --task Isaac-Biped-Custom-v0 --algo bc --dataset ../biped_long_run_headless/dataset.hdf5 --log_dir ../logs/robomimic/biped_bc --epochs 1000 --normalize_training_actions

# 3. 轉換模型格式
cd ..
python scripts/convert_bc_to_rsl_rl.py --bc_model_path ./logs/robomimic/biped_bc/models/model_epoch_1000.pth --output_path ./logs/rsl_rl/biped_pretrained/model_0.pt --obs_dim 47 --action_dim 18 --hidden_dims 256 256 256

# 4. RL 微調
cd IsaacLab
.\isaaclab.bat -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Biped-Custom-v0 --resume --load_run biped_pretrained --checkpoint model_0.pt --headless --num_envs 4096 --max_iterations 1000
```

## 下一步

訓練完成後，您可以：
1. 評估模型性能
2. 調整超參數（學習率、網絡結構等）
3. 收集更多數據並重新訓練
4. 嘗試不同的 RL 算法（PPO、SAC 等）

## 流程總結

### 數據格式說明

| 格式 | 用途 | 文件擴展名 | 說明 |
|------|------|-----------|------|
| **LeRobot** | 數據收集 | `.parquet`, `.mp4` | 原始收集的示範數據 |
| **HDF5** | 數據訓練 | `.hdf5` | 轉換後的數據格式，用於訓練 BC 模型 |
| **BC 模型** | 策略網絡 | `.pth` | 訓練好的 Behavior Cloning 模型 |
| **RSL-RL 檢查點** | RL 微調 | `.pt` | 轉換後的模型格式，用於 RL 微調 |

### 流程選項

**選項 A：完整流程（推薦）**
```
數據收集 → HDF5 轉換 → BC 訓練 → 模型轉換 → RL 微調
```

**選項 B：已有 BC 模型（快速）**
```
已有 BC 模型 → 模型轉換 → RL 微調
```

**選項 C：從頭開始 RL（不推薦）**
```
直接 RL 訓練（不使用預訓練模型）
```

## 參考文檔

- `docs/ROBOMIMIC_TRAIN_GUIDE.md` - Robomimic 訓練詳細指南
- `docs/IMITATION_TO_RL_FINETUNING.md` - 模仿學習到 RL 微調指南
- `docs/CUSTOM_BIPED_RL_FINETUNING.md` - 自定義環境微調指南
- `scripts/convert_to_hdf5.py` - 數據格式轉換腳本
- `scripts/convert_bc_to_rsl_rl.py` - 模型轉換腳本
