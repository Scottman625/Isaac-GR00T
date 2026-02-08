# 指令制約訓練實施指南

本指南提供具體的代碼修改步驟，幫助您將 `train.txt` 中的建議應用到現有環境中。

## 🎯 目標

將當前的雙足機器人環境從「固定目標姿勢」轉換為「指令制約統一策略」，實現：
- 靜止站立：指令 `[0, 0, 0, 正常高度]`
- 靜止深蹲：指令 `[0, 0, 0, 較低高度]`
- 往前走動：指令 `[1.0, 0, 0, 正常高度]`
- 走動急停：指令瞬間變更為 `[0, 0, 0, 正常高度]`

---

## 📝 步驟 1：修改環境配置

### 1.1 編輯 `biped_env_cfg.py`

在 `BipedEnvCfg` 類中添加以下配置：

```python
@configclass
class BipedEnvCfg(DirectRLEnvCfg):
    # ... 現有配置保持不變 ...
    
    # ============ 新增：指令系統配置 ============
    # 速度指令範圍 (m/s 或 rad/s)
    command_lin_vel_x_range: tuple = (-1.0, 1.0)      # 前後速度
    command_lin_vel_y_range: tuple = (-0.5, 0.5)      # 左右速度
    command_ang_vel_z_range: tuple = (-1.0, 1.0)     # 旋轉速度
    
    # 高度指令範圍 (m)
    command_height_range: tuple = (0.6, 0.9)          # 目標高度
    
    # 指令重採樣時間範圍 (秒)
    command_resampling_time_range: tuple = (5.0, 10.0)
    
    # 靜止環境比例（指令為 0 的環境比例，用於課程學習）
    rel_standing_envs: float = 0.1
    
    # 是否啟用指令系統
    enable_commands: bool = True
    
    # ============ 新增：速度追蹤獎勵權重 ============
    reward_lin_vel_tracking_scale: float = 2.0       # 線性速度追蹤權重
    reward_ang_vel_tracking_scale: float = 1.5       # 角速度追蹤權重
    reward_height_tracking_scale: float = 1.5         # 高度追蹤權重
    
    # 懲罰項權重
    penalty_lin_vel_z_scale: float = 0.5             # 垂直速度懲罰
    penalty_ang_vel_xy_scale: float = 0.3            # 身體傾斜懲罰
    penalty_energy_scale: float = 0.01                # 能量消耗懲罰
    penalty_action_rate_scale: float = 0.1          # 動作變化率懲罰
    reward_foot_air_time_scale: float = 0.1          # 腳部空中時間獎勵
```

---

## 📝 步驟 2：修改環境實現

### 2.1 在 `biped_env.py` 的 `__init__` 中添加指令變數

找到 `__init__` 方法，在現有變數初始化後添加：

```python
def __init__(self, cfg: BipedEnvCfg, render_mode: str | None = None, **kwargs):
    super().__init__(cfg, render_mode, **kwargs)
    
    # ... 現有初始化代碼 ...
    
    # ============ 新增：指令系統初始化 ============
    # 當前指令：[v_x, v_y, omega_z, h_target]
    self.commands = torch.zeros(
        self.num_envs, 4, device=self.device, dtype=torch.float32
    )
    
    # 指令重採樣計時器
    self.command_resample_timer = torch.zeros(
        self.num_envs, device=self.device
    )
    
    # 目標高度（從配置的初始高度開始）
    initial_height = self.robot.data.root_pos_w[:, 2].mean().item()
    self.target_height = torch.ones(
        self.num_envs, device=self.device
    ) * initial_height
    
    # 腳部空中時間追蹤（用於獎勵計算）
    self.foot_air_time = torch.zeros(
        self.num_envs, 2, device=self.device
    )  # [left, right]
```

### 2.2 添加指令生成方法

在 `biped_env.py` 中添加新方法：

```python
def _generate_commands(self, env_ids: torch.Tensor):
    """生成新的速度指令和高度指令
    
    Args:
        env_ids: 需要生成指令的環境 ID
    """
    if not self.cfg.enable_commands:
        # 如果未啟用指令，所有指令設為 0
        self.commands[env_ids] = 0.0
        return
    
    num_envs = len(env_ids)
    
    # 決定哪些環境應該靜止（rel_standing_envs 比例）
    standing_mask = torch.rand(num_envs, device=self.device) < self.cfg.rel_standing_envs
    
    # 生成速度指令
    v_x = torch.zeros(num_envs, device=self.device)
    v_y = torch.zeros(num_envs, device=self.device)
    omega_z = torch.zeros(num_envs, device=self.device)
    
    # 非靜止環境生成隨機速度
    moving_mask = ~standing_mask
    if moving_mask.any():
        v_x[moving_mask] = torch.rand(
            moving_mask.sum(), device=self.device
        ) * (self.cfg.command_lin_vel_x_range[1] - self.cfg.command_lin_vel_x_range[0]) + self.cfg.command_lin_vel_x_range[0]
        
        v_y[moving_mask] = torch.rand(
            moving_mask.sum(), device=self.device
        ) * (self.cfg.command_lin_vel_y_range[1] - self.cfg.command_lin_vel_y_range[0]) + self.cfg.command_lin_vel_y_range[0]
        
        omega_z[moving_mask] = torch.rand(
            moving_mask.sum(), device=self.device
        ) * (self.cfg.command_ang_vel_z_range[1] - self.cfg.command_ang_vel_z_range[0]) + self.cfg.command_ang_vel_z_range[0]
    
    # 生成高度指令（所有環境都可能有高度變化）
    h_target = torch.rand(num_envs, device=self.device) * (
        self.cfg.command_height_range[1] - self.cfg.command_height_range[0]
    ) + self.cfg.command_height_range[0]
    
    # 更新指令
    self.commands[env_ids, 0] = v_x
    self.commands[env_ids, 1] = v_y
    self.commands[env_ids, 2] = omega_z
    self.target_height[env_ids] = h_target
```

### 2.3 修改 `_reset_idx` 方法

找到 `_reset_idx` 方法，在重置邏輯末尾添加：

```python
def _reset_idx(self, env_ids: torch.Tensor):
    # ... 現有重置邏輯 ...
    
    # ============ 新增：重置指令 ============
    # 重置指令計時器
    self.command_resample_timer[env_ids] = torch.rand(
        len(env_ids), device=self.device
    ) * (
        self.cfg.command_resampling_time_range[1] - self.cfg.command_resampling_time_range[0]
    ) + self.cfg.command_resampling_time_range[0]
    
    # 生成新指令
    self._generate_commands(env_ids)
    
    # 重置腳部空中時間
    self.foot_air_time[env_ids] = 0.0
```

### 2.4 修改 `_pre_physics_step` 方法

找到 `_pre_physics_step` 方法，在開頭添加指令重採樣邏輯：

```python
def _pre_physics_step(self, actions: torch.Tensor):
    """在物理步驟之前處理動作"""
    
    # ============ 新增：指令重採樣 ============
    # 減少計時器
    self.command_resample_timer -= self.step_dt
    
    # 找出需要重採樣的環境
    resample_mask = self.command_resample_timer <= 0
    if resample_mask.any():
        env_ids = torch.where(resample_mask)[0]
        # 重置計時器
        self.command_resample_timer[env_ids] = torch.rand(
            len(env_ids), device=self.device
        ) * (
            self.cfg.command_resampling_time_range[1] - self.cfg.command_resampling_time_range[0]
        ) + self.cfg.command_resampling_time_range[0]
        # 生成新指令
        self._generate_commands(env_ids)
    
    # ... 現有動作處理邏輯 ...
```

### 2.5 修改 `_get_observations` 方法

找到 `_get_observations` 方法，修改觀察向量構建：

```python
def _get_observations(self) -> dict:
    """獲取觀測值"""
    # ... 現有觀察值獲取邏輯 ...
    
    # 獲取實際速度（身體座標系）
    root_lin_vel_b = self.robot.data.root_lin_vel_b
    root_ang_vel_b = self.robot.data.root_ang_vel_w
    
    # 構建觀測向量（添加指令和實際速度）
    obs = torch.cat(
        [
            roll.unsqueeze(-1),           # 1
            pitch.unsqueeze(-1),          # 1
            joint_angles,                 # N
            self.joint_velocities,        # N
            target_error,                 # N
            self.last_action,             # N
            ang_vel,                      # 3
            l_contact.unsqueeze(-1),      # 1
            r_contact.unsqueeze(-1),      # 1
            # ============ 新增 ============
            root_lin_vel_b,               # 3 (實際線性速度，身體座標系)
            root_ang_vel_b,               # 3 (實際角速度)
            self.commands,                # 4 (指令：[v_x, v_y, omega_z, h_target])
            # ============ 新增結束 ============
        ],
        dim=-1,
    )
    
    # 更新 observation_space 維度
    # 舊維度：2 + 4*N + 5
    # 新維度：2 + 4*N + 5 + 3 + 3 + 4 = 2 + 4*N + 15
    # 需要更新 self.cfg.observation_space（但這會在運行時自動計算）
    
    return {"policy": obs}
```

### 2.6 修改 `_get_rewards` 方法

找到 `_get_rewards` 方法，添加速度追蹤獎勵：

```python
def _get_rewards(self) -> torch.Tensor:
    """計算獎勵"""
    # ... 現有獎勵計算 ...
    
    # ============ 新增：速度追蹤獎勵 ============
    # 獲取實際速度（身體座標系）
    root_lin_vel_b = self.robot.data.root_lin_vel_b
    root_ang_vel_b = self.robot.data.root_ang_vel_w
    
    # 指令速度
    cmd_v_x = self.commands[:, 0]
    cmd_v_y = self.commands[:, 1]
    cmd_omega_z = self.commands[:, 2]
    
    # 線性速度追蹤誤差（只追蹤 x, y，不追蹤 z）
    lin_vel_error = torch.sqrt(
        (root_lin_vel_b[:, 0] - cmd_v_x) ** 2 +
        (root_lin_vel_b[:, 1] - cmd_v_y) ** 2
    )
    reward_lin_vel_tracking = self.cfg.reward_lin_vel_tracking_scale * torch.exp(-5.0 * lin_vel_error)
    
    # 角速度追蹤誤差（只追蹤 z 軸旋轉）
    ang_vel_error = torch.abs(root_ang_vel_b[:, 2] - cmd_omega_z)
    reward_ang_vel_tracking = self.cfg.reward_ang_vel_tracking_scale * torch.exp(-3.0 * ang_vel_error)
    
    # ============ 新增：高度追蹤獎勵 ============
    current_height = self.robot.data.root_pos_w[:, 2]
    height_error = torch.abs(current_height - self.target_height)
    reward_height_tracking = self.cfg.reward_height_tracking_scale * torch.exp(-10.0 * height_error)
    
    # ============ 新增：懲罰垂直速度 ============
    penalty_lin_vel_z = -self.cfg.penalty_lin_vel_z_scale * torch.abs(root_lin_vel_b[:, 2])
    
    # ============ 新增：懲罰身體傾斜 ============
    penalty_ang_vel_xy = -self.cfg.penalty_ang_vel_xy_scale * torch.norm(
        root_ang_vel_b[:, :2], dim=-1
    )
    
    # ============ 新增：能量消耗懲罰 ============
    # 使用關節速度的平方作為能量消耗的近似
    penalty_energy = -self.cfg.penalty_energy_scale * torch.sum(
        self.joint_velocities ** 2, dim=-1
    )
    
    # ============ 新增：動作變化率懲罰 ============
    if self.last_action is not None:
        action_rate = torch.norm(
            self.last_action - obs[:, joint_start_idx + 3 * n_joints : joint_start_idx + 4 * n_joints],
            dim=-1
        )
        penalty_action_rate = -self.cfg.penalty_action_rate_scale * action_rate
    else:
        penalty_action_rate = torch.zeros(self.num_envs, device=self.device)
    
    # ============ 新增：腳部空中時間獎勵 ============
    # 更新空中時間
    self.foot_air_time[:, 0] = torch.where(
        l_contact > 0, 0.0, self.foot_air_time[:, 0] + self.step_dt
    )
    self.foot_air_time[:, 1] = torch.where(
        r_contact > 0, 0.0, self.foot_air_time[:, 1] + self.step_dt
    )
    
    # 獎勵（但只在移動時）
    moving_mask = torch.sqrt(cmd_v_x ** 2 + cmd_v_y ** 2) > 0.1
    reward_foot_air_time = torch.where(
        moving_mask,
        self.cfg.reward_foot_air_time_scale * torch.sum(self.foot_air_time, dim=-1),
        torch.zeros(self.num_envs, device=self.device)
    )
    
    # ============ 總獎勵 ============
    total_reward = (
        reward_survival
        + reward_pose
        + reward_upright
        + reward_contact
        + penalty_joint_vel
        + penalty_action_diff
        + penalty_torso_vel
        + reward_foot_alignment
        + state_bonus
        # ============ 新增獎勵項 ============
        + reward_lin_vel_tracking      # ⭐⭐⭐⭐⭐ (高優先級)
        + reward_ang_vel_tracking      # ⭐⭐⭐⭐
        + reward_height_tracking      # ⭐⭐⭐⭐
        + penalty_lin_vel_z           # ⭐⭐⭐ (負分)
        + penalty_ang_vel_xy           # ⭐⭐⭐ (負分)
        + penalty_energy               # ⭐⭐ (負分)
        + penalty_action_rate          # ⭐⭐⭐ (負分)
        + reward_foot_air_time         # ⭐⭐
        # ============ 新增結束 ============
    )
    
    return total_reward
```

---

## 🧪 步驟 3：測試驗證

### 3.1 創建測試腳本

創建 `scripts/test_command_system.py`：

```python
"""測試指令系統是否正常工作"""

import torch
from biped_env_cfg import BipedFeetInPlaceEnvCfg
from biped_env import BipedEnv

def test_command_system():
    cfg = BipedFeetInPlaceEnvCfg()
    cfg.enable_commands = True
    cfg.num_envs = 4  # 少量環境用於測試
    
    env = BipedEnv(cfg)
    
    print("測試指令生成...")
    env.reset()
    
    print(f"初始指令形狀: {env.commands.shape}")
    print(f"初始指令範例: {env.commands[0]}")
    print(f"目標高度: {env.target_height[0].item():.3f}")
    
    # 運行幾個步驟
    for i in range(10):
        actions = torch.randn(cfg.num_envs, cfg.action_space)
        obs, rewards, dones, info = env.step(actions)
        
        if i % 5 == 0:
            print(f"\n步驟 {i}:")
            print(f"  指令: {env.commands[0].cpu().numpy()}")
            print(f"  實際速度: {env.robot.data.root_lin_vel_b[0].cpu().numpy()}")
            print(f"  觀察空間維度: {obs['policy'].shape}")
    
    print("\n✅ 指令系統測試完成！")

if __name__ == "__main__":
    test_command_system()
```

### 3.2 運行測試

```bash
.\isaaclab.bat -p scripts/test_command_system.py
```

---

## 🚀 步驟 4：開始訓練

### 4.1 使用修改後的環境訓練

```bash
.\isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Biped-FeetInPlace-v0 \
    --headless \
    --num_envs 4096
```

### 4.2 監控訓練

觀察以下指標：
- **速度追蹤誤差**：應該隨訓練逐漸降低
- **高度追蹤誤差**：應該保持在較低水平
- **Episode 長度**：應該逐漸增加
- **獎勵值**：應該逐漸提升

---

## 📊 預期效果

實施後，您應該看到：

1. **靜止站立**：當指令為 `[0, 0, 0, 0.8]` 時，機器人保持穩定站立
2. **靜止深蹲**：當指令為 `[0, 0, 0, 0.6]` 時，機器人降低高度並保持平衡
3. **往前走動**：當指令為 `[1.0, 0, 0, 0.8]` 時，機器人向前移動
4. **走動急停**：當指令從 `[1.0, 0, 0, 0.8]` 突然變為 `[0, 0, 0, 0.8]` 時，機器人能夠平穩停下

---

## ⚠️ 常見問題

### Q1: 觀察空間維度不匹配
**A**: 確保更新了 `_get_observations()` 中的觀察向量構建，新維度應該是 `2 + 4*N + 15`（N 是關節數）。

### Q2: 速度追蹤不準確
**A**: 
- 檢查 `root_lin_vel_b` 是否正確（身體座標系）
- 調整 `reward_lin_vel_tracking_scale` 權重
- 檢查指令範圍是否合理

### Q3: 機器人無法移動
**A**:
- 檢查 `enable_commands` 是否為 `True`
- 檢查指令生成邏輯是否正確
- 確認速度追蹤獎勵權重足夠高

---

## 📝 下一步

完成基礎實施後，可以考慮：

1. **課程學習**：實施域隨機化（推力、摩擦、質量）
2. **崎嶇地形**：添加地形生成和高度掃描
3. **Sim-to-Real**：添加執行器網路和延遲模擬

詳細步驟請參考 `docs/TRAINING_PIPELINE_PLAN.md`。
