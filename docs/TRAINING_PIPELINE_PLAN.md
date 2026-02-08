# 雙足機器人訓練流程規劃

根據 `train.txt` 中的工業級訓練建議，本文檔詳細規劃了從當前實現到完整指令制約（Command Conditioning）訓練流程的實施步驟。

## 📋 當前狀態分析

### 現有實現
- ✅ 基礎環境：`BipedEnv` 已實現
- ✅ 觀察空間：包含 roll, pitch, joint_pos, joint_vel, target_error, last_action, ang_vel, contacts
- ✅ 獎勵函數：包含 survival, upright, pose, contact 等獎勵項
- ❌ **缺少**：速度指令（velocity commands）和高度指令（height commands）
- ❌ **缺少**：指令生成器（Command Generator）
- ❌ **缺少**：速度追蹤獎勵（Velocity Tracking Reward）
- ❌ **缺少**：課程學習（Curriculum Learning）機制

---

## 🎯 階段一：添加指令制約系統（Command Conditioning）

### 1.1 修改環境配置 (`biped_env_cfg.py`)

添加指令相關配置：

```python
@configclass
class BipedEnvCfg(DirectRLEnvCfg):
    # ... 現有配置 ...
    
    # ============ 新增：指令配置 ============
    # 速度指令範圍
    command_ranges: dict = {
        "lin_vel_x": (-1.0, 1.0),      # 前後速度 (m/s)
        "lin_vel_y": (-0.5, 0.5),      # 左右速度 (m/s)
        "ang_vel_z": (-1.0, 1.0),      # 旋轉速度 (rad/s)
        "height": (0.6, 0.9),          # 目標高度 (m)
    }
    
    # 指令重採樣時間範圍（秒）
    command_resampling_time_range: tuple = (5.0, 10.0)
    
    # 靜止環境比例（指令為 0 的環境比例）
    rel_standing_envs: float = 0.1
    
    # 是否啟用指令系統
    enable_commands: bool = True
```

### 1.2 修改環境實現 (`biped_env.py`)

#### 步驟 1：添加指令變數和生成器

```python
class BipedEnv(DirectRLEnv):
    def __init__(self, cfg: BipedEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # ... 現有初始化 ...
        
        # ============ 新增：指令系統 ============
        # 當前指令：[v_x, v_y, omega_z, h_target]
        self.commands = torch.zeros(
            self.num_envs, 4, device=self.device, dtype=torch.float32
        )
        
        # 指令重採樣計時器
        self.command_resample_timer = torch.zeros(
            self.num_envs, device=self.device
        )
        
        # 目標高度（從當前配置的初始高度開始）
        self.target_height = torch.ones(
            self.num_envs, device=self.device
        ) * 0.8  # 預設 0.8m
```

#### 步驟 2：實現指令生成器

```python
def _generate_commands(self, env_ids: torch.Tensor):
    """生成新的速度指令和高度指令"""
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
    v_x[moving_mask] = torch.uniform(
        self.cfg.command_ranges["lin_vel_x"][0],
        self.cfg.command_ranges["lin_vel_x"][1],
        (moving_mask.sum(),),
        device=self.device
    )
    v_y[moving_mask] = torch.uniform(
        self.cfg.command_ranges["lin_vel_y"][0],
        self.cfg.command_ranges["lin_vel_y"][1],
        (moving_mask.sum(),),
        device=self.device
    )
    omega_z[moving_mask] = torch.uniform(
        self.cfg.command_ranges["ang_vel_z"][0],
        self.cfg.command_ranges["ang_vel_z"][1],
        (moving_mask.sum(),),
        device=self.device
    )
    
    # 生成高度指令（所有環境都可能有高度變化）
    h_target = torch.uniform(
        self.cfg.command_ranges["height"][0],
        self.cfg.command_ranges["height"][1],
        (num_envs,),
        device=self.device
    )
    
    # 更新指令
    self.commands[env_ids, 0] = v_x
    self.commands[env_ids, 1] = v_y
    self.commands[env_ids, 2] = omega_z
    self.target_height[env_ids] = h_target
```

#### 步驟 3：在重置時生成新指令

```python
def _reset_idx(self, env_ids: torch.Tensor):
    # ... 現有重置邏輯 ...
    
    # ============ 新增：重置指令 ============
    # 重置指令計時器
    self.command_resample_timer[env_ids] = torch.uniform(
        self.cfg.command_resampling_time_range[0],
        self.cfg.command_resampling_time_range[1],
        (len(env_ids),),
        device=self.device
    )
    
    # 生成新指令
    self._generate_commands(env_ids)
```

#### 步驟 4：在每個步驟檢查並重採樣指令

```python
def _pre_physics_step(self, actions: torch.Tensor):
    # ... 現有邏輯 ...
    
    # ============ 新增：指令重採樣 ============
    # 減少計時器
    self.command_resample_timer -= self.step_dt
    
    # 找出需要重採樣的環境
    resample_mask = self.command_resample_timer <= 0
    if resample_mask.any():
        env_ids = torch.where(resample_mask)[0]
        # 重置計時器
        self.command_resample_timer[env_ids] = torch.uniform(
            self.cfg.command_resampling_time_range[0],
            self.cfg.command_resampling_time_range[1],
            (len(env_ids),),
            device=self.device
        )
        # 生成新指令
        self._generate_commands(env_ids)
```

#### 步驟 5：將指令添加到觀察空間

```python
def _get_observations(self) -> dict:
    # ... 現有觀察值獲取 ...
    
    # ============ 新增：添加指令到觀察 ============
    # 獲取當前實際速度（身體座標系）
    root_lin_vel_b = self.robot.data.root_lin_vel_b
    root_ang_vel_b = self.robot.data.root_ang_vel_w  # 或使用 body frame
    
    # 構建觀測向量（添加指令）
    obs = torch.cat(
        [
            roll.unsqueeze(-1),           # 1
            pitch.unsqueeze(-1),           # 1
            joint_angles,                  # N
            self.joint_velocities,        # N
            target_error,                  # N
            self.last_action,              # N
            ang_vel,                       # 3
            l_contact.unsqueeze(-1),       # 1
            r_contact.unsqueeze(-1),       # 1
            # ============ 新增 ============
            root_lin_vel_b,                # 3 (實際速度)
            root_ang_vel_b,                # 3 (實際角速度)
            self.commands,                 # 4 (指令：[v_x, v_y, omega_z, h_target])
            # ============ 新增結束 ============
        ],
        dim=-1,
    )
    
    # 更新 observation_space 維度
    # 新維度 = 舊維度 (2 + 4*N + 5) + 3 + 3 + 4 = 2 + 4*N + 15
    
    return {"policy": obs}
```

---

## 🎯 階段二：改進獎勵函數（Reward Function）

### 2.1 添加速度追蹤獎勵

根據 `train.txt` 的建議，添加以下獎勵項：

```python
def _get_rewards(self) -> torch.Tensor:
    # ... 現有獎勵計算 ...
    
    # ============ 新增：速度追蹤獎勵 ============
    # 獲取實際速度（身體座標系）
    root_lin_vel_b = self.robot.data.root_lin_vel_b
    root_ang_vel_b = self.robot.data.root_ang_vel_w
    
    # 指令速度
    cmd_lin_vel = self.commands[:, :3]  # [v_x, v_y, 0]
    cmd_ang_vel = self.commands[:, 2:3]  # [omega_z]
    
    # 線性速度追蹤誤差
    lin_vel_error = torch.norm(
        root_lin_vel_b[:, :2] - cmd_lin_vel[:, :2], dim=-1
    )
    reward_lin_vel_tracking = 2.0 * torch.exp(-5.0 * lin_vel_error)
    
    # 角速度追蹤誤差
    ang_vel_error = torch.abs(root_ang_vel_b[:, 2] - cmd_ang_vel[:, 0])
    reward_ang_vel_tracking = 1.5 * torch.exp(-3.0 * ang_vel_error)
    
    # ============ 新增：高度追蹤獎勵 ============
    current_height = self.robot.data.root_pos_w[:, 2]
    height_error = torch.abs(current_height - self.target_height)
    reward_height_tracking = 1.5 * torch.exp(-10.0 * height_error)
    
    # ============ 新增：懲罰垂直速度 ============
    # 懲罰身體上下劇烈晃動
    penalty_lin_vel_z = -0.5 * torch.abs(root_lin_vel_b[:, 2])
    
    # ============ 新增：懲罰身體傾斜 ============
    # 懲罰身體前後左右傾斜（roll, pitch）
    penalty_ang_vel_xy = -0.3 * torch.norm(
        root_ang_vel_b[:, :2], dim=-1
    )
    
    # ============ 新增：能量消耗懲罰 ============
    # 獲取關節扭矩（如果可用）
    if hasattr(self.robot.data, 'applied_torque'):
        joint_torque = self.robot.data.applied_torque[:, self._joint_dof_idx]
        penalty_energy = -0.01 * torch.sum(torch.abs(joint_torque), dim=-1)
    else:
        penalty_energy = torch.zeros(self.num_envs, device=self.device)
    
    # ============ 新增：動作變化率懲罰 ============
    # 懲罰動作變化太快（避免抖動）
    if hasattr(self, 'last_action') and self.last_action is not None:
        action_rate = torch.norm(
            actions - self.last_action, dim=-1
        )
        penalty_action_rate = -0.1 * action_rate
    else:
        penalty_action_rate = torch.zeros(self.num_envs, device=self.device)
    
    # ============ 新增：腳部空中時間獎勵 ============
    # 獎勵腳在空中的時間（強迫邁步，避免拖地）
    # 這需要追蹤腳部接觸歷史
    if not hasattr(self, 'foot_air_time'):
        self.foot_air_time = torch.zeros(
            self.num_envs, 2, device=self.device
        )  # [left, right]
    
    # 更新空中時間
    self.foot_air_time[:, 0] = torch.where(
        l_contact > 0, 0.0, self.foot_air_time[:, 0] + self.step_dt
    )
    self.foot_air_time[:, 1] = torch.where(
        r_contact > 0, 0.0, self.foot_air_time[:, 1] + self.step_dt
    )
    
    # 獎勵（但只在移動時）
    moving_mask = torch.norm(cmd_lin_vel[:, :2], dim=-1) > 0.1
    reward_foot_air_time = torch.where(
        moving_mask,
        0.1 * torch.sum(self.foot_air_time, dim=-1),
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
        + reward_height_tracking       # ⭐⭐⭐⭐
        + penalty_lin_vel_z            # ⭐⭐⭐ (負分)
        + penalty_ang_vel_xy           # ⭐⭐⭐ (負分)
        + penalty_energy               # ⭐⭐ (負分)
        + penalty_action_rate          # ⭐⭐⭐ (負分)
        + reward_foot_air_time         # ⭐⭐
        # ============ 新增結束 ============
    )
    
    return total_reward
```

---

## 🎯 階段三：實施課程學習（Curriculum Learning）

### 3.1 創建課程學習配置

```python
@configclass
class BipedEnvCfg(DirectRLEnvCfg):
    # ... 現有配置 ...
    
    # ============ 新增：課程學習配置 ============
    curriculum: dict = {
        "stage": "static_balance",  # static_balance, velocity_tracking, rough_terrain, sim_to_real
        "enable_domain_randomization": True,
        "push_force_range": (0.0, 50.0),      # 推力干擾範圍 (N)
        "push_interval_range": (2.0, 5.0),   # 推力間隔 (秒)
        "friction_range": (0.5, 1.5),         # 摩擦係數範圍
        "mass_scale_range": (0.8, 1.2),      # 質量縮放範圍
    }
```

### 3.2 實施域隨機化（Domain Randomization）

```python
def _apply_domain_randomization(self):
    """應用域隨機化（推力、摩擦、質量）"""
    if not self.cfg.curriculum["enable_domain_randomization"]:
        return
    
    # 推力干擾（每隔一段時間對隨機環境施加推力）
    if not hasattr(self, 'push_timer'):
        self.push_timer = torch.uniform(
            self.cfg.curriculum["push_interval_range"][0],
            self.cfg.curriculum["push_interval_range"][1],
            (self.num_envs,),
            device=self.device
        )
        self.push_force = torch.zeros(
            self.num_envs, 3, device=self.device
        )
    
    # 減少計時器
    self.push_timer -= self.step_dt
    
    # 找出需要施加推力的環境
    push_mask = self.push_timer <= 0
    if push_mask.any():
        env_ids = torch.where(push_mask)[0]
        # 生成隨機推力方向
        push_direction = torch.randn(
            len(env_ids), 3, device=self.device
        )
        push_direction = push_direction / torch.norm(
            push_direction, dim=-1, keepdim=True
        )
        # 生成隨機推力大小
        push_magnitude = torch.uniform(
            self.cfg.curriculum["push_force_range"][0],
            self.cfg.curriculum["push_force_range"][1],
            (len(env_ids),),
            device=self.device
        )
        self.push_force[env_ids] = (
            push_direction * push_magnitude.unsqueeze(-1)
        )
        # 重置計時器
        self.push_timer[env_ids] = torch.uniform(
            self.cfg.curriculum["push_interval_range"][0],
            self.cfg.curriculum["push_interval_range"][1],
            (len(env_ids),),
            device=self.device
        )
    
    # 應用推力（在物理步驟中）
    if push_mask.any():
        env_ids = torch.where(push_mask)[0]
        # 獲取機器人根連結的索引
        root_link_idx = self.robot.root_link_idx
        # 應用外力（需要通過 Isaac Lab 的 API）
        # 注意：這需要根據 Isaac Lab 的實際 API 調整
        # self.robot.apply_external_force(...)
    
    # 摩擦係數隨機化（在重置時應用）
    # 質量隨機化（在重置時應用）
```

### 3.3 階段切換邏輯

```python
def _update_curriculum(self):
    """根據訓練進度更新課程學習階段"""
    # 獲取平均 episode 長度和成功率
    avg_episode_length = self.episode_length_buf.float().mean().item()
    success_rate = (self.episode_length_buf >= self.max_episode_length).float().mean().item()
    
    # 階段切換條件
    if self.cfg.curriculum["stage"] == "static_balance":
        # 如果能在靜止狀態下穩定站立足夠長時間，進入下一階段
        if avg_episode_length > self.max_episode_length * 0.8:
            self.cfg.curriculum["stage"] = "velocity_tracking"
            print("🎓 課程學習：進入速度追蹤階段")
    
    elif self.cfg.curriculum["stage"] == "velocity_tracking":
        # 如果速度追蹤成功率足夠高，進入下一階段
        if success_rate > 0.7:
            self.cfg.curriculum["stage"] = "rough_terrain"
            print("🎓 課程學習：進入崎嶇地形階段")
```

---

## 🎯 階段四：訓練配置調整

### 4.1 創建分階段訓練配置

創建三個訓練配置文件：

1. **`biped_stage1_static_balance_cfg.py`** - 第一階段：靜態平衡
2. **`biped_stage2_velocity_tracking_cfg.py`** - 第二階段：速度追蹤
3. **`biped_stage3_unified_cfg.py`** - 第三階段：統一訓練

### 4.2 訓練腳本

```python
# scripts/train_biped_curriculum.py

def train_stage1():
    """第一階段：靜態平衡訓練"""
    cfg = BipedStage1StaticBalanceCfg()
    cfg.curriculum["stage"] = "static_balance"
    cfg.command_ranges["lin_vel_x"] = (0.0, 0.0)  # 禁止移動
    cfg.command_ranges["lin_vel_y"] = (0.0, 0.0)
    cfg.command_ranges["ang_vel_z"] = (0.0, 0.0)
    # 訓練...
    
def train_stage2():
    """第二階段：速度追蹤"""
    cfg = BipedStage2VelocityTrackingCfg()
    cfg.curriculum["stage"] = "velocity_tracking"
    # 從 stage1 加載模型
    # 訓練...
    
def train_stage3():
    """第三階段：統一訓練（所有指令）"""
    cfg = BipedStage3UnifiedCfg()
    cfg.curriculum["stage"] = "unified"
    # 從 stage2 加載模型
    # 訓練...
```

---

## 📊 實施優先級

### 高優先級（立即實施）
1. ✅ **添加指令系統**（階段一）
   - 修改 `biped_env_cfg.py` 添加指令配置
   - 修改 `biped_env.py` 添加指令生成和觀察

2. ✅ **添加速度追蹤獎勵**（階段二）
   - 實現 `reward_lin_vel_tracking`
   - 實現 `reward_ang_vel_tracking`

### 中優先級（第二階段）
3. ⚠️ **添加高度追蹤**（階段二）
   - 實現 `reward_height_tracking`
   - 調整目標高度指令

4. ⚠️ **改進懲罰項**（階段二）
   - 添加 `penalty_lin_vel_z`
   - 添加 `penalty_ang_vel_xy`
   - 添加 `penalty_energy`
   - 添加 `penalty_action_rate`

### 低優先級（後續優化）
5. 📝 **課程學習**（階段三）
   - 實施域隨機化
   - 實施階段切換邏輯

6. 📝 **崎嶇地形**（階段四）
   - 添加地形生成
   - 添加高度掃描感測器

---

## 🚀 快速開始

### 步驟 1：實施指令系統

1. 修改 `biped_env_cfg.py`，添加指令配置
2. 修改 `biped_env.py`，實現指令生成和觀察
3. 測試：運行環境，確認指令正確生成和觀察

### 步驟 2：添加速度追蹤獎勵

1. 修改 `_get_rewards()`，添加速度追蹤獎勵
2. 調整權重，確保速度追蹤獎勵優先級最高
3. 測試：開始訓練，觀察速度追蹤是否改善

### 步驟 3：迭代優化

1. 根據訓練結果調整獎勵權重
2. 調整指令範圍和重採樣時間
3. 逐步添加其他獎勵項

---

## 📝 注意事項

1. **觀察空間維度變化**：添加指令後，觀察空間維度會增加，需要更新配置
2. **獎勵權重平衡**：確保速度追蹤獎勵權重足夠高，但不要完全壓制其他獎勵
3. **指令平滑**：考慮添加指令平滑，避免指令突然變化導致不穩定
4. **測試驗證**：每個階段都要進行充分測試，確保功能正常

---

## 🔗 參考資源

- `train.txt` - 工業級訓練建議
- `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/` - Isaac Lab 速度指令實現參考
- `IsaacLab/source/isaaclab/isaaclab/envs/mdp/commands/` - Isaac Lab 命令系統實現
