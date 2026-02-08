"""
將 LeRobot 格式（parquet + videos）轉換為 Robomimic 可用的 HDF5 格式

使用方法:
    python scripts/convert_to_hdf5.py \
        --input_dir ./biped_robot_data \
        --output ./biped_robot_data/dataset.hdf5 \
        --num_joints 12 \
        --target_pose_file biped_env_cfg.py \
        --convert_to_biped_env_format
"""

import argparse
import h5py
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional


def load_lerobot_data(input_dir: Path) -> Dict:
    """
    加載 LeRobot 格式的數據
    
    Args:
        input_dir: 輸入目錄（包含 data/, videos/, meta/）
    
    Returns:
        包含所有 episode 數據的字典
    """
    print("=" * 80)
    print("📥 加載 LeRobot 格式數據")
    print("=" * 80)
    
    data_dir = input_dir / "data" / "chunk-000"
    meta_dir = input_dir / "meta"
    
    # 加載 episodes 元數據
    episodes_file = meta_dir / "episodes.jsonl"
    episodes = []
    if episodes_file.exists():
        with open(episodes_file, "r") as f:
            for line in f:
                episodes.append(json.loads(line))
        print(f"✅ 找到 {len(episodes)} 個 episodes")
    else:
        # 如果沒有 episodes.jsonl，從 parquet 文件推斷
        parquet_files = sorted(data_dir.glob("episode_*.parquet"))
        for i, pf in enumerate(parquet_files):
            episodes.append({
                "episode_index": i,
                "tasks": [0],
                "length": len(pd.read_parquet(pf))
            })
        print(f"✅ 從 parquet 文件推斷出 {len(episodes)} 個 episodes")
    
    # 加載所有 episode 數據
    all_episodes = []
    for ep_info in episodes:
        ep_idx = ep_info["episode_index"]
        parquet_file = data_dir / f"episode_{ep_idx:06d}.parquet"
        
        if not parquet_file.exists():
            print(f"⚠️  跳過不存在的文件: {parquet_file}")
            continue
        
        df = pd.read_parquet(parquet_file)
        all_episodes.append({
            "episode_index": ep_idx,
            "data": df,
            "length": len(df)
        })
        print(f"  Episode {ep_idx}: {len(df)} 幀")
    
    print(f"\n✅ 總共加載 {len(all_episodes)} 個 episodes")
    return {
        "episodes": all_episodes,
        "meta_dir": meta_dir
    }


def convert_observation_to_biped_env_format(
    obs_state: np.ndarray,
    num_joints: int,
    target_pose: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    將 isaac_lab_collector 的觀察格式轉換為 biped_env 的格式
    
    Args:
        obs_state: [joint_pos(N), joint_vel(N), linear_vel(3), angular_vel(3), root_quat(4), foot_contact(2)]
        num_joints: 關節數量
        target_pose: 目標姿勢（如果為 None，使用零向量）
    
    Returns:
        [roll(1), pitch(1), joint_angles(N), joint_vel(N), target_error(N), last_action(N), ang_vel(3), l_contact(1), r_contact(1)]
    """
    if target_pose is None:
        target_pose = np.zeros(num_joints, dtype=np.float32)
    
    # 解析輸入（根據 isaac_lab_collector.py 的格式）
    # 注意：如果觀察空間被填充或截斷，需要處理
    expected_dim = 2 * num_joints + 3 + 3 + 4 + 2  # 2*N + 12
    
    if len(obs_state) < expected_dim:
        # 填充到預期長度
        padding = np.zeros(expected_dim - len(obs_state), dtype=np.float32)
        obs_state = np.concatenate([obs_state, padding])
    elif len(obs_state) > expected_dim:
        # 截斷到預期長度
        obs_state = obs_state[:expected_dim]
    
    # 解析各部分
    joint_pos = obs_state[:num_joints]
    joint_vel = obs_state[num_joints:2*num_joints]
    linear_vel = obs_state[2*num_joints:2*num_joints+3]
    angular_vel = obs_state[2*num_joints+3:2*num_joints+6]
    root_quat = obs_state[2*num_joints+6:2*num_joints+10]
    foot_contact = obs_state[2*num_joints+10:2*num_joints+12]
    
    # 轉換四元數到歐拉角（roll, pitch）
    w, x, y, z = root_quat[0], root_quat[1], root_quat[2], root_quat[3]
    
    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    
    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)
    
    # 目標誤差
    target_error = joint_pos - target_pose
    
    # 上一個動作（假設為零，因為我們沒有歷史）
    last_action = np.zeros(num_joints, dtype=np.float32)
    
    # 接觸感測器
    l_contact = foot_contact[0] if len(foot_contact) > 0 else 0.0
    r_contact = foot_contact[1] if len(foot_contact) > 1 else 0.0
    
    # 構建輸出（匹配 biped_env.py 的格式）
    obs = np.concatenate([
        [roll, pitch],           # 2
        joint_pos,               # N
        joint_vel,               # N
        target_error,            # N
        last_action,             # N
        angular_vel,             # 3
        [l_contact, r_contact]  # 2
    ]).astype(np.float32)
    
    return obs


def load_target_pose_from_config(config_file: str, num_joints: int) -> Optional[np.ndarray]:
    """
    從配置文件中加載目標姿勢
    
    Args:
        config_file: 配置文件路徑（例如 biped_env_cfg.py）
        num_joints: 關節數量
    
    Returns:
        目標姿勢數組，如果無法加載則返回 None
    """
    try:
        config_path = Path(config_file)
        if not config_path.exists():
            return None
        
        # 讀取配置文件
        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 查找 target_pose
        import re
        match = re.search(r'target_pose:\s*list\[float\]\s*=\s*\[(.*?)\]', content, re.DOTALL)
        if match:
            pose_str = match.group(1)
            # 提取數字
            numbers = re.findall(r'-?\d+\.?\d*', pose_str)
            target_pose = np.array([float(n) for n in numbers], dtype=np.float32)
            
            # 確保長度匹配
            if len(target_pose) == num_joints:
                return target_pose
            elif len(target_pose) < num_joints:
                # 填充零
                padding = np.zeros(num_joints - len(target_pose), dtype=np.float32)
                return np.concatenate([target_pose, padding])
            else:
                # 截斷
                return target_pose[:num_joints]
    except Exception as e:
        print(f"⚠️  無法從配置文件加載目標姿勢: {e}")
        return None
    
    return None


def convert_to_hdf5(
    input_dir: str,
    output_path: str,
    num_joints: Optional[int] = None,
    target_pose_file: Optional[str] = None,
    convert_to_biped_env_format: bool = False
):
    """
    將 LeRobot 格式轉換為 HDF5 格式
    
    Args:
        input_dir: 輸入目錄
        output_path: 輸出 HDF5 文件路徑
        num_joints: 關節數量（用於格式轉換）
        target_pose_file: 目標姿勢配置文件路徑
        convert_to_biped_env_format: 是否轉換為 biped_env 格式
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    
    # 確保輸出目錄存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 加載目標姿勢（如果需要轉換格式）
    target_pose = None
    if convert_to_biped_env_format:
        if num_joints is None:
            raise ValueError("轉換為 biped_env 格式時必須指定 --num_joints")
        
        if target_pose_file:
            target_pose = load_target_pose_from_config(target_pose_file, num_joints)
            if target_pose is not None:
                print(f"✅ 從配置文件加載目標姿勢: {target_pose}")
            else:
                print(f"⚠️  無法從配置文件加載目標姿勢，使用零向量")
                target_pose = np.zeros(num_joints, dtype=np.float32)
        else:
            target_pose = np.zeros(num_joints, dtype=np.float32)
            print(f"⚠️  未指定目標姿勢文件，使用零向量")
    
    # 加載數據
    data = load_lerobot_data(input_dir)
    episodes = data["episodes"]
    meta_dir = data["meta_dir"]
    
    if len(episodes) == 0:
        raise ValueError("沒有找到任何 episode 數據！")
    
    print("\n" + "=" * 80)
    print("🔄 轉換為 HDF5 格式")
    print("=" * 80)
    
    # 創建 HDF5 文件
    with h5py.File(output_path, "w") as f:
        # 創建 data 組
        data_group = f.create_group("data")
        
        # 處理每個 episode
        for demo_idx, ep_data in enumerate(episodes):
            demo_name = f"demo_{demo_idx}"
            demo_group = data_group.create_group(demo_name)
            
            df = ep_data["data"]
            
            # 提取動作（假設在 'action' 列）
            if "action" in df.columns:
                actions = []
                for action in df["action"]:
                    if isinstance(action, list):
                        actions.append(action)
                    else:
                        # 如果是字符串，嘗試解析
                        import ast
                        actions.append(ast.literal_eval(action) if isinstance(action, str) else action)
                
                actions_array = np.array(actions, dtype=np.float32)
                demo_group.create_dataset("actions", data=actions_array, compression="gzip")
                print(f"  {demo_name}: actions shape = {actions_array.shape}")
            else:
                raise ValueError(f"Episode {demo_idx} 缺少 'action' 列")
            
            # 提取觀察狀態（假設在 'observation.state' 列）
            # Robomimic 期望觀察數據以 obs/{} 格式存儲
            if "observation.state" in df.columns:
                states = []
                for state in df["observation.state"]:
                    if isinstance(state, list):
                        states.append(state)
                    else:
                        import ast
                        states.append(ast.literal_eval(state) if isinstance(state, str) else state)
                
                states_array = np.array(states, dtype=np.float32)
                
                # 創建 obs 組
                obs_group = demo_group.create_group("obs")
                
                if convert_to_biped_env_format:
                    # 轉換為 biped_env 格式（扁平化狀態）
                    converted_states = []
                    for state in states_array:
                        converted_state = convert_observation_to_biped_env_format(
                            state, num_joints, target_pose
                        )
                        converted_states.append(converted_state)
                    states_array = np.array(converted_states, dtype=np.float32)
                    # 保存為 states（用於重放）
                    demo_group.create_dataset("states", data=states_array, compression="gzip")
                    print(f"  {demo_name}: states shape = {states_array.shape} (已轉換為 biped_env 格式)")
                else:
                    # 解析 isaac_lab_collector 格式：
                    # [joint_pos(N), joint_vel(N), linear_vel(3), angular_vel(3), root_quat(4), foot_contact(2)]
                    # 推斷關節數量（從狀態維度）
                    # 狀態維度 = 2*N + 3 + 3 + 4 + 2 = 2*N + 12
                    if num_joints is None:
                        # 從狀態維度推斷
                        state_dim = states_array.shape[1] if len(states_array.shape) > 1 else len(states_array[0])
                        inferred_joints = (state_dim - 12) // 2
                        if inferred_joints > 0:
                            num_joints = inferred_joints
                            print(f"  {demo_name}: 推斷關節數量 = {num_joints}")
                        else:
                            raise ValueError(f"無法推斷關節數量，狀態維度 = {state_dim}")
                    
                    # 分解觀察狀態
                    joint_positions = states_array[:, :num_joints]
                    joint_velocities = states_array[:, num_joints:2*num_joints]
                    linear_velocity = states_array[:, 2*num_joints:2*num_joints+3]
                    angular_velocity = states_array[:, 2*num_joints+3:2*num_joints+6]
                    quaternion = states_array[:, 2*num_joints+6:2*num_joints+10]
                    foot_contact = states_array[:, 2*num_joints+10:2*num_joints+12]
                    
                    # 保存為 obs/{} 格式（Robomimic 期望的格式）
                    obs_group.create_dataset("joint_positions", data=joint_positions, compression="gzip")
                    obs_group.create_dataset("joint_velocities", data=joint_velocities, compression="gzip")
                    obs_group.create_dataset("linear_velocity", data=linear_velocity, compression="gzip")
                    obs_group.create_dataset("angular_velocity", data=angular_velocity, compression="gzip")
                    obs_group.create_dataset("quaternion", data=quaternion, compression="gzip")
                    obs_group.create_dataset("foot_contact", data=foot_contact, compression="gzip")
                    
                    # 同時保存 states（用於重放）
                    demo_group.create_dataset("states", data=states_array, compression="gzip")
                    
                    print(f"  {demo_name}: 觀察組件已保存")
                    print(f"    joint_positions: {joint_positions.shape}")
                    print(f"    joint_velocities: {joint_velocities.shape}")
                    print(f"    linear_velocity: {linear_velocity.shape}")
                    print(f"    angular_velocity: {angular_velocity.shape}")
                    print(f"    quaternion: {quaternion.shape}")
                    print(f"    foot_contact: {foot_contact.shape}")
            else:
                # 如果沒有 states，從其他觀察構建
                print(f"  ⚠️  Episode {demo_idx} 缺少 'observation.state'，嘗試從其他列構建...")
                # 這裡可以根據實際數據結構調整
            
            # 添加元數據
            demo_group.attrs["num_samples"] = len(df)
            demo_group.attrs["episode_index"] = ep_data["episode_index"]
        
        # 創建環境元數據
        # Robomimic 期望 env_args 在 data 組的 attrs 中
        # 環境類型：1 = robosuite, 2 = gym, 3 = mujoco
        # 對於 Isaac Lab 環境，使用 type 2 (gym)
        env_meta = {
            "env_name": "Isaac-Biped-FeetInPlace-v0",  # 使用實際的環境名稱
            "type": 2,  # 2 = gym (Isaac Lab 使用 gymnasium)
            "env_kwargs": {}
        }
        
        # 從第一個 episode 推斷觀察和動作空間
        first_ep = episodes[0]["data"]
        if "action" in first_ep.columns and "observation.state" in first_ep.columns:
            first_action = first_ep["action"].iloc[0]
            first_state = first_ep["observation.state"].iloc[0]
            
            if isinstance(first_action, list):
                action_dim = len(first_action)
            else:
                import ast
                action_dim = len(ast.literal_eval(first_action) if isinstance(first_action, str) else first_action)
            
            if isinstance(first_state, list):
                state_dim = len(first_state)
            else:
                import ast
                state_dim = len(ast.literal_eval(first_state) if isinstance(first_state, str) else first_state)
            
            env_meta["env_kwargs"]["action_dim"] = action_dim
            env_meta["env_kwargs"]["state_dim"] = state_dim
            
            print(f"\n📊 推斷的空間維度:")
            print(f"   動作空間: {action_dim} 維")
            print(f"   狀態空間: {state_dim} 維")
        
        # 保存環境元數據到 data 組的 attrs（Robomimic 期望的位置）
        # 必須是 JSON 字符串格式
        data_group.attrs["env_args"] = json.dumps(env_meta)
        
        print(f"\n✅ 已設置環境元數據:")
        print(f"   env_name: {env_meta['env_name']}")
        print(f"   type: {env_meta['type']} (gym)")
        print(f"   env_kwargs: {env_meta['env_kwargs']}")
    
    print(f"\n✅ 轉換完成！")
    print(f"   HDF5 文件已保存: {output_path}")
    print(f"   包含 {len(episodes)} 個 demonstrations")
    print("\n📝 使用方式:")
    print(f"   isaaclab.bat -p IsaacLab/scripts/imitation_learning/robomimic/train.py \\")
    print(f"       --task Isaac-Biped-Custom-v0 \\")
    print(f"       --algo bc \\")
    print(f"       --dataset {output_path} \\")
    print(f"       --log_dir robomimic")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="將 LeRobot 格式轉換為 HDF5 格式")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="LeRobot 格式數據目錄（包含 data/, videos/, meta/）")
    parser.add_argument("--output", type=str, required=True,
                        help="輸出 HDF5 文件路徑")
    parser.add_argument("--num_joints", type=int, default=None,
                        help="關節數量（用於格式轉換，與 biped_env.py 匹配）")
    parser.add_argument("--target_pose_file", type=str, default=None,
                        help="目標姿勢配置文件路徑（例如 biped_env_cfg.py）")
    parser.add_argument("--convert_to_biped_env_format", action="store_true",
                        help="轉換為 biped_env.py 的觀察格式（需要 --num_joints）")
    
    args = parser.parse_args()
    
    if args.convert_to_biped_env_format and args.num_joints is None:
        parser.error("--convert_to_biped_env_format 需要指定 --num_joints")
    
    convert_to_hdf5(
        args.input_dir,
        args.output,
        num_joints=args.num_joints,
        target_pose_file=args.target_pose_file,
        convert_to_biped_env_format=args.convert_to_biped_env_format
    )


if __name__ == "__main__":
    main()
