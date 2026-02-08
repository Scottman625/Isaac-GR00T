"""
修復現有 HDF5 文件，添加缺失的 env_args 屬性

使用方法:
    python scripts/fix_hdf5_env_args.py --input dataset.hdf5 --env_name Isaac-Biped-FeetInPlace-v0
"""

import argparse
import h5py
import json
import numpy as np
from pathlib import Path


def fix_hdf5_env_args(input_path: str, env_name: str = "Isaac-Biped-FeetInPlace-v0", force: bool = False, num_joints: int = None):
    """
    修復 HDF5 文件，添加 env_args 屬性
    
    Args:
        input_path: HDF5 文件路徑
        env_name: 環境名稱
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"文件不存在: {input_path}")
    
    print("=" * 80)
    print("修復 HDF5 文件")
    print("=" * 80)
    print(f"輸入文件: {input_path}")
    
    # 打開文件（讀寫模式）
    with h5py.File(input_path, "r+") as f:
        if "data" not in f:
            raise ValueError("HDF5 文件中沒有 'data' 組")
        
        data_group = f["data"]
        
        # 檢查是否已經有 env_args
        if "env_args" in data_group.attrs:
            existing_args = json.loads(data_group.attrs["env_args"])
            print(f"WARNING: 已存在 env_args: {existing_args}")
            if not force:
                print("使用 --force 選項來覆蓋現有的 env_args")
                return
            print("強制覆蓋現有的 env_args...")
        
        # 從第一個 demo 推斷空間維度
        action_dim = None
        state_dim = None
        
        if len(data_group) > 0:
            first_demo_name = list(data_group.keys())[0]
            first_demo = data_group[first_demo_name]
            
            if "actions" in first_demo:
                actions = first_demo["actions"]
                action_dim = actions.shape[-1] if len(actions.shape) > 1 else len(actions)
                print(f"從數據推斷動作空間: {action_dim} 維")
            
            if "states" in first_demo:
                states = first_demo["states"]
                state_dim = states.shape[-1] if len(states.shape) > 1 else len(states)
                print(f"從數據推斷狀態空間: {state_dim} 維")
        
        # 創建環境元數據
        env_meta = {
            "env_name": env_name,
            "type": 2,  # 2 = gym (Isaac Lab 使用 gymnasium)
            "env_kwargs": {}
        }
        
        if action_dim is not None:
            env_meta["env_kwargs"]["action_dim"] = int(action_dim)
        if state_dim is not None:
            env_meta["env_kwargs"]["state_dim"] = int(state_dim)
        
        # 保存到 data 組的 attrs
        data_group.attrs["env_args"] = json.dumps(env_meta)
        
        print(f"\n已添加 env_args:")
        print(f"   env_name: {env_meta['env_name']}")
        print(f"   type: {env_meta['type']} (gym)")
        print(f"   env_kwargs: {env_meta['env_kwargs']}")
        
        # 檢查並修復觀察數據格式
        # Robomimic 期望 obs/{} 格式，而不是扁平化的 states
        print(f"\n檢查觀察數據格式...")
        for demo_name in data_group.keys():
            demo = data_group[demo_name]
            
            # 如果已經有 obs 組，根據 force 選項決定是否覆蓋
            if "obs" in demo:
                if force:
                    print(f"  {demo_name}: 刪除現有的 obs 組...")
                    del demo["obs"]
                else:
                    print(f"  {demo_name}: 已有 obs 組，跳過（使用 --force 來覆蓋）")
                    continue
            
            # 如果有 states，需要分解為 obs/{} 格式
            if "states" in demo:
                states = demo["states"]
                states_array = np.array(states)
                
                # 推斷關節數量和格式
                state_dim_actual = states_array.shape[-1] if len(states_array.shape) > 1 else len(states_array)
                
                # 如果提供了關節數，使用它
                if num_joints is not None:
                    inferred_joints = num_joints
                    # 根據狀態維度推斷格式
                    # 格式1: 2*N + 12
                    expected_dim_1 = 2 * num_joints + 12
                    # 格式2: 4*N + 5 (但實際可能是 4*N + 7 或其他)
                    expected_dim_2 = 4 * num_joints + 5
                    
                    if abs(state_dim_actual - expected_dim_1) <= 2:
                        format_type = "isaac_lab_collector"
                    elif abs(state_dim_actual - expected_dim_2) <= 2:
                        format_type = "biped_env"
                    else:
                        # 嘗試其他可能的格式
                        # biped_env 實際格式可能是: 2 + 4*N + 5 = 4*N + 7
                        expected_dim_3 = 4 * num_joints + 7
                        if abs(state_dim_actual - expected_dim_3) <= 2:
                            format_type = "biped_env"
                        else:
                            format_type = "isaac_lab_collector"  # 默認
                else:
                    # 自動推斷
                    # 格式1: 2*N + 12 = state_dim -> N = (state_dim - 12) / 2
                    inferred_joints_1 = (state_dim_actual - 12) // 2
                    # 格式2: 4*N + 5 = state_dim -> N = (state_dim - 5) / 4
                    inferred_joints_2 = (state_dim_actual - 5) // 4
                    # 格式3: 4*N + 7 = state_dim -> N = (state_dim - 7) / 4
                    inferred_joints_3 = (state_dim_actual - 7) // 4
                    
                    # 選擇合理的關節數（通常在 6-30 之間）
                    if 6 <= inferred_joints_1 <= 30:
                        inferred_joints = inferred_joints_1
                        format_type = "isaac_lab_collector"
                    elif 6 <= inferred_joints_2 <= 30:
                        inferred_joints = inferred_joints_2
                        format_type = "biped_env"
                    elif 6 <= inferred_joints_3 <= 30:
                        inferred_joints = inferred_joints_3
                        format_type = "biped_env"
                    else:
                        inferred_joints = inferred_joints_1
                        format_type = "isaac_lab_collector (推斷)"
                
                if inferred_joints <= 0:
                    print(f"  {demo_name}: 無法推斷關節數量，跳過")
                    continue
                
                print(f"  {demo_name}: 分解 states 為 obs/ 格式 (關節數: {inferred_joints}, 格式: {format_type})")
                
                # 根據格式分解觀察狀態
                if format_type == "isaac_lab_collector":
                    # 格式: [joint_pos(N), joint_vel(N), linear_vel(3), angular_vel(3), root_quat(4), foot_contact(2)]
                    joint_positions = states_array[..., :inferred_joints]
                    joint_velocities = states_array[..., inferred_joints:2*inferred_joints]
                    linear_velocity = states_array[..., 2*inferred_joints:2*inferred_joints+3]
                    angular_velocity = states_array[..., 2*inferred_joints+3:2*inferred_joints+6]
                    quaternion = states_array[..., 2*inferred_joints+6:2*inferred_joints+10]
                    foot_contact = states_array[..., 2*inferred_joints+10:2*inferred_joints+12]
                else:  # biped_env format
                    # 格式: [roll(1), pitch(1), joint_angles(N), joint_vel(N), target_error(N), last_action(N), ang_vel(3), l_contact(1), r_contact(1)]
                    # 對於 Robomimic，我們需要提取：
                    # - joint_positions: joint_angles
                    # - joint_velocities: joint_vel
                    # - angular_velocity: ang_vel
                    # - foot_contact: [l_contact, r_contact]
                    # - linear_velocity: 從 roll/pitch 推斷（或設為零）
                    # - quaternion: 從 roll/pitch 重建（或設為 [0,0,0,1]）
                    roll = states_array[..., 0:1]
                    pitch = states_array[..., 1:2]
                    joint_positions = states_array[..., 2:2+inferred_joints]
                    joint_velocities = states_array[..., 2+inferred_joints:2+2*inferred_joints]
                    # target_error 和 last_action 跳過
                    angular_velocity = states_array[..., 2+3*inferred_joints:2+3*inferred_joints+3]
                    l_contact = states_array[..., 2+3*inferred_joints+3:2+3*inferred_joints+4]
                    r_contact = states_array[..., 2+3*inferred_joints+4:2+3*inferred_joints+5]
                    foot_contact = np.concatenate([l_contact, r_contact], axis=-1)
                    # 對於 biped_env 格式，我們沒有 linear_velocity 和 quaternion，設為零
                    linear_velocity = np.zeros((*states_array.shape[:-1], 3), dtype=np.float32)
                    quaternion = np.zeros((*states_array.shape[:-1], 4), dtype=np.float32)
                    quaternion[..., 3] = 1.0  # w = 1
                
                # 創建 obs 組
                obs_group = demo.create_group("obs")
                obs_group.create_dataset("joint_positions", data=joint_positions, compression="gzip")
                obs_group.create_dataset("joint_velocities", data=joint_velocities, compression="gzip")
                obs_group.create_dataset("linear_velocity", data=linear_velocity, compression="gzip")
                obs_group.create_dataset("angular_velocity", data=angular_velocity, compression="gzip")
                obs_group.create_dataset("quaternion", data=quaternion, compression="gzip")
                obs_group.create_dataset("foot_contact", data=foot_contact, compression="gzip")
                
                print(f"    已創建 obs 組，包含 6 個觀察組件")
        
        print(f"\n修復完成！")


def main():
    parser = argparse.ArgumentParser(description="修復 HDF5 文件，添加 env_args 屬性")
    parser.add_argument("--input", type=str, required=True, help="HDF5 文件路徑")
    parser.add_argument("--env_name", type=str, default="Isaac-Biped-FeetInPlace-v0", 
                       help="環境名稱（默認: Isaac-Biped-FeetInPlace-v0）")
    parser.add_argument("--force", action="store_true", help="強制覆蓋現有的 env_args 和 obs 數據")
    parser.add_argument("--num_joints", type=int, default=None, help="關節數量（用於正確解析狀態格式）")
    
    args = parser.parse_args()
    
    fix_hdf5_env_args(args.input, args.env_name, force=args.force, num_joints=args.num_joints)


if __name__ == "__main__":
    main()
