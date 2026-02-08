import numpy as np
import json
from pathlib import Path
import pandas as pd
from biped_sim_env import BipedSimulationEnv
import cv2

def collect_demonstration(
    env: BipedSimulationEnv,
    episode_length: int = 200,
    num_episodes: int = 10,
    output_dir: str = "biped_robot_data"
):
    """
    從模擬環境收集示範資料

    Args:
        env: 模擬環境
        episode_length: 每個 episode 的長度（步數）
        num_episodes: 要收集的 episode 數量
        output_dir: 輸出目錄
    """
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    (output_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (output_dir / "videos/chunk-000/observation.images.ego_view").mkdir(parents=True, exist_ok=True)
    (output_dir / "meta").mkdir(parents=True, exist_ok=True)
    
    episodes_data = []
    all_records = []
    global_index = 0
    
    # 使用簡單策略生成示範：隨機行走
    np.random.seed(42)
    
    for episode_idx in range(num_episodes):
        print(f"\n📹 收集 episode {episode_idx}/{num_episodes}")

        # 重置環境
        obs = env.reset()
        
        # 存储该episode的数据
        episode_images = []
        episode_records = []
        
        # 生成隨機但合理的動作序列（行走）
        for step in range(episode_length):
            # 簡單策略：向前走，腿交替抬起
            action = np.zeros(env.num_joints, dtype=np.float32)
            
            # 左腿抬起（步態週期的前半部分）
            if step % 40 < 20:
                action[2] -= 0.5  # 左髋關節
                action[3] -= 0.5  # 左膝關節
            else:
                action[5] -= 0.5  # 右髋關節
                action[6] -= 0.5  # 右膝關節

            # 添加雜訊使動作更自然
            action += np.random.normal(0, 0.05, action.shape)
            action = np.clip(action, -1, 1)
            
            # 執行動作
            env.apply_action(action)
            result = env.step()
            
            next_obs = result["observation"]
            reward = result["reward"]
            done = result["done"]
            
            # 儲存影像
            image = obs["image"]  # (H, W, 3) uint8
            episode_images.append(image)
            
            # 建立記錄
            observation_state = np.concatenate([
                obs["joint_positions"],    # 18维
                obs["joint_velocities"],   # 18维
                obs["imu"],                # 9维
                obs["foot_contact"],       # 2维
            ])  # 总47维
            
            record = {
                "observation.state": observation_state.tolist(),
                "action": action.tolist(),
                "timestamp": step * 0.01,  # 假設每步 0.01 秒
                "annotation.human.action.task_description": 0,  # 示範任務描述（簡單起見設為 0）
                "task_index": 0,
                "episode_index": episode_idx,
                "index": global_index,
                "next.reward": reward,
                "next.done": done,
            }
            
            episode_records.append(record)
            global_index += 1
            
            obs = next_obs
            
            if done:
                print(f"  ⚠️  机器人坠倒于步 {step}")
                break
        
        # 儲存該 episode 的影片
        video_path = output_dir / f"videos/chunk-000/observation.images.ego_view/episode_{episode_idx:06d}.mp4"
        
        # 使用 cv2 寫入影片
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            str(video_path),
            fourcc,
            30.0,  # FPS
            (env.camera_width, env.camera_height)
        )
        
        for frame in episode_images:
            # OpenCV 使用 BGR 格式，轉換自 RGB
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
        
        # 儲存該 episode 的資料為 Parquet
        df = pd.DataFrame(episode_records)
        parquet_path = output_dir / f"data/chunk-000/episode_{episode_idx:06d}.parquet"
        df.to_parquet(parquet_path)
        
        # 記錄 episode 資訊
        episodes_data.append({
            "episode_index": episode_idx,
            "tasks": [0],
            "length": len(episode_records)
        })
        
        all_records.extend(episode_records)
        
        print(f"  ✓ 儲存 {len(episode_records)} 幀，影片: {video_path.name}")
    
    # 儲存元資料
    # episodes.jsonl
    with open(output_dir / "meta/episodes.jsonl", "w") as f:
        for ep in episodes_data:
            f.write(json.dumps(ep) + "\n")
    
    # tasks.jsonl
    with open(output_dir / "meta/tasks.jsonl", "w") as f:
        tasks = [
            {"task_index": 0, "task": "biped_walk"},
            {"task_index": 1, "task": "biped_balance"}
        ]
        for task in tasks:
            f.write(json.dumps(task) + "\n")
    
    # info.json
    with open(output_dir / "meta/info.json", "w") as f:
        json.dump({
            "name": "biped_sim_robot",
            "language": "en",
            "license": "proprietary",
            "source": "pybullet_simulation",
            "num_episodes": num_episodes,
            "total_frames": len(all_records),
        }, f, indent=2)
    
    print(f"\n✓ 資料收集完成！")
    print(f"  總 frames: {len(all_records)}")
    print(f"  儲存位置: {output_dir}")
    
    return output_dir

if __name__ == "__main__":
    # 支援命令列參數：--urdf 指定 URDF 檔案，--render 開啟視覺化
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", type=str, default=None, help="Path to URDF file to load")
    parser.add_argument("--render", action="store_true", help="Enable GUI rendering")
    parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to collect")
    parser.add_argument("--length", type=int, default=200, help="Episode length in steps")
    parser.add_argument("--output", type=str, default="biped_robot_data", help="Output directory")
    args = parser.parse_args()

    # 建立模擬環境並收集資料
    env = BipedSimulationEnv(urdf_path=args.urdf, render=args.render)

    try:
        output_path = collect_demonstration(
            env,
            episode_length=args.length,
            num_episodes=args.episodes,
            output_dir=args.output,
        )
    finally:
        env.close()

    print(f"📊 数据已保存到: {output_path}")