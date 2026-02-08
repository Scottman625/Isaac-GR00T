"""
Isaac Lab 雙足機器人評估腳本
用於檢視訓練完的模型成果
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Evaluate trained biped robot model in Isaac Lab.")
parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model (.zip file)")
parser.add_argument("--task", type=str, default="Isaac-Biped-FeetInPlace-v0", help="Task name")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments for evaluation (default: 1 for visualization)")
parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
parser.add_argument("--seed", type=int, default=None, help="Seed for the environment")
parser.add_argument("--record_video", action="store_true", help="Record video of evaluation")
parser.add_argument("--video_dir", type=str, default="videos", help="Directory to save videos")
parser.add_argument("--no_pause_on_reset", dest="pause_on_reset", action="store_false", default=True, help="Disable pausing simulation after each reset (default: pause is enabled)")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.biped.biped_env_cfg import BipedFeetInPlaceEnvCfg, BipedSteppingRecoveryEnvCfg

# 設置渲染模式
render_mode = None if args_cli.headless else "human"


def main():
    """主評估函數"""
    print("=" * 80)
    print("🤖 雙足機器人模型評估")
    print("=" * 80)
    
    # 檢查模型文件是否存在
    model_path = Path(args_cli.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    print(f"📦 加載模型: {model_path}")
    
    # 根據任務名稱確定配置
    if "FeetInPlace" in args_cli.task:
        task_name = "biped_feet_in_place"
        env_cfg_class = BipedFeetInPlaceEnvCfg
    elif "SteppingRecovery" in args_cli.task:
        task_name = "biped_stepping_recovery"
        env_cfg_class = BipedSteppingRecoveryEnvCfg
    else:
        task_name = "biped_feet_in_place"
        env_cfg_class = BipedFeetInPlaceEnvCfg
    
    # 創建環境配置
    env_cfg = env_cfg_class()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # 對於單個環境的評估，禁用 Fabric 克隆以避免錯誤
    if args_cli.num_envs == 1:
        env_cfg.scene.clone_in_fabric = False
    
    # 評估模式：禁用重置時的隨機化，確保初始狀態一致
    env_cfg.disable_reset_randomization = True
    
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    else:
        env_cfg.seed = 42
    
    # 設置渲染模式
    if not args_cli.headless:
        # 設置視角：從側面觀察機器人，稍微俯視
        env_cfg.viewer.eye = (4.0, 4.0, 2.5)  # 攝像機位置 (x, y, z)
        env_cfg.viewer.lookat = (0.0, 0.0, 1.0)  # 觀察目標（機器人中心，高度約1米）
    
    print(f"🎮 創建環境: {args_cli.task}")
    print(f"   環境數量: {args_cli.num_envs}")
    print(f"   渲染模式: {'開啟' if not args_cli.headless else '關閉 (headless)'}")
    
    # 創建環境
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=render_mode)
    
    # 包裝環境以適配 Stable Baselines3
    from isaaclab_rl.sb3 import Sb3VecEnvWrapper
    env = Sb3VecEnvWrapper(env, fast_variant=True)
    
    # 定義設置視角的輔助函數
    def set_viewer_camera(show_debug=False):
        """設置視角的輔助函數 - 自動對齊到機器人"""
        if args_cli.headless:
            return
        
        # 嘗試獲取機器人的實際位置
        robot_pos = None
        try:
            if hasattr(env, 'unwrapped'):
                unwrapped_env = env.unwrapped
                if hasattr(unwrapped_env, 'robot') and unwrapped_env.robot is not None:
                    # 獲取機器人的根位置（第一個環境）
                    if hasattr(unwrapped_env.robot, 'data') and hasattr(unwrapped_env.robot.data, 'root_pos_w'):
                        robot_pos_w = unwrapped_env.robot.data.root_pos_w
                        if robot_pos_w is not None and len(robot_pos_w) > 0:
                            # 獲取第一個環境的機器人位置
                            robot_pos = robot_pos_w[0].cpu().numpy()
                            if show_debug:
                                print(f"📍 機器人位置: ({robot_pos[0]:.2f}, {robot_pos[1]:.2f}, {robot_pos[2]:.2f})")
        except Exception as e:
            if show_debug:
                print(f"⚠️  無法獲取機器人位置: {e}")
        
        # 如果獲取到機器人位置，使用它；否則使用默認位置
        if robot_pos is not None:
            # 計算視角：從側面和上方觀察機器人
            # 攝像機位置：機器人位置 + 偏移量
            offset_distance = 4.0  # 距離機器人的距離
            offset_height = 2.5    # 攝像機高度
            eye_pos = (
                robot_pos[0] + offset_distance,
                robot_pos[1] + offset_distance,
                robot_pos[2] + offset_height
            )
            # 觀察目標：機器人位置（稍微向上，對準機器人中心）
            lookat_pos = (
                robot_pos[0],
                robot_pos[1],
                robot_pos[2] + 0.5  # 稍微向上，對準機器人中心
            )
        else:
            # 使用默認位置（假設機器人在原點）
            eye_pos = (4.0, 4.0, 2.5)
            lookat_pos = (0.0, 0.0, 1.0)
        
        try:
            # 方法1: 通過 unwrapped 訪問底層環境的 scene
            if hasattr(env, 'unwrapped'):
                unwrapped_env = env.unwrapped
                
                # 檢查是否有 scene 屬性
                if hasattr(unwrapped_env, 'scene') and unwrapped_env.scene is not None:
                    scene = unwrapped_env.scene
                    
                    # 嘗試通過 scene 訪問 viewer
                    if hasattr(scene, 'viewer') and scene.viewer is not None:
                        scene.viewer.eye = eye_pos
                        scene.viewer.lookat = lookat_pos
                        if show_debug:
                            print(f"✅ 視角已設置（通過 scene.viewer）: eye={eye_pos}, lookat={lookat_pos}")
                        return
                    
                    # 嘗試通過 scene 的 render 訪問 viewer
                    if hasattr(scene, 'render') and scene.render is not None:
                        render = scene.render
                        if hasattr(render, 'viewer') and render.viewer is not None:
                            render.viewer.eye = eye_pos
                            render.viewer.lookat = lookat_pos
                            if show_debug:
                                print(f"✅ 視角已設置（通過 scene.render.viewer）: eye={eye_pos}, lookat={lookat_pos}")
                            return
                    
                    # 嘗試使用 Isaac Sim 的 viewport API
                    try:
                        import omni.isaac.core.utils.viewports as viewport_utils
                        from pxr import Gf
                        
                        viewport = viewport_utils.get_active_viewport()
                        if viewport is not None:
                            camera = viewport.get_camera()
                            if camera is not None:
                                # 設置相機位置和旋轉
                                # 計算從 eye 到 lookat 的旋轉
                                eye_vec = Gf.Vec3d(eye_pos[0], eye_pos[1], eye_pos[2])
                                lookat_vec = Gf.Vec3d(lookat_pos[0], lookat_pos[1], lookat_pos[2])
                                
                                # 設置相機變換
                                camera_transform = Gf.Matrix4d()
                                camera_transform.SetTranslate(eye_vec)
                                
                                # 計算朝向 lookat 的旋轉
                                forward = (lookat_vec - eye_vec).GetNormalized()
                                up = Gf.Vec3d(0, 0, 1)
                                right = Gf.Cross(forward, up).GetNormalized()
                                new_up = Gf.Cross(right, forward).GetNormalized()
                                
                                camera_transform.SetRow3(0, Gf.Vec4d(right[0], right[1], right[2], 0))
                                camera_transform.SetRow3(1, Gf.Vec4d(new_up[0], new_up[1], new_up[2], 0))
                                camera_transform.SetRow3(2, Gf.Vec4d(-forward[0], -forward[1], -forward[2], 0))
                                
                                camera.SetLocalTransform(camera_transform)
                                if show_debug:
                                    print(f"✅ 視角已設置（通過 viewport API）: eye={eye_pos}, lookat={lookat_pos}")
                                return
                    except Exception as e:
                        pass  # 如果 viewport API 不可用，繼續嘗試其他方法
                
                # 嘗試直接訪問 viewer（如果存在）
                if hasattr(unwrapped_env, 'viewer') and unwrapped_env.viewer is not None:
                    unwrapped_env.viewer.eye = eye_pos
                    unwrapped_env.viewer.lookat = lookat_pos
                    if show_debug:
                        print(f"✅ 視角已設置（通過 viewer）: eye={eye_pos}, lookat={lookat_pos}")
                    return
            
            # 如果都失敗，只在第一次打印提示
            if show_debug:
                print("\n" + "="*60)
                print("📹 視角設置提示")
                print("="*60)
                print("⚠️  無法通過代碼自動設置視角")
                print("   視角已通過 env_cfg.viewer 設置，但可能需要手動調整")
                print("\n   如果看不到機器人，請在 Isaac Sim 視窗中：")
                print("   • 使用滑鼠左鍵拖動：旋轉視角")
                print("   • 使用滑鼠滾輪：縮放")
                print("   • 使用滑鼠右鍵拖動：平移視角")
                print("   • 按 'F' 鍵：聚焦到選中的對象")
                print("\n   機器人應該在場景中心 (0, 0, 1) 附近")
                print("="*60 + "\n")
                
        except Exception as e:
            if show_debug:
                print(f"⚠️  設置視角時發生錯誤: {e}")
    
    # 在環境創建後設置視角
    if not args_cli.headless:
        print("📹 嘗試設置視角...")
        set_viewer_camera(show_debug=True)
    
    # 嘗試加載 VecNormalize（如果訓練時使用了）
    vec_normalize_path = model_path.parent / "vec_normalize.pkl"
    if vec_normalize_path.exists():
        print(f"📊 加載 VecNormalize: {vec_normalize_path}")
        env = VecNormalize.load(str(vec_normalize_path), env)
        env.training = False  # 評估時不使用訓練時的標準化
        env.norm_reward = False
    else:
        print("⚠️  未找到 VecNormalize 文件，跳過標準化")
    
    # 加載模型
    print(f"📥 加載 PPO 模型...")
    model = PPO.load(str(model_path), env=env)
    print("✅ 模型加載完成")
    
    # 創建視頻目錄
    if args_cli.record_video:
        video_dir = Path(args_cli.video_dir)
        video_dir.mkdir(parents=True, exist_ok=True)
        print(f"📹 視頻將保存到: {video_dir}")
    
    # 評估統計
    episode_rewards = []
    episode_lengths = []
    episode_success = []  # 是否成功完成（未提前終止）
    
    print("\n" + "=" * 80)
    print("🚀 開始評估...")
    print("=" * 80)
    
    # 重置環境
    print("🔄 重置環境...")
    try:
        obs = env.reset()
        print("✅ 環境重置成功")
    except Exception as e:
        print(f"❌ 環境重置失敗: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 在重置後再次設置視角（確保視角正確）
    # 等待一小段時間讓環境完全初始化，然後獲取機器人位置
    if not args_cli.headless:
        time.sleep(0.5)  # 等待 0.5 秒讓視圖和機器人初始化
        set_viewer_camera(show_debug=False)
        
        # 如果第一次設置失敗，再試一次（機器人可能需要更多時間初始化）
        time.sleep(0.3)
        set_viewer_camera(show_debug=False)
        
        # 根據參數決定是否暫停模擬以便截圖評估姿勢
        if args_cli.pause_on_reset:
            print("\n" + "=" * 80)
            print("⏸️  模擬已暫停，請截圖評估初始姿勢")
            print("   按空格鍵或點擊播放按鈕繼續評估")
            print("=" * 80)
            unwrapped_env = env.unwrapped
            sim = unwrapped_env.sim
            
            # 暫停時間軸
            try:
                from omni.isaac.core.utils.torch import get_current_stage
                from pxr import Usd
                import omni.timeline
                
                timeline = omni.timeline.get_timeline_interface()
                if timeline.is_playing():
                    timeline.pause()
                    print("✅ 模擬已暫停")
            except Exception as e:
                print(f"⚠️  無法暫停模擬: {e}")
                print("   請手動暫停模擬以截圖")
            
            # 等待用戶繼續（通過檢查模擬是否恢復播放）
            print("\n⏳ 等待模擬恢復播放...")
            try:
                timeline = omni.timeline.get_timeline_interface()
                while not timeline.is_playing() and simulation_app.is_running():
                    time.sleep(0.1)
                    sim.render()  # 保持渲染更新
                print("✅ 模擬已恢復播放，繼續評估...")
            except Exception as e:
                print(f"⚠️  無法檢測播放狀態: {e}")
                print("   請手動恢復播放後繼續")
                time.sleep(2.0)  # 給用戶時間手動操作
    
    # 當前 episode 的統計
    current_rewards = np.zeros(args_cli.num_envs)
    current_lengths = np.zeros(args_cli.num_envs, dtype=int)
    
    episode_count = 0
    step_count = 0
    start_time = time.time()
    
    # 獲取最大 episode 長度（用於判斷成功）
    try:
        max_episode_length = env.get_attr("max_episode_length", [0])[0]
    except:
        max_episode_length = 1000  # 默認值
    
    try:
        print(f"🔄 開始評估循環，目標: {args_cli.num_episodes} 個 episodes")
        while episode_count < args_cli.num_episodes:
            # 只在第一步設置視角（減少輸出）
            if not args_cli.headless and step_count == 0:
                set_viewer_camera(show_debug=False)
            
            # 預測動作
            try:
                action, _ = model.predict(obs, deterministic=True)
            except Exception as e:
                print(f"\n❌ 預測動作時發生錯誤: {e}")
                import traceback
                traceback.print_exc()
                break
            
            # 執行動作
            try:
                obs, reward, done_env, info = env.step(action)
            except Exception as e:
                print(f"\n❌ 執行動作時發生錯誤: {e}")
                import traceback
                traceback.print_exc()
                break
            
            # 更新統計
            current_rewards += reward
            current_lengths += 1
            step_count += 1
            
            # 檢查是否有環境完成
            if np.any(done_env):
                for i in range(args_cli.num_envs):
                    if done_env[i]:
                        # 記錄該環境的統計
                        episode_rewards.append(float(current_rewards[i]))
                        episode_lengths.append(int(current_lengths[i]))
                        
                        # 判斷是否成功（未提前終止，即達到最大步數）
                        # 如果 episode_length 接近 max_episode_length，認為成功
                        is_success = current_lengths[i] >= max_episode_length * 0.9
                        episode_success.append(is_success)
                        
                        episode_count += 1
                        print(f"\n📊 Episode {episode_count}/{args_cli.num_episodes}")
                        print(f"   獎勵: {current_rewards[i]:.2f}")
                        print(f"   長度: {current_lengths[i]} 步 (最大: {max_episode_length})")
                        print(f"   成功: {'✅' if is_success else '❌'}")
                        
                        # 重置該環境的統計
                        current_rewards[i] = 0.0
                        current_lengths[i] = 0
            
            # 如果有環境完成，重置它們
            if np.any(done_env):
                obs = env.reset()
                # 重置後再次設置視角（對齊到機器人）
                if not args_cli.headless:
                    time.sleep(0.2)  # 等待機器人初始化
                    set_viewer_camera(show_debug=False)
                    
                    # 根據參數決定是否暫停模擬以便截圖評估姿勢
                    if args_cli.pause_on_reset:
                        try:
                            import omni.timeline
                            unwrapped_env = env.unwrapped
                            sim = unwrapped_env.sim
                            timeline = omni.timeline.get_timeline_interface()
                            if timeline.is_playing():
                                timeline.pause()
                                print(f"\n⏸️  重置後已暫停，請截圖評估姿勢 (Episode {episode_count})")
                                print("   按空格鍵或點擊播放按鈕繼續...")
                                
                                # 等待用戶繼續
                                while not timeline.is_playing() and simulation_app.is_running():
                                    time.sleep(0.1)
                                    sim.render()  # 保持渲染更新
                                print("✅ 繼續評估...")
                        except Exception as e:
                            # 如果無法暫停，跳過
                            pass
            
            # 顯示進度
            if step_count % 100 == 0:
                elapsed = time.time() - start_time
                fps = step_count / elapsed if elapsed > 0 else 0
                print(f"\r⏱️  步數: {step_count} | FPS: {fps:.1f} | 完成: {episode_count}/{args_cli.num_episodes}", end="", flush=True)
    
    except KeyboardInterrupt:
        print("\n\n⚠️  評估被用戶中斷")
    except Exception as e:
        print(f"\n\n❌ 評估過程中發生錯誤: {e}")
        import traceback
        traceback.print_exc()
        print(f"\n   已完成的 episodes: {episode_count}")
        print(f"   總步數: {step_count}")
    
    # 計算統計結果
    elapsed_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("📈 評估結果")
    print("=" * 80)
    
    if len(episode_rewards) > 0:
        print(f"\n✅ 完成的 Episode 數: {len(episode_rewards)}")
        print(f"⏱️  總評估時間: {elapsed_time:.2f} 秒")
        print(f"🎯 平均獎勵: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
        print(f"📊 獎勵範圍: [{np.min(episode_rewards):.2f}, {np.max(episode_rewards):.2f}]")
        print(f"📏 平均 Episode 長度: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f} 步")
        print(f"📏 Episode 長度範圍: [{np.min(episode_lengths)}, {np.max(episode_lengths)}] 步")
        
        if len(episode_success) > 0:
            success_rate = np.mean(episode_success) * 100
            print(f"🎉 成功率: {success_rate:.1f}% ({np.sum(episode_success)}/{len(episode_success)})")
        
        print("\n📋 詳細結果:")
        for i, (reward, length, success) in enumerate(zip(episode_rewards, episode_lengths, episode_success), 1):
            status = "✅" if success else "❌"
            print(f"   Episode {i:2d}: 獎勵={reward:7.2f}, 長度={length:4d} 步 {status}")
    else:
        print("⚠️  沒有完成任何 episode")
    
    print("\n" + "=" * 80)
    print("✅ 評估完成")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    finally:
        # 關閉模擬應用
        simulation_app.close()

