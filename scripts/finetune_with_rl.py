"""
使用強化學習微調模仿學習模型

此腳本展示了完整的流程：
1. 從模仿學習模型開始
2. 轉換為 RSL-RL 格式
3. 使用強化學習進行微調

完整流程示例：
    # 步驟 1: 轉換 BC 模型
    python scripts/convert_bc_to_rsl_rl.py \
        --bc_model_path ./logs/robomimic/biped_model.pth \
        --output_path ./logs/rsl_rl/biped_pretrained/model_0.pt \
        --obs_dim 47 \
        --action_dim 18
    
    # 步驟 2: 使用 RSL-RL 微調
    isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
        --task Isaac-Biped-FeetInPlace-v0 \
        --resume \
        --load_run biped_pretrained \
        --checkpoint model_0.pt \
        --headless \
        --num_envs 4096 \
        --max_iterations 1000
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_bc_to_rsl_rl_conversion(
    bc_model_path: str,
    output_dir: str,
    obs_dim: int = 47,
    action_dim: int = 18,
    hidden_dims: list = [256, 256, 256]
):
    """運行 BC 到 RSL-RL 的轉換"""
    print("=" * 80)
    print("步驟 1: 轉換 BC 模型為 RSL-RL 格式")
    print("=" * 80)
    
    output_path = Path(output_dir) / "model_0.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        sys.executable,
        "scripts/convert_bc_to_rsl_rl.py",
        "--bc_model_path", bc_model_path,
        "--output_path", str(output_path),
        "--obs_dim", str(obs_dim),
        "--action_dim", str(action_dim),
        "--hidden_dims"] + [str(d) for d in hidden_dims]
    
    print(f"執行: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True)
    
    return str(output_path)


def run_rl_finetuning(
    checkpoint_path: str,
    task: str = "Isaac-Biped-FeetInPlace-v0",
    num_envs: int = 4096,
    max_iterations: int = 1000,
    headless: bool = True,
    isaaclab_script: str = "IsaacLab/isaaclab.bat"
):
    """運行強化學習微調"""
    print("\n" + "=" * 80)
    print("步驟 2: 使用強化學習微調")
    print("=" * 80)
    
    checkpoint_path = Path(checkpoint_path)
    load_run = checkpoint_path.parent.name
    checkpoint_name = checkpoint_path.name
    
    cmd = [
        isaaclab_script,
        "-p",
        "IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py",
        "--task", task,
        "--resume",
        "--load_run", load_run,
        "--checkpoint", checkpoint_name,
        "--num_envs", str(num_envs),
        "--max_iterations", str(max_iterations),
    ]
    
    if headless:
        cmd.append("--headless")
    
    print(f"執行: {' '.join(cmd)}")
    print("\n注意：這將啟動 Isaac Sim，可能需要一些時間...")
    
    # 注意：這裡只是打印命令，實際執行需要用戶手動運行
    # 因為 isaaclab.bat 需要特殊環境
    print("\n請手動執行以下命令：")
    print(" ".join(cmd))


def main():
    parser = argparse.ArgumentParser(
        description="完整的模仿學習到強化學習微調流程"
    )
    
    # BC 模型參數
    parser.add_argument("--bc_model_path", type=str, required=True,
                        help="BC 模型路徑")
    parser.add_argument("--output_dir", type=str, default="./logs/rsl_rl/biped_pretrained",
                        help="輸出目錄")
    parser.add_argument("--obs_dim", type=int, default=47,
                        help="觀察空間維度")
    parser.add_argument("--action_dim", type=int, default=18,
                        help="動作空間維度")
    
    # RL 微調參數
    parser.add_argument("--task", type=str, default="Isaac-Biped-FeetInPlace-v0",
                        help="Isaac Lab 任務名稱")
    parser.add_argument("--num_envs", type=int, default=4096,
                        help="並行環境數量")
    parser.add_argument("--max_iterations", type=int, default=1000,
                        help="最大訓練迭代次數")
    parser.add_argument("--headless", action="store_true", default=True,
                        help="無頭模式訓練")
    
    # 流程控制
    parser.add_argument("--skip_conversion", action="store_true",
                        help="跳過轉換步驟（如果已經轉換過）")
    parser.add_argument("--skip_rl", action="store_true",
                        help="跳過 RL 微調步驟（只做轉換）")
    
    args = parser.parse_args()
    
    # 步驟 1: 轉換模型
    if not args.skip_conversion:
        checkpoint_path = run_bc_to_rsl_rl_conversion(
            args.bc_model_path,
            args.output_dir,
            args.obs_dim,
            args.action_dim
        )
    else:
        checkpoint_path = Path(args.output_dir) / "model_0.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"檢查點不存在: {checkpoint_path}")
    
    # 步驟 2: RL 微調
    if not args.skip_rl:
        run_rl_finetuning(
            checkpoint_path,
            args.task,
            args.num_envs,
            args.max_iterations,
            args.headless
        )
    
    print("\n" + "=" * 80)
    print("✅ 流程完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
