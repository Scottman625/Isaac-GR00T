"""
將模仿學習（Behavior Cloning）模型轉換為 RSL-RL 可用的檢查點格式

此腳本用於將 Robomimic 或其他模仿學習框架訓練的模型轉換為
RSL-RL 可以加載的格式，以便進行強化學習微調。

使用方法:
    python scripts/convert_bc_to_rsl_rl.py \
        --bc_model_path ./logs/robomimic/biped_model.pth \
        --output_path ./logs/rsl_rl/biped_pretrained/model_0.pt \
        --obs_dim 47 \
        --action_dim 18
"""

import argparse
import os
import torch
import torch.nn as nn
from pathlib import Path


class SimpleBCPolicy(nn.Module):
    """簡單的行為克隆策略網絡（用於轉換）"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list = [256, 256, 256]):
        super().__init__()
        
        # 構建 MLP
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # 輸出層
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, obs):
        return self.network(obs)


def convert_bc_to_rsl_rl(
    bc_model_path: str,
    output_path: str,
    obs_dim: int,
    action_dim: int,
    hidden_dims: list = [256, 256, 256]
):
    """
    將 BC 模型轉換為 RSL-RL 檢查點格式
    
    Args:
        bc_model_path: BC 模型路徑（.pth 文件）
        output_path: 輸出 RSL-RL 檢查點路徑（.pt 文件）
        obs_dim: 觀察空間維度
        action_dim: 動作空間維度
        hidden_dims: 網絡隱藏層維度
    """
    print("=" * 80)
    print("🔄 BC 模型轉換為 RSL-RL 格式")
    print("=" * 80)
    
    # 1. 加載 BC 模型
    print(f"\n📥 加載 BC 模型: {bc_model_path}")
    try:
        bc_checkpoint = torch.load(bc_model_path, map_location='cpu')
        print(f"✅ BC 模型加載成功")
        
        # 嘗試提取模型權重（根據不同框架的格式）
        if isinstance(bc_checkpoint, dict):
            # 嘗試不同的鍵名
            if 'model' in bc_checkpoint:
                bc_state_dict = bc_checkpoint['model'].state_dict() if hasattr(bc_checkpoint['model'], 'state_dict') else bc_checkpoint['model']
            elif 'policy' in bc_checkpoint:
                bc_state_dict = bc_checkpoint['policy'].state_dict() if hasattr(bc_checkpoint['policy'], 'state_dict') else bc_checkpoint['policy']
            elif 'state_dict' in bc_checkpoint:
                bc_state_dict = bc_checkpoint['state_dict']
            elif 'net' in bc_checkpoint:
                bc_state_dict = bc_checkpoint['net'].state_dict() if hasattr(bc_checkpoint['net'], 'state_dict') else bc_checkpoint['net']
            else:
                # 假設整個字典就是 state_dict
                bc_state_dict = bc_checkpoint
        else:
            # 如果直接是模型對象
            bc_state_dict = bc_checkpoint.state_dict() if hasattr(bc_checkpoint, 'state_dict') else bc_checkpoint
        
        print(f"   找到 {len(bc_state_dict)} 個參數層")
        
    except Exception as e:
        print(f"❌ 加載 BC 模型失敗: {e}")
        raise
    
    # 2. 創建 RSL-RL 兼容的策略網絡
    print(f"\n🏗️  創建 RSL-RL 策略網絡")
    print(f"   觀察維度: {obs_dim}")
    print(f"   動作維度: {action_dim}")
    print(f"   隱藏層: {hidden_dims}")
    
    # 創建 Actor-Critic 結構（RSL-RL 使用）
    # 注意：RSL-RL 使用 ActorCritic 類，這裡我們只初始化 actor 部分
    actor = SimpleBCPolicy(obs_dim, action_dim, hidden_dims)
    
    # 3. 嘗試映射 BC 模型權重到 RSL-RL 結構
    print(f"\n🔄 映射權重...")
    
    actor_state_dict = actor.state_dict()
    matched_keys = []
    unmatched_keys = []
    
    # 嘗試匹配權重
    for rsl_key in actor_state_dict.keys():
        # 嘗試不同的命名模式
        possible_keys = [
            rsl_key,
            rsl_key.replace('network.', ''),
            rsl_key.replace('network.', 'net.'),
            rsl_key.replace('network.', 'policy.'),
            rsl_key.replace('network.', 'model.'),
        ]
        
        matched = False
        for bc_key in bc_state_dict.keys():
            # 檢查是否匹配（忽略前綴）
            bc_key_clean = bc_key.split('.')[-1] if '.' in bc_key else bc_key
            rsl_key_clean = rsl_key.split('.')[-1] if '.' in rsl_key else rsl_key
            
            if bc_key_clean == rsl_key_clean:
                # 檢查形狀是否匹配
                if bc_state_dict[bc_key].shape == actor_state_dict[rsl_key].shape:
                    actor_state_dict[rsl_key] = bc_state_dict[bc_key].clone()
                    matched_keys.append((bc_key, rsl_key))
                    matched = True
                    break
        
        if not matched:
            unmatched_keys.append(rsl_key)
    
    print(f"   ✅ 匹配 {len(matched_keys)} 個層")
    if unmatched_keys:
        print(f"   ⚠️  未匹配 {len(unmatched_keys)} 個層（將使用隨機初始化）")
    
    # 加載匹配的權重
    actor.load_state_dict(actor_state_dict, strict=False)
    
    # 4. 創建 RSL-RL 檢查點格式
    print(f"\n💾 創建 RSL-RL 檢查點...")
    
    # RSL-RL 檢查點格式
    rsl_rl_checkpoint = {
        'model_state_dict': {
            'a2c_network.actor_mlp.0.weight': actor.network[0].weight.data,
            'a2c_network.actor_mlp.0.bias': actor.network[0].bias.data,
            # 添加更多層...
        },
        # 或者直接保存 actor 網絡
        'actor_state_dict': actor.state_dict(),
        'obs_rms': None,  # 觀察標準化（如果有的話）
        'ret_rms': None,  # 獎勵標準化（如果有的話）
    }
    
    # 簡化版本：直接保存 actor 網絡
    # RSL-RL 的 runner.load() 會自動處理
    checkpoint = {
        'model_state_dict': actor.state_dict(),
        'optimizer_state_dict': None,  # 可以為 None，RL 會重新初始化
        'iter': 0,  # 迭代次數
    }
    
    # 5. 保存檢查點
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"   保存到: {output_path}")
    torch.save(checkpoint, output_path)
    
    print(f"\n✅ 轉換完成！")
    print(f"   檢查點已保存: {output_path}")
    print(f"\n📝 使用方式:")
    print(f"   isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \\")
    print(f"       --task Isaac-Biped-FeetInPlace-v0 \\")
    print(f"       --resume \\")
    print(f"       --load_run {Path(output_path).parent.name} \\")
    print(f"       --checkpoint {Path(output_path).name} \\")
    print(f"       --headless")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="將 BC 模型轉換為 RSL-RL 格式")
    parser.add_argument("--bc_model_path", type=str, required=True,
                        help="BC 模型路徑（.pth 文件）")
    parser.add_argument("--output_path", type=str, required=True,
                        help="輸出 RSL-RL 檢查點路徑（.pt 文件）")
    parser.add_argument("--obs_dim", type=int, default=47,
                        help="觀察空間維度（默認: 47）")
    parser.add_argument("--action_dim", type=int, default=18,
                        help="動作空間維度（默認: 18）")
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[256, 256, 256],
                        help="隱藏層維度（默認: 256 256 256）")
    
    args = parser.parse_args()
    
    convert_bc_to_rsl_rl(
        args.bc_model_path,
        args.output_path,
        args.obs_dim,
        args.action_dim,
        args.hidden_dims
    )


if __name__ == "__main__":
    main()
