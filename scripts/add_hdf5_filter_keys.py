"""
為 HDF5 文件添加 filter keys，用於分割訓練和驗證集

使用方法:
    python scripts/add_hdf5_filter_keys.py --input dataset.hdf5 --train_ratio 0.8
"""

import argparse
import h5py
import numpy as np
from pathlib import Path


def add_filter_keys(input_path: str, train_ratio: float = 0.8, seed: int = 42):
    """
    為 HDF5 文件添加 train 和 valid filter keys
    
    Args:
        input_path: HDF5 文件路徑
        train_ratio: 訓練集比例（默認 0.8，即 80% 訓練，20% 驗證）
        seed: 隨機種子
    """
    input_path = Path(input_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"文件不存在: {input_path}")
    
    print("=" * 80)
    print("添加 HDF5 Filter Keys")
    print("=" * 80)
    print(f"輸入文件: {input_path}")
    print(f"訓練集比例: {train_ratio:.1%}")
    print(f"驗證集比例: {1-train_ratio:.1%}")
    
    # 設置隨機種子
    np.random.seed(seed)
    
    # 打開文件（讀寫模式）
    with h5py.File(input_path, "r+") as f:
        if "data" not in f:
            raise ValueError("HDF5 文件中沒有 'data' 組")
        
        data_group = f["data"]
        
        # 獲取所有 demo keys
        demo_keys = sorted([key for key in data_group.keys() if key.startswith("demo_")])
        
        if len(demo_keys) == 0:
            raise ValueError("HDF5 文件中沒有找到任何 demo")
        
        print(f"\n找到 {len(demo_keys)} 個 demonstrations")
        
        # 隨機打亂
        shuffled_keys = demo_keys.copy()
        np.random.shuffle(shuffled_keys)
        
        # 分割訓練和驗證集
        num_train = int(len(shuffled_keys) * train_ratio)
        train_keys = shuffled_keys[:num_train]
        valid_keys = shuffled_keys[num_train:]
        
        print(f"訓練集: {len(train_keys)} 個 demonstrations")
        print(f"驗證集: {len(valid_keys)} 個 demonstrations")
        
        # 創建 mask 組（如果不存在）
        if "mask" not in f:
            f.create_group("mask")
        
        mask_group = f["mask"]
        
        # 刪除現有的 filter keys（如果存在）
        if "train" in mask_group:
            print("\n刪除現有的 'train' filter key...")
            del mask_group["train"]
        if "valid" in mask_group:
            print("刪除現有的 'valid' filter key...")
            del mask_group["valid"]
        
        # 創建 filter keys
        # 將字符串轉換為字節數組（HDF5 需要）
        train_keys_bytes = np.array([key.encode('utf-8') for key in train_keys], dtype='S')
        valid_keys_bytes = np.array([key.encode('utf-8') for key in valid_keys], dtype='S')
        
        mask_group.create_dataset("train", data=train_keys_bytes)
        mask_group.create_dataset("valid", data=valid_keys_bytes)
        
        print(f"\n已創建 filter keys:")
        print(f"  mask/train: {len(train_keys)} 個 demonstrations")
        print(f"  mask/valid: {len(valid_keys)} 個 demonstrations")
        
        # 顯示一些示例
        if len(train_keys) > 0:
            print(f"\n訓練集示例: {train_keys[:3]}...")
        if len(valid_keys) > 0:
            print(f"驗證集示例: {valid_keys[:3]}...")
        
        print(f"\n完成！")


def main():
    parser = argparse.ArgumentParser(description="為 HDF5 文件添加 filter keys")
    parser.add_argument("--input", type=str, required=True, help="HDF5 文件路徑")
    parser.add_argument("--train_ratio", type=float, default=0.8, 
                       help="訓練集比例（默認: 0.8，即 80%% 訓練，20%% 驗證）")
    parser.add_argument("--seed", type=int, default=42, help="隨機種子（默認: 42）")
    
    args = parser.parse_args()
    
    add_filter_keys(args.input, args.train_ratio, args.seed)


if __name__ == "__main__":
    main()
