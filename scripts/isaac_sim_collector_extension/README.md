# Isaac Sim Collector Extension

此擴展包裝了 `isaac_sim_collector.py` 腳本，使其可以在 Isaac Sim 中作為擴展執行。

## 使用方法

### 方法 1：使用擴展格式（推薦，使用 --ext 參數）

```bash
D:\code\Python\Isaac-GR00T\_isaac_sim\isaac-sim.bat --ext D:\code\Python\Isaac-GR00T\scripts\isaac_sim_collector_extension -- --urdf D:\code\Python\Isaac-GR00T\Robot.urdf --episodes 20 --length 200 --output D:\code\Python\Isaac-GR00T\biped_long_run_headless
```

注意：參數需要放在 `--` 之後。

### 方法 2：使用 Script Engine 參數（替代方法）

如果擴展方式無法工作，可以嘗試使用 Script Engine 參數：

```bash
D:\code\Python\Isaac-GR00T\_isaac_sim\isaac-sim.bat --/app/scriptEngine/filePath=D:\code\Python\Isaac-GR00T\scripts\isaac_sim_collector.py
```

（此方法可能不支持傳遞額外參數）

### 方法 3：在 Isaac Sim UI 中執行

1. 啟動 Isaac Sim
2. 打開 Script Editor（Window -> Script Editor）
3. 載入 `scripts/isaac_sim_collector.py`
4. 修改參數後執行

## 擴展結構

```
isaac_sim_collector_extension/
├── extension.toml          # 擴展配置文件
├── extension.py            # 擴展入口點
├── __init__.py            # Python 包初始化文件
└── README.md              # 本文件
```

## 問題排查

如果擴展無法載入：

1. 確認擴展目錄路徑正確
2. 檢查 `extension.toml` 文件格式
3. 查看 Isaac Sim 控制台的錯誤訊息
4. 嘗試方法 2 或方法 3

