# Isaac Lab vs Isaac Sim 使用建議

## 架構關係

```
Isaac Lab (高層 API)
    ↓
Isaac Sim (底層引擎)
    ↓
Omniverse Kit
```

**重要**：不應該"嵌套"啟動（Isaac Lab → Isaac Sim → Kit），而應該選擇一種方式。

## 兩種方式對比

### 方式 1：直接使用 Isaac Sim（當前實現）

**使用場景**：
- 簡單的數據收集腳本
- 需要直接控制 USD stage
- 使用擴展系統（--ext 參數）

**優點**：
- ✅ 更輕量，啟動快
- ✅ 直接控制底層 API
- ✅ 可以使用擴展系統

**缺點**：
- ❌ API 較低層，需要更多手動管理
- ❌ 與 Isaac Lab 環境不兼容

**啟動方式**：
```bash
._isaac_sim\isaac-sim.bat --ext scripts/isaac_sim_collector_extension -- --urdf Robot.urdf ...
```

### 方式 2：使用 Isaac Lab（推薦如果項目已使用 Isaac Lab）

**使用場景**：
- 項目已經使用 Isaac Lab 進行訓練/評估
- 需要與其他 Isaac Lab 環境集成
- 需要標準化的環境管理

**優點**：
- ✅ 更高級的 API，更簡潔
- ✅ 與 Isaac Lab 生態系統兼容
- ✅ 更好的環境和資源管理
- ✅ 標準化的配置系統

**缺點**：
- ❌ 不能使用 --ext 擴展系統
- ❌ 需要正確的 Isaac Lab 環境設置

**啟動方式**：
```bash
python scripts/isaac_lab_collector.py --urdf Robot.urdf --episodes 20 --length 200 --output output_dir
```

## 建議

### 如果您的項目已經使用 Isaac Lab：

**✅ 推薦使用 Isaac Lab 方式** (`isaac_lab_collector.py`)

原因：
1. 與現有代碼庫一致
2. 可以重用 Isaac Lab 的環境和工具
3. 更容易維護和集成

### 如果只是簡單的數據收集：

**✅ 可以使用直接 Isaac Sim 方式** (`isaac_sim_collector.py` + 擴展)

原因：
1. 更簡單直接
2. 啟動更快
3. 不需要完整的 Isaac Lab 設置

## 實現狀態

- ✅ `isaac_sim_collector.py` - 已實現（使用擴展系統）
- ⚠️ `isaac_lab_collector.py` - 框架已創建，需要完成實現

## 如何選擇

1. **檢查您的項目**：
   - 是否已經在使用 Isaac Lab 的環境類？
   - 是否有其他腳本使用 `SimulationApp`？

2. **如果已有 Isaac Lab 設置**：
   - 使用 `isaac_lab_collector.py`
   - 完成其實現（參考 `isaac_sim_collector.py`）

3. **如果只是獨立收集數據**：
   - 使用 `isaac_sim_collector.py` + 擴展系統
   - 當前實現已經可用

## 不推薦的做法

❌ **不要嵌套啟動**：
```bash
# 錯誤：不要在 Isaac Lab 內啟動 Isaac Sim
python isaac_lab_script.py  # 內部啟動 isaac-sim.bat --ext ...
```

✅ **選擇一種方式並堅持使用**

