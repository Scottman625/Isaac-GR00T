# 從數據收集到強化學習微調的快速開始腳本
# 使用方法: .\scripts\quick_start_rl_finetuning.ps1

param(
    [string]$DataDir = "./biped_long_run_headless",
    [string]$TaskName = "Isaac-Biped-Custom-v0",
    [int]$ObsDim = 47,
    [int]$ActionDim = 18,
    [int]$BCEpochs = 1000,
    [int]$RLIterations = 1000,
    [int]$NumEnvs = 4096
)

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "從數據到 RL 微調完整流程" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# 步驟 1: 轉換數據格式
Write-Host "`n[步驟 1/4] 轉換數據格式 (LeRobot -> HDF5)..." -ForegroundColor Yellow
$hdf5Path = Join-Path $DataDir "dataset.hdf5"

# 檢查是否使用自定義環境格式
$useCustomFormat = $false
if ($TaskName -like "*Custom*" -or $TaskName -like "*Biped*") {
    $useCustomFormat = $true
    Write-Host "檢測到自定義環境，將轉換觀察格式以匹配 biped_env.py" -ForegroundColor Cyan
    python scripts/convert_to_hdf5.py `
        --input_dir $DataDir `
        --output $hdf5Path `
        --num_joints $ActionDim `
        --target_pose_file "biped_env_cfg.py" `
        --convert_to_biped_env_format
} else {
    python scripts/convert_to_hdf5.py --input_dir $DataDir --output $hdf5Path
}

if (-not (Test-Path $hdf5Path)) {
    Write-Host "❌ 數據轉換失敗！" -ForegroundColor Red
    exit 1
}
Write-Host "✅ 數據轉換完成: $hdf5Path" -ForegroundColor Green

# 步驟 2: 訓練 BC 模型
Write-Host "`n[步驟 2/4] 訓練模仿學習模型 (BC)..." -ForegroundColor Yellow
$bcLogDir = "./logs/robomimic/biped_bc"
New-Item -ItemType Directory -Force -Path $bcLogDir | Out-Null

$bcCommand = ".\IsaacLab\isaaclab.bat -p IsaacLab/scripts/imitation_learning/robomimic/train.py " +
    "--task $TaskName " +
    "--algo bc " +
    "--dataset $hdf5Path " +
    "--log_dir $bcLogDir " +
    "--epochs $BCEpochs " +
    "--normalize_training_actions"

Write-Host "執行命令: $bcCommand" -ForegroundColor Gray
Invoke-Expression $bcCommand

$bcModelPath = Join-Path $bcLogDir "models/model_epoch_$BCEpochs.pth"
if (-not (Test-Path $bcModelPath)) {
    Write-Host "⚠️  BC 模型未找到，請檢查訓練是否成功完成" -ForegroundColor Yellow
    Write-Host "預期路徑: $bcModelPath" -ForegroundColor Gray
} else {
    Write-Host "✅ BC 模型訓練完成: $bcModelPath" -ForegroundColor Green
}

# 步驟 3: 轉換模型格式
Write-Host "`n[步驟 3/4] 轉換模型格式 (BC -> RSL-RL)..." -ForegroundColor Yellow
$rlLogDir = "./logs/rsl_rl/biped_pretrained"
New-Item -ItemType Directory -Force -Path $rlLogDir | Out-Null
$rlCheckpointPath = Join-Path $rlLogDir "model_0.pt"

if (Test-Path $bcModelPath) {
    python scripts/convert_bc_to_rsl_rl.py `
        --bc_model_path $bcModelPath `
        --output_path $rlCheckpointPath `
        --obs_dim $ObsDim `
        --action_dim $ActionDim `
        --hidden_dims 256 256 256
    
    if (Test-Path $rlCheckpointPath) {
        Write-Host "✅ 模型轉換完成: $rlCheckpointPath" -ForegroundColor Green
    } else {
        Write-Host "❌ 模型轉換失敗！" -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "⚠️  跳過模型轉換（BC 模型不存在）" -ForegroundColor Yellow
}

# 步驟 4: RL 微調
Write-Host "`n[步驟 4/4] 強化學習微調..." -ForegroundColor Yellow
if (Test-Path $rlCheckpointPath) {
    $rlCommand = ".\IsaacLab\isaaclab.bat -p IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py " +
        "--task $TaskName " +
        "--resume " +
        "--load_run biped_pretrained " +
        "--checkpoint model_0.pt " +
        "--headless " +
        "--num_envs $NumEnvs " +
        "--max_iterations $RLIterations"
    
    Write-Host "執行命令: $rlCommand" -ForegroundColor Gray
    Write-Host "`n開始 RL 微調訓練..." -ForegroundColor Cyan
    Invoke-Expression $rlCommand
} else {
    Write-Host "⚠️  跳過 RL 微調（檢查點不存在）" -ForegroundColor Yellow
}

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "流程完成！" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "BC 模型: $bcLogDir" -ForegroundColor Gray
Write-Host "RL 檢查點: $rlLogDir" -ForegroundColor Gray
