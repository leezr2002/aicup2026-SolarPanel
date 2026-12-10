# AI CUP 2026 太陽能板瑕疵檢測與根因分析比賽 — `TEAM_10967` 完整可復現程式碼（Clean v5.2）

- **隊伍編號**：`TEAM_10967`
- **最終有效提交成績**：
  - **Private Leaderboard**：**`0.8923965`（Rank #18）**
  - **Public Leaderboard**：**`0.91574`**（`F1_TIoU = 0.87963`，`F1_TEXT = 1.00000`；`TIoU_crack = 0.99408`，`TIoU_solar_panel = 0.94915`，`TIoU_hotspot = 0.69566`）
- **提交檔案指紋**：`submission.json`（`6.13 MB`，`1,392` 影格，`64,648` 物件），SHA-256 = `81655d90995c66b6b6e280490585e38753cea9a0033d9a9d94b9dd9fbca1e14d`
- **合規聲明**：零 Public LB 調參（`use_public_lb_calibration=false`）、零全域空間座標特徵（`use_spatial_coords=false`）、零測試集人工標註；自製細粒度訓練標註（`data_extra/label_by_myself/`，僅標註官方訓練集 38 EO / 50 IR 影格，採嚴格案場互斥過濾）與其合成程式（`src/defect_bank.py`）均完整附於本庫。

---

## 1. 系統架構簡介

本系統採 **七階段單向解耦管線（Stage 0–6）**：
- **Stage 0（前處理）**：12 案場群組互斥 CV 切分、無監督 Ironbow 偽彩色色盤與 $32^3$ 弧長反推 LUT（`src/palette.py`）、訓練集純語料 BERTScore 中心句庫（`reason_bank.json`）。
- **Stage 1（類別無關幾何偵測）**：Mask R-CNN ResNet-50 FPN v2（EO 含 2×3 重疊切塊推論）+ 多尺度內縮 18% U-Net 分割器 + Corner Refiner v2（5 層殘差角點精修 + 品質頭）+ Exact PIL RasterFit 離散座標最佳化（`src/stage1_geo.py`）。
- **Stage 2（跨影格物理模組追蹤）**：三次多項式高通去趨勢 + 偽彩色 40 輪 Cauchy IRLS Pose-Graph（`16,339 → 1,863` 模組）+ 灰階 PCA-40 白化仿射追蹤（`11,669 → 8,307` 軌跡）；訓練集亦自動生成 `ir_oof_tracks.npy`（`src/stage2_track.py`）。
- **Stage 3（EO 裂紋偵測 Clean v5）**：6 通道 `[RGB, 同影格兄弟殘差]` 雙骨幹（EfficientNetV2-S + ConvNeXt-Tiny）Top-2 + LSE Spatial-MIL，100% 真實裂紋正樣本 + 真實／Reinhard 合成鳥糞硬負樣本 + `FocalSpatialBCE` 空間監督（`src/stage3_eo_v5.py`）。
- **Stage 4（IR 基礎熱斑集成）**：Direct-RGB 6-ch `IR v5`（含白飽和與暗核回捲物理模擬）+ `IR v3` + `IR v2` 集成 + 邊界安全 Bonferroni Z-score + 灰階 1/3 旁路二極體條紋檢驗與熱型態比對（`src/stage4_ir_v5.py`, `src/stage_v5_consensus.py`）。
- **Stage 5（偽彩色 IR 領域自適應 2 輪嚴格一致 OOF 自訓練 v5.2）**：超飽和暗核修復（`dc_boost=305.0`）+ 單影格無監督 k-NN 相似日照兄弟相減 + `train/IR` 監督式 Stage-4 v5 嚴重度錨點 $S_k$ + 幾何接線盒守衛 + 三大零座標零 BatchNorm 架構（7-ch GroupNorm `CoordFreeSiblingMILNet` + 雙尺度 4-ch LayerNorm `TargetMaskedConvNeXt` 含 35% 合成鄰居溢光硬負樣本）兩輪 5-Fold 模組互斥 OOF 自訓練（`src/stage5_ir_v52.py`）。
- **Stage 6（跨視角物理統一與官方檢核）**：物理模組多數決標籤與成因統一、強制執行官方 `make_submission.py --check` 與輸出 SHA-256 溯源清單（`src/stage6_assemble.py`）。

---

## 2. 環境需求與安裝步驟

### 2.1 原始開發與實測硬體環境
- **作業系統**：Windows 11（64-bit）
- **CPU**：Intel Core Ultra 5 125H
- **系統記憶體（RAM）**：16 GB
- **GPU**：NVIDIA GeForce RTX 5070 Ti × 1（16 GB VRAM，原生支援 `bfloat16`）
- **Python / 框架**：Python `3.11.16`（conda 環境）、PyTorch `2.14.0+cu132`、TorchVision `0.29.0+cu132`（亦完全相容 Linux / Colab 上 PyTorch `>= 2.4.0` 與 CUDA 11.8 / 12.1 / 12.4 / 13.2）

### 2.2 安裝步驟

```bash
# 1. 取得本專案
git clone https://github.com/leezr2002/aicup2026-SolarPanel.git
cd aicup2026-SolarPanel

# 2. 建立 Python 3.11 虛擬環境（任選 Conda 或 venv）
conda create -n aicup2026_solar python=3.11 -y
conda activate aicup2026_solar

# 3. 安裝 PyTorch（請依您的 CUDA 版本調整，例如 CUDA 12.4）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. 安裝其餘相依套件
pip install -r requirements.txt
```

### 2.3 下載已訓練模型權重（託管於本 Repo GitHub Releases `v1.0.0`）

```bash
# (選項 A) 僅下載 6.36 MB 快速驗證包（純 CPU 10 秒復現完全一致之 Private LB submission.json）
python download_weights.py --bundle quick-verify

# (選項 B) 下載全部 23 個已訓練模型權重（約 2.13 GB，供純推論從原始測試影像完整復現）
python download_weights.py --bundle infer

# (選項 C) 同時下載兩者
python download_weights.py --bundle all
```

> 所有權重壓縮檔於下載後會自動比對 SHA-256 並解壓至 `weights/`。

---

## 3. 資料放置目錄結構與檔案說明

請向 AI CUP 2026 官方下載競賽資料集，並依下表放置於專案根目錄之 `data/` 下（自製訓練集細粒度標註已隨本 repo 附於 `data_extra/label_by_myself/`，程式會自動讀取，無需額外複製）：

```text
aicup2026-SolarPanel/
├── config.yaml                          # 全管線超參數與相對路徑設定檔
├── reproduce.py                         # 統一單一入口腳本（test / quick-verify / infer / train）
├── download_weights.py                  # GitHub Releases 模型權重自動下載與 SHA-256 驗證腳本
├── requirements.txt / environment.yml   # Python 執行環境定義
├── data/                                # ← 請放置 AI CUP 2026 官方競賽資料集
│   ├── 9_16_train_set/
│   │   └── train/
│   │       ├── EO/{image/, label/}      # 1,046 張訓練 EO 影像與官方標註
│   │       └── IR/{image/, label/}      # 1,046 張訓練 IR 影像與官方標註
│   ├── 9_30_test_set/
│   │   └── 9_30_test_set/
│   │       └── test/
│   │           ├── EO/image/            # 696 張測試 EO 影像
│   │           └── IR/image/            # 696 張測試 IR 影像（496 灰階 + 200 偽彩色）
│   ├── SolarDefectDataset_supplement/
│   │   └── train_groups.csv             # 官方 12 個案場群組對照表（G01..G12）
│   └── evaluation_kit/
│       └── author-kit_1012/
│           ├── test_images.csv          # 官方 1,392 張測試影像清單
│           └── make_submission.py       # 官方提交格式檢核腳本
├── data_extra/
│   └── label_by_myself/                 # 本隊自製訓練集細粒度標註（902 KB，已內附於 repo）
│       ├── EO/                          # 38 個訓練 EO 細粒度 LabelMe JSON
│       └── IR/                          # 50 個訓練 IR 細粒度 LabelMe JSON
├── weights/                             # 由 download_weights.py 自動下載解壓
│   ├── stage1_geo/                      # 5 個幾何權重（Mask R-CNN EO/IR, U-Net, Corner Refiner EO/IR）
│   ├── stage3_eo_v5/                    # 4 個 EO v5 雙骨幹雙種子完整權重
│   ├── stage4_ir_v2/                    # 6 個 IR v2 完整權重
│   ├── stage4_ir_v3/                    # 4 個 IR v3 完整權重
│   ├── stage4_ir_v5/                    # 4 個 IR v5 Direct-RGB 6-ch 完整權重
│   └── v52_scores_bundle/               # 快速 CPU 驗證包（供 --mode quick-verify 使用）
├── src/                                 # 前處理、資料合成、訓練、推論、自訓練與後處理完整程式碼
└── tests/                               # 離線單元與合規測試（test_pipeline_smoke.py）
```

---

## 4. 完整執行指令

### 4.1 執行離線單元與合規測試（純 CPU，< 5 秒）

```bash
python -B reproduce.py --mode test
```

### 4.2 快速 CPU 位元級一致性驗證（純 CPU，約 10 秒）

使用 `download_weights.py --bundle quick-verify` 下載之分數包，重新執行 Stage 5 v5.2 雙分支篩選、Stage 6 物理模組統一與官方 `make_submission.py --check`，可直接驗證與 Private LB 提交檔 **位元級完全一致（bit-for-bit identical）**：

```bash
python -B reproduce.py --mode quick-verify --device cpu --run-name repro_quick_verify
```

### 4.3 只用已訓練權重進行完整推論（GPU 建議 8–16 GB VRAM，約 3–4.9 小時）

直接從原始測試影像（`1,392` 張）載入 `weights/` 中全部 23 個已訓練權重，依序執行 Stage 0（色盤與語料庫）→ Stage 1 幾何偵測與 RasterFit → Stage 2 追蹤 → Stage 3 EO v5 推論 → Stage 4 IR v5+v3+v2 推論與灰階物理規則 → Stage 5 v5.2 偽彩色 2 輪 OOF 自訓練 → Stage 6 組裝與官方檢核：

```bash
python -B reproduce.py --mode infer --device cuda:0 --run-name repro_infer_v52
```

### 4.4 從頭完整訓練至產生最終提交檔（GPU 建議 16 GB+ VRAM）

從官方原始 `data/` 與 `data_extra/label_by_myself/` 完全從零訓練所有階段模型（自動下載官方 PyTorch COCO / ImageNet 預訓練初始權重與 HuggingFace `bert-base-chinese`）並輸出最終提交檔：

```bash
python -B reproduce.py --mode train --device cuda:0 --run-name repro_train_v52
```

---

## 5. 預期輸出檔案與重現性說明

執行完成後，於 `runs/<run_name>/stage6_final/` 產生：
1. **`submission.json`**（約 `6.13 MB`，`1,392 / 1,392` 張影像、`64,648` 個物件：`63,260` `solar_panel`、`1,336` `hotspot`、`52` `crack`）
2. **`provenance_manifest.json`**（包含完整檔案 SHA-256 指紋、類別計數、成因分佈、官方 `make_submission.py --check` 通過紀錄）

### 預期硬體需求、實測執行時間與隨機差異範圍

| 執行模式 / 階段 | 實測硬體（RTX 5070 Ti 16GB）執行時間 | 峰值 GPU 記憶體 | 結果一致性與隨機差異說明 |
| :--- | :---: | :---: | :--- |
| `--mode test` | `< 5 秒`（純 CPU） | 0 GB | 100% 決定性通過全部單元測試 |
| `--mode quick-verify` | `~7–10 秒`（純 CPU） | 0 GB | **位元級 100% 一致**（SHA-256 完全相同） |
| `--mode infer`（1,392 張測試影像全推論） | **`~3–4.9 小時`**（視 PCIe / eGPU 與 CPU 核心速度而定；本機外接 RTX 5070 Ti 實測全程 `292.8 分鐘`）<br>• Stage 1 IR/EO 幾何：`36.1 + 143.3 min`<br>• Stage 2 追蹤：`~8.5 min`<br>• Stage 3 EO v5 推論：`15.6 min`<br>• Stage 4 IR 推論與規則：`59.6 min`<br>• Stage 5 v5.2 2 輪 SSL：`28.9 min`<br>• Stage 6 組裝與檢查：`0.1 min` | `~5.8 GB` | 同硬體環境完整 `--mode infer` 實測可 **100% 復現最終提交檔**；跨 GPU 架構／CUDA 版本時，Stage 5 v5.2 測試時自訓練可能產生 `±1–3` 顆邊界偽彩色模組變動（預期總分差異 `< ±0.004`） |
| `--mode train`（全階段從零訓練＋推論） | **`~8.8 小時`**<br>• Stage 1 幾何訓練＋推論：`~2.2 h`<br>• Stage 3 EO v5 (10 模型)：`~1.1 h`<br>• Stage 4 IR v2+v3+v5 (35 模型)：`~4.2 h`<br>• Stage 2/5/6：`~0.4 h`（含快取建構與推論共約 `8.8 h`） | `~11.5 GB`<br>（`bfloat16` AMP） | 已固定隨機種子（`seed=2026`, `cudnn.deterministic=True`）；跨 GPU 硬體與 cuDNN 核心版本重新訓練可能產生輕微浮點非決定性差異（預估 `F1_TIoU` 變動範圍約 `±0.005–0.010`，`F1_TEXT` 維持 `1.0000`） |
