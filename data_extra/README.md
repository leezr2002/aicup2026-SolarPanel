# 自製訓練集細粒度標註資料說明（`data_extra/label_by_myself`）

本目錄收錄本隊於**官方訓練集（`train/EO` 與 `train/IR`）**上使用 LabelMe 進行之細粒度內部區域補標（總計 `88` 個 JSON 檔，約 `902 KB`），**100% 未觸及任何測試集影像**。

## 檔案與標註統計

| 子目錄 | 對應官方資料集 | JSON 檔案數 | 細粒度標註類別與數量 | 用途與防洩漏機制 |
| :--- | :--- | :---: | :--- | :--- |
| `EO/` | 官方 `train/EO` | 38 | `normal_cell` (809), `background` 鳥糞/反光/雜草 (200), `crack_C_cell` (120), `crack_D_cell` (119), `crack_B_cell` (118), `crack_E_cell` (94), `crack_A_cell` (21), `true_plane` (15), `neglected_crack` (13), `crack_A_dot` (7) | 1. 建構鳥糞／反光硬負樣本（真實與 Reinhard 色彩匹配貼圖，嚴格標為 `y=0`）<br>2. 提供 `FocalSpatialBCE` 10×10 空間熱圖監督（`v5` 停用合成裂紋正樣本）<br>3. 訓練負池排除 13 處 `neglected_crack`（驗證時維持 100% 原始官方 GT） |
| `IR/` | 官方 `train/IR` | 50 | `benign_hot` 接線盒微溫/反光 (83), `hotspot_region` (64), `hotspot_point` (52), `neglected_hotpot` (8) | 1. 萃取純溫升 $\Delta T$ 模板進行物理熱疊加與 1/3 旁路條紋合成（見 `src/defect_bank.py`）<br>2. 同步於目標板與兄弟板注入 `benign_hot` 抑制系統性接線盒誤報<br>3. 訓練負池排除 8 處 `neglected_hotpot`（驗證時維持 100% 原始官方 GT） |

## 嚴格零洩漏保證

1. 所有標註僅建立於官方訓練集影格，**零測試集人工標註**。
2. 每個萃取出的模板皆綁定來源案場 `group`（`G01`–`G12`），於 3-Fold Group-Disjoint CV 中強制篩選 `tpl_group not in val_groups`。
3. 所有本地驗證分數皆嚴格以**未修改之官方原始 GT** 計算。
4. 程式（`src/defect_bank.py` 與 `src/stage3_eo_v5.py`）會自動優先讀取 `data/9_16_train_set/train/{EO,IR}/label_by_myself`，若未手動複製，則自動讀取本目錄 `data_extra/label_by_myself/{EO,IR}`。
