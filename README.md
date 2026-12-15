# 中文語音辨識（RNN / CTC）— DeepSpeech2 風格模型與 LM 解碼

> 將中文語音音檔轉為文字的 Kaggle 語音辨識競賽解法：log-mel 特徵 + 多重資料增強 + Conv/BiGRU/CTC 模型，解碼端結合 beam search、char-level n-gram 語言模型與詞典校正。

## 亮點 / 成果

- **Kaggle Public Score 16.70707、Private Score 14.93927**（Mean Levenshtein Distance，字元層級，越低越好）。
- **240 維聲學特徵**：80 維 log-mel spectrogram 加上 delta / delta-delta，每段音訊個別正規化。
- **五種資料增強**：VTLN、Gaussian Noise、TimeStretch、PitchShift 與 SpecAugment（頻率/時間遮罩），提升對說話者與錄音條件變化的泛化能力。
- **解碼端三重校正**：CTC beam search（beam width 預設 50）+ 訓練集自建的 char-level 3-gram 語言模型 + 詞典最近詞校正（Levenshtein 距離），有效降低錯字率。
- **端到端自動化流程**：單一 notebook 完成資料分割、訓練（25 epoch、保存最佳模型）、逐 epoch 驗證與測試集推論，直接產出可上傳 Kaggle 的 submission。

## 技術棧

| 類別 | 技術 |
|------|------|
| 語言 / 框架 | Python 3.8、PyTorch、torchaudio |
| 音訊特徵 | librosa（log-mel spectrogram、delta 特徵） |
| 資料增強 | audiomentations（Gaussian Noise / TimeStretch / PitchShift）、nlpaug（VTLN）、SpecAugment |
| 模型 | DeepSpeech2 風格：2 層卷積 + 3 層 BiGRU + CTC loss |
| 解碼 | CTC beam search、char-level 3-gram LM、python-Levenshtein 詞典校正 |
| 其他 | pandas、scikit-learn、tqdm |

## 系統架構 / 方法

```text
語音音檔
  → log-mel spectrogram（80 維）+ delta / delta-delta（共 240 維），逐段正規化
  → 資料增強（僅訓練集）：VTLN / Gaussian Noise / TimeStretch / PitchShift / SpecAugment
  → DeepSpeech2 風格模型：2 層卷積（降採樣與局部特徵）+ 3 層 BiGRU（雙向上下文）
  → CTC loss 訓練（無需逐幀對齊標註）
  → 解碼：CTC beam search + char-level 3-gram LM 加權 + 詞典校正
  → 辨識文字
```

- **特徵抽取**：80 維 log-mel spectrogram 加 delta / delta-delta 共 240 維，每段音訊正規化。
- **模型架構**：DeepSpeech2 風格，2 層卷積 + 3 層 BiGRU，以 CTC loss 訓練。
- **解碼流程**：CTC beam search（beam width 可調），結合 char-level n-gram LM（3-gram，於訓練集文本自建），並可選用詞典校正，將辨識結果修正為詞典中 Levenshtein 距離最近的詞。
- **驗證方式**：自動分割 train/valid，每 epoch 計算 validation 的 mean Levenshtein distance，並以 beam search + LM + 詞典校正的完整解碼結果評估，保存最佳模型。

### 主要可調參數

| 參數 | 說明 | 預設值 |
|------|------|--------|
| `BEAM_WIDTH` | beam search 寬度 | 50 |
| `LM_ALPHA` | 語言模型權重 | 0.4 |
| `INS_BONUS` | 插入懲罰 | -0.1 |
| `USE_LEXICON_CORRECTION` | 是否啟用詞典校正 | — |

## 專案結構

```text
3-taiwanese-speech-recognition/
├── test.ipynb   # 完整流程 notebook：特徵、增強、模型、訓練、解碼與推論
├── report.md    # 方法概述、分數結果與改進建議
└── README.md
```

競賽資料（需自行放置，路徑依 notebook 設定）：

```text
data/
├── train/train/train.csv        # 訓練集標註
├── train/train/train/           # 訓練音檔
├── train/train/lexicon.txt      # 詞典（可選校正）
├── test-random/test-random/     # 測試音檔
└── submission.csv               # 測試集 id
```

## 如何執行

### 1. 安裝環境

```bash
conda create -n ml python=3.8
conda activate ml
pip install torch torchaudio librosa audiomentations nlpaug pandas tqdm python-Levenshtein scikit-learn
```

### 2. 準備資料

依上方資料結構將競賽資料放入 `data/`（若路徑不同，請調整 notebook 內的路徑設定）。

### 3. 執行 notebook

開啟 `test.ipynb` 並依序執行所有 cell：

1. **訓練**：自動分割 train/valid，訓練 25 epoch，保存最佳模型。
2. **驗證**：每 epoch 計算 mean Levenshtein，並以 beam search + LM + 詞典校正解碼。
3. **推論**：以最佳模型對測試集推論，產生 `output_rnn/submission_rnn.csv`，可直接上傳 Kaggle。

若需調整增強、模型或特徵，請參考 notebook 相關 cell；若遇到套件缺失，請補裝對應 Python package。

## 實驗結果

評分指標為 **Mean Levenshtein Distance**（字元層級，越低越好）：

| 指標 | 分數 |
|------|------|
| Kaggle Public Score | **16.70707** |
| Kaggle Private Score | **14.93927** |

### 分析

**優點**

- 增強多樣，提升模型泛化能力。
- 解碼結合語言模型與詞典校正，有效降低錯字率。
- 結構簡潔，訓練/推論流程自動化。

**限制**

- 語言模型僅用簡易 n-gram，未用更強的 word/char LM（如 KenLM）。
- 詞典校正效果受詞典覆蓋率影響，部分口語或新詞無法修正。
- 模型架構未用更深層或更複雜的 attention / transformer。

### 改進方向

- **解碼**：嘗試更大 beam width（如 100~200），或以 KenLM / ctcdecode 進行 rescoring。
- **特徵**：嘗試不同 n_mels（如 128）、不同 CMVN 策略（per-utterance vs global）。
- **增強**：加入 RIR（房間脈衝響應）、頻率遮罩、TTA（推論時多版本平均）。
- **模型**：加深 RNN 層數、改用 BiLSTM，或嘗試 Conformer / Transformer。
- **訓練**：SortaGrad、bucketing、EMA/SWA、早停與更細緻的 LR 排程。
- **詞典**：擴充 lexicon，提升校正覆蓋率。

詳細報告見 [`report.md`](./report.md)。
