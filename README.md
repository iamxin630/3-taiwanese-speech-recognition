# NYCU-IAlI-ML2025-RNN: Mandarin Speech Recognition (RNN/CTC)

## 專案簡介
本專案為語音辨識競賽（Kaggle），目標為將中文語音音檔轉為文字，評分指標為 Mean Levenshtein Distance（字元層級，越低越好）。

## 主要技術
- 特徵：log-mel spectrogram + delta/delta-delta
- 增強：VTLN、Gaussian Noise、TimeStretch、PitchShift、SpecAugment
- 模型：DeepSpeech2 風格 Conv + BiGRU + CTC
- 解碼：升級版 CTC beam search + char-level n-gram LM + 詞典校正

## 環境安裝
建議使用 conda 虛擬環境：
```bash
conda create -n ml python=3.8
conda activate ml
pip install torch torchaudio librosa audiomentations nlpaug pandas tqdm python-Levenshtein scikit-learn
```

## 資料結構
- `data/train/train/train.csv`：訓練集標註
- `data/train/train/train/`：訓練音檔
- `data/test-random/test-random/`：測試音檔
- `data/submission.csv`：測試集 id
- `data/train/train/lexicon.txt`：詞典（可選校正）

## 執行流程
1. 開啟 `data/test.ipynb`，依序執行所有 cell
2. 訓練：自動分割 train/valid，訓練 25 epoch，保存最佳模型
3. 驗證：每 epoch 計算 mean Levenshtein，並 beam search + LM + 詞典校正
4. 推論：用最佳模型對測試集推論，產生 `output_rnn/submission_rnn.csv`

## 主要可調參數
- `BEAM_WIDTH`：beam search 寬度（預設 50）
- `LM_ALPHA`：語言模型權重（預設 0.4）
- `INS_BONUS`：插入懲罰（預設 -0.1）
- `USE_LEXICON_CORRECTION`：是否啟用詞典校正

## 產生提交檔
執行 Notebook 最後一段，會自動產生 `output_rnn/submission_rnn.csv`，可直接上傳 Kaggle。

## 其他
- 若需調整增強/模型/特徵，請參考 Notebook 相關 cell。
- 若遇到套件缺失，請補裝對應 Python package。
# 3-taiwanese-speech-recognition-iamxin630
