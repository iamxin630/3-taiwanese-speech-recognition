# 專案報告：3-taiwanese-speech-recognition-iamxin630

## 1. 方法概述
- 特徵抽取：log-mel spectrogram（80維）+ delta/delta-delta（共240維），每段音訊正規化。
- 資料增強：訓練集加入 VTLN（nlpaug）、Gaussian Noise、TimeStretch、PitchShift（audiomentations），SpecAugment（頻率/時間遮罩）。
- 模型架構：DeepSpeech2 風格，2層卷積 + 3層 BiGRU，CTC loss 訓練。
- 解碼流程：CTC beam search（beam width可調），結合 char-level n-gram LM（3-gram，訓練集自建），並可選用詞典校正（Levenshtein距離最近詞）。

## 2. 分數結果
- Kaggle Public Score：16.70707
- Kaggle Private Score：14.93927
- 評分指標：Mean Levenshtein Distance（字元層級，越低越好）

## 3. 分析與優缺點
### 優點
- 增強多樣，提升模型泛化能力
- 解碼結合語言模型與詞典校正，有效降低錯字率
- 結構簡潔，訓練/推論流程自動化

### 缺點
- 語言模型僅用簡易 n-gram，未用更強 word/char LM（如 KenLM）
- 詞典校正效果受詞典覆蓋率影響，部分口語或新詞無法修正
- 模型架構未用更深層或更複雜 attention/transformer

## 4. 改進建議
- 解碼：可嘗試更大 beam width（如 100~200），或用 KenLM/ctcdecode 進行 rescoring
- 特徵：嘗試不同 n_mels（如128）、不同 CMVN策略（per-utterance vs global）
- 增強：加入 RIR（房間脈衝）、頻率遮罩、TTA（推論時多版本平均）
- 模型：加深 RNN 層數、改用 BiLSTM、或嘗試 Conformer/Transformer
- 訓練：SortaGrad、bucketing、EMA/SWA、早停與更細緻 LR 排程
- 詞典：擴充 lexicon，提升校正覆蓋率

## 5. 參考
- Notebook: `data/test.ipynb`（完整流程與程式碼）
- 主要套件：PyTorch, torchaudio, librosa, audiomentations, nlpaug, python-Levenshtein

---
如需進一步自動化參數搜尋、TTA、或更進階語言模型，請聯絡作者或參考 Notebook 內註解。
