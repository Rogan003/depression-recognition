# Depression Estimation from Audio Recordings and Textual Transcripts of Clinical Interviews

## Author
Veselin Roganović, Faculty of Technical Sciences, University of Novi Sad

## Project Overview & Introduction
Depression is one of the leading causes of disability worldwide, affecting over 300 million people. Timely and accurate diagnosis is critical, yet clinical interviews can suffer from diagnostic subjectivity, patient communication barriers, and social stigma. 

This project investigates the potential of machine learning to automatically estimate depression severity using acoustic features from audio recordings and semantic patterns from text transcripts. The algorithms are trained on the **Extended Distress Analysis Interview Corpus (E-DAIC)**, which consists of clinical interviews conducted by a virtual conversational agent named Ellie. The interviews are annotated with **Patient Health Questionnaire-8 (PHQ-8)** scores, a validated measure ranging from `0` to `24` where a score of `10` or higher indicates clinical depression.

In total, **17 different models (9 acoustic and 8 textual)** were developed, evaluated, and benchmarked on an independent test split using three core metrics:
- **Mean Absolute Error (MAE)**
- **Root Mean Squared Error (RMSE)**
- **Pearson Correlation Coefficient**

This system is designed to provide clinicians with objective, auxiliary diagnostic feedback rather than replacing human expertise.

## Project Objectives
- **Acoustic Analysis:** Extract complex audio features and evaluate machine learning architectures (ranging from traditional regression to self-supervised speech transformers) for clinical severity estimation.
- **Linguistic Analysis:** Develop, compare, and fine-tune natural language processing models to extract semantic and emotion-related indicators of depression from transcripts.
- **Comparison & Benchmarking:** Conduct a comprehensive evaluation of 17 distinct modeling approaches and benchmark them against standard baselines and state-of-the-art literature.
- **Interpretability & Clinical Utility:** Explore model representations (e.g., attention weights and feature importances) to understand key acoustic and linguistic markers of depression and assess limitations for clinical deployment.

---

## Implementation & Methodology
The 17 implemented models are categorized into acoustic and textual processing pipelines:

### 1. Acoustic Models (9 Approaches)
- **Traditional ML (MFCC + SVR):** Extraction of Mel-Frequency Cepstral Coefficients (MFCCs) coupled with a linear Support Vector Regressor (SVR).
- **Convolutional Neural Network (CNN):** A custom 2D CNN architecture trained directly on acoustic log-mel spectrograms.
- **WavLM:** Extraction of rich, self-supervised acoustic representations from pretrained WavLM, modeled via RBF SVR.
- **Wav2Vec2:** Extracting embeddings from pretrained Wav2Vec2, modeled via linear SVR.
- **HuBERT:** Utilizing Hidden-Unit BERT (HuBERT) self-supervised embeddings with an RBF SVR.
- **Audeering (Emotion-Fine-tuned Wav2Vec2):** Extracting features from a Wav2Vec2 model specifically fine-tuned for speech emotion recognition, mapped via ElasticNet regression.
- **Audeering + Autoencoder + Attention:** Reducing the dimensionality of Audeering features using an autoencoder, followed by an Attention Pooling mechanism and RBF SVR.
- **Transformer-over-Transformer (Transformer x2):** A hierarchical model employing an additional Transformer Encoder with an Attention-based Pooling mechanism over extracted audio representations.
- **Emotion Window Probability Statistics:** Computing frame-level and windowed emotion probabilities using pretrained models, summarizing them into statistical features, and regressing via ElasticNet.

### 2. Textual Models (8 Approaches)
- **Traditional TF-IDF:** Character- and word-level TF-IDF representations combined with ElasticNet regression.
- **Hybrid TF-IDF + MPNet:** Filtering transcript sentences using TF-IDF keywords before extracting dense sentence embeddings with MPNet, regressed via ElasticNet.
- **BERT Embeddings (Mean Pooling):** Extracting sentence representations from pretrained BERT, mapped via linear SVR.
- **MPNet Embeddings (Mean Pooling):** Generating semantic vectors with MPNet, mapped via linear SVR.
- **Deep Attention Pooling Network:** A full deep neural network trained end-to-end using an Attention Pooling mechanism over MPNet sentence representations to dynamically weight the most clinically relevant parts of the interview.
- **DistilRoBERTa Fine-tuning:** End-to-end fine-tuning of a pretrained DistilRoBERTa model specifically for the PHQ-8 regression task.
- **Emotion Profile Mapping:** Building a structured text-based emotional profile of interviews, regressed via ElasticNet.
- **Zero-Shot Prompting (LLM):** Formulating precise zero-shot prompts for the FLAN-T5 model to estimate PHQ-8 scores directly.

---

## Results & Discussion

### Acoustic Models Performance
| Model | CV MAE | CV RMSE | CV Pearson | Test MAE | Test RMSE | Test Pearson |
| :--- | :---: | :---: |:----------:| :---: | :---: |:------------:|
| **MFCC** | 4.98 | 6.22 |    0.07    | 5.40 | 6.73 |     0.24     |
| **CNN** | 4.87 | 6.19 |    0.05    | 5.63 | 7.08 |     0.17     |
| **WavLM** | 4.44 | 5.64 |    0.37    | 5.26 | 6.36 |     0.36     |
| **Wav2Vec2** | 4.76 | 6.22 |    0.20    | 5.75 | 7.78 |     0.16     |
| **HuBERT** | 4.35 | 5.53 |    0.38    | 5.30 | 6.44 |     0.30     |
| **Audeering** | 4.23 | 5.18 |    0.52    | 4.76 | 6.04 |     0.41     |
| **Audeering (Att.)** | 4.07 | 5.01 |    0.59    | 5.67 | 7.35 |     0.24     |
| **Transformer x2** | — | — |     —      | **4.62** | **6.04** |   **0.46**   |
| **Emotion (Window)** | 4.86 | 5.98 |    0.23    | 5.51 | 6.87 |     0.08     |

### Textual Models Performance
| Model | CV MAE | CV RMSE | CV Pearson | Test MAE | Test RMSE | Test Pearson |
| :--- | :---: | :---: |:----------:| :---: | :---: |:------------:|
| **TF-IDF** | 4.38 | 5.36 |    0.48    | 4.93 | 5.96 |     0.46     |
| **TF-IDF + MPNet** | 4.64 | 5.72 |    0.36    | 4.77 | 5.90 |     0.41     |
| **BERT (Mean)** | 4.41 | 5.52 |    0.50    | 4.62 | 5.92 |     0.50     |
| **MPNet (Mean)** | 3.77 | 4.79 |    0.62    | 4.15 | 5.38 |     0.55     |
| **Deep Attention Net** | **3.75** | **4.89** |  **0.61**  | **3.80** | **5.34** |   **0.59**   |
| **D. RoBERTa** | 4.17 | 5.23 |    0.44    | 4.67 | 5.74 |     0.52     |
| **Emotion Profile** | 4.61 | 5.70 |    0.40    | 5.20 | 6.19 |     0.33     |
| **Zero-shot FLAN-T5** | 5.54 | 6.91 |   -0.05    | 6.38 | 7.81 |    -0.15     |

### Benchmark and Literature Comparison
To put the performance in context, the table below compares the best-performing acoustic and textual models from this work with standard baselines and published literature:

| Model                                         | Test MAE ↓ | Test RMSE ↓ | Test Pearson ↑ |
|:----------------------------------------------| :---: | :---: |:--------------:|
| **Baselines**                                 | | |                |
| *Predict-the-mean Baseline*                   | 5.43 | 6.54 |      0.00      |
| *DAIC-WOZ Audio Baseline (Williamson et al.)* | 5.36 | 6.74 |       —        |
| **Literature Works**                          | | |                |
| *AVEC 2019 Baseline (Multimodal)*             | — | 6.37 |       —        |
| *Yin et al. (Multimodal)*                     | — | 5.50 |       —        |
| *Ray et al. (Multimodal)*                     | 4.02 | 4.73 |      0.67      |
| *Sadeghi et al. (Textual)*                    | 4.26 | 5.36 |       —        |
| *Alhanai et al. (Textual - DAIC-WOZ dev)*     | 5.18 | 6.38 |       —        |
| *Alhanai et al. (Acoustic - DAIC-WOZ dev)*    | 5.13 | 6.50 |       —        |
| **My Best Acoustic Models**                   | | |                |
| *Transformer x2*                              | 4.62 | 6.04 |      0.46      |
| *Audeering*                                   | 4.76 | 6.04 |      0.41      |
| **My Best Textual Models**                    | | |                |
| *Deep Attention Net (MPNet + Att.)*           | **3.80** | **5.34** |    **0.59**    |
| *MPNet (Mean Embedding)*                      | 4.15 | 5.38 |      0.55      |

### Discussion of Key Findings
1. **Linguistic Superiority:** Textual models consistently outperform acoustic models. Transcripts capture semantic content, explicit expressions of mood (e.g., words like `depressed`, `therapy`, `lonely`), and stable linguistic markers. Conversely, raw acoustic signals are highly susceptible to noise, room acoustics, overlapping speech, and speaker-specific vocal characteristics, making acoustic generalization challenging on small datasets.
2. **The Power of Attention Pooling:** The **Deep Attention Pooling Network (MPNet + Attention)** achieved the best overall results (Test MAE: `3.80`, RMSE: `5.34`, Pearson: `0.59`). This model dynamically weighs the clinical relevance of different transcript segments rather than treating all sentences equally. Crucially, it outperformed several multimodal literature works, including the AVEC 2019 baseline (RMSE: `6.37`) and Yin et al. (RMSE: `5.50`), despite using text alone.
3. **Advanced Acoustic Benchmarks:** Among acoustic approaches, self-supervised features fine-tuned for emotion (`Audeering`) and hierarchical transformer modeling (`Transformer x2`) yielded the best results, significantly improving over MFCC and CNN baselines.
4. **Clinical Limitations:** Despite promising benchmarks, the models are **not ready for standalone clinical use**. An average error of `3` to `5` PHQ-8 points can easily lead to a misclassification of depression severity (e.g., classifying moderate depression as mild). The Pearson correlation (up to `0.59`) shows a moderate, not strong, relationship. Lastly, the E-DAIC dataset's small sample size (a few hundred subjects) limits the generalizability to broader patient populations.

---

## Further Steps & Future Work
To transition these findings into a robust, clinically viable diagnostic assistant, several directions are proposed:

1. **Multimodal Fusion:**
   Currently, acoustic and textual models are evaluated in isolation. A natural next step is to combine these modalities. Implementing **early fusion** (concatenating learned representations) or **late fusion** (combining model prediction probabilities) would allow the system to leverage both *what* is said (text) and *how* it is said (audio). Studies (e.g., Ray et al.) have demonstrated that multimodal approaches yield the most robust performance.

2. **Incorporating Video & Non-Verbal Features:**
   Clinical interviews are rich in visual, non-verbal diagnostic markers such as facial expressions, gaze patterns, head movements, and micro-expressions. Incorporating video features (e.g., via OpenFace or facial action units) alongside audio and text would complete a 3D clinical evaluation profile.

3. **Leveraging SOTA Multimodal Large Language Models (VLAMs):**
   Instead of training isolated transformers, future research should leverage state-of-the-art **Vision-Language-Audio Models (VLAMs)** and Multimodal LLMs (such as GPT-4o, Gemini, or open-source equivalents like Video-LLaVA and specialized speech-language models). These models can process audio, transcript, and video context natively in a unified sequence, capturing complex cross-modal interactions that traditional architectures miss.

4. **Stronger Models Running on Better Hardware:**
   LOCAL hardware limitations restricted my ability to fine-tune the largest model variations. Utilizing high-performance computing clusters with modern GPUs/TPUs would allow for:
   - Full end-to-end fine-tuning of large speech models (e.g., WavLM-large, full Whisper variants).
   - Fine-tuning larger language models (e.g., LLaMA, RoBERTa-large, or clinical-specific language models like ClinicalBERT).

5. **Advanced Data Augmentation:**
   To overcome E-DAIC's limited sample size, advanced data augmentation should be introduced:
   - *Acoustic:* Speed perturbation, pitch shifting, background noise injection, and synthetic voice generation.
   - *Textual:* Back-translation, context-aware word replacements, and LLM-assisted synthetic interview paraphrasing.

6. **Explainability & Clinical Trust:**
   To facilitate clinical adoption, interpretability tools like **SHAP** and **LIME** should be integrated to explain predictions. Visualizing the specific attention weights of the text and highlighting vocal markers (like pitch jitter or speech rate drops) would help clinicians trust and verify the system's recommendations.