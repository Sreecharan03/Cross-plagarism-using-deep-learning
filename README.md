# Multilingual Plagiarism Detection System
### B.Tech Final Year Project | Deep Learning | NLP | PyTorch + Streamlit

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [Why Is This Problem Important?](#2-why-is-this-problem-important)
3. [What Makes This Project Special?](#3-what-makes-this-project-special)
4. [Key Results Achieved](#4-key-results-achieved)
5. [Complete Project Architecture (Big Picture)](#5-complete-project-architecture-big-picture)
6. [Phase-by-Phase Breakdown (Full Plan)](#6-phase-by-phase-breakdown-full-plan)
   - [Phase 1: Data Collection & Preparation](#phase-1-data-collection--preparation)
   - [Phase 2: Embedding Generation](#phase-2-embedding-generation)
   - [Phase 3: Model Training](#phase-3-model-training)
   - [Phase 4: Web Application](#phase-4-web-application)
7. [Project Folder Structure Explained](#7-project-folder-structure-explained)
8. [Deep Dive: The Dataset](#8-deep-dive-the-dataset)
9. [Deep Dive: The Embeddings](#9-deep-dive-the-embeddings)
10. [Deep Dive: The Neural Network Models](#10-deep-dive-the-neural-network-models)
11. [Deep Dive: The Streamlit App](#11-deep-dive-the-streamlit-app)
12. [Core Concepts Explained (For Freshers)](#12-core-concepts-explained-for-freshers)
13. [Technology Stack](#13-technology-stack)
14. [How to Run the Project](#14-how-to-run-the-project)
15. [Common Questions & Answers](#15-common-questions--answers)

---

## 1. What Is This Project?

This is a **deep learning-based plagiarism detection system** that can determine whether two pieces of text are plagiarized from each other. What makes it unique is that it works across **two languages** — English and Hindi — and can even detect when someone has **translated** a Hindi text into English (or vice versa) to disguise plagiarism.

Think of it like this: If a student copies a Wikipedia article from Hindi and submits it translated in English, traditional plagiarism tools (like Turnitin) that only do string matching will **miss it entirely**. Our system catches it because it understands the **meaning** of text, not just the words.

**In simple terms:** You give it two paragraphs of text (in any combination of English/Hindi), and it tells you a **plagiarism percentage** — how likely one was copied from the other.

---

## 2. Why Is This Problem Important?

- Academic plagiarism is a growing problem in universities, especially in India where students write in both English and Hindi.
- Traditional plagiarism tools only compare text character-by-character. They fail completely when:
  - The text is **paraphrased** (same meaning, different words)
  - The text is **translated** from one language to another
  - Sentences are **reordered**
- This project solves all three problems using AI.

---

## 3. What Makes This Project Special?

| Feature | Traditional Tools | Our System |
|---|---|---|
| Direct copy detection | Yes | Yes |
| Paraphrase detection | Partial | Yes (semantic understanding) |
| Cross-lingual (Hindi↔English) | No | Yes |
| Deep learning based | No | Yes (CNN + BiLSTM) |
| Real-time web interface | Sometimes | Yes (Streamlit) |
| Languages supported | Usually English only | English + Hindi |

---

## 4. Key Results Achieved

| Metric | Score |
|---|---|
| Test Accuracy (overall) | **95.40%** |
| Cross-lingual Accuracy | **87.50%** |
| Model Architecture | Hybrid CNN-BiLSTM + Attention |
| Embedding Dimension | 300D (MUSE aligned FastText) |
| Total Training Pairs | 792 plagiarism pairs |

---

## 5. Complete Project Architecture (Big Picture)

```
RAW DATA (Wikipedia Articles)
         |
         v
  [Notebook 1: Data Prep]
  - Collect 869 English + 46 Hindi articles
  - Clean and preprocess text
  - Generate 792 synthetic plagiarism pairs
         |
         v
  [Notebook 2: Embeddings]
  - Load FastText (cc.en.300, cc.hi.300)
  - Train Word2Vec on our corpus
  - Align Hindi↔English using MUSE Procrustes
  - Every word → 300-dimensional vector
         |
         v
  [Notebook 3: Model Training]
  - Train CNN model (local pattern detection)
  - Train BiLSTM model (sequential context)
  - Train Hybrid CNN-BiLSTM (best of both)
  - Siamese architecture for similarity comparison
         |
         v
  [app_plagiarism_detector.py]
  - Streamlit web application
  - User pastes two texts
  - Model predicts plagiarism score
  - Explains why it thinks so
```

---

## 6. Phase-by-Phase Breakdown (Full Plan)

### Phase 1: Data Collection & Preparation

**Notebook:** `notebooks/01_data_collection_and_prep.ipynb`

**Goal:** Build a clean dataset of articles and create labeled training pairs.

#### Step 1A: Collect English Articles
- Used the **Wikipedia API** to download articles in bulk
- Targeted 7 categories: Science, Technology, History, Geography, Literature, Philosophy, Arts
- Collected **869 English articles** (originally aimed for ~2000, 869 successfully collected)
- Each article stored with: `title`, `text`, `url`, `category`, `length`, `language`

#### Step 1B: Collect Hindi Articles
- Same Wikipedia API approach, but for Hindi Wikipedia
- Collected **46 Hindi articles** in the Science category (विज्ञान)
- Hindi articles are shorter (avg 5,649 chars vs 35,941 for English)

#### Step 1C: Text Preprocessing
- **English:** Lowercase, remove special characters, tokenize into sentences
- **Hindi:** Unicode normalization for Devanagari script, remove non-Devanagari noise
- Output: `data/processed/english_processed.json` and `data/processed/hindi_processed.json`
- Each processed article has: `cleaned_text`, `sentences[]`, `num_sentences`, `cleaned_length`

#### Step 1D: Generate Synthetic Plagiarism Pairs
Because real plagiarism data is scarce (people don't share their plagiarized work!), we **artificially create** 4 types of plagiarism pairs:

| Type | Description | Count |
|---|---|---|
| **Direct Copy** | Exact same text copied | 200 pairs |
| **Paraphrased** | Same content, different words (synonyms, reordering) | 300 pairs |
| **Cross-lingual** | Hindi original → English translation | 92 pairs |
| **Semantic** | Same meaning, restructured sentences | 200 pairs |
| **Total** | | **792 pairs** |

Saved to: `data/synthetic/plagiarism_pairs.json`

Each pair has:
```json
{
  "original": "despite his ardent support of the war...",
  "plagiarized": "despite his ardent support of the war...",
  "plagiarism_type": "direct_copy",
  "similarity_score": 1.0,
  "source_id": "Giovanni_Gentile",
  "source_language": "en",
  "target_language": "en"
}
```

---

### Phase 2: Embedding Generation

**Notebook:** `notebooks/n2_cell_embedding_setup.ipynb`

**Goal:** Convert words into meaningful numerical vectors so the neural network can understand them.

#### What is an Embedding?
Think of each word as a point in 3D space (we actually use 300D). Words with similar meanings are placed close together. For example:
- "king" and "queen" are close
- "dog" and "cat" are close
- "dog" and "mathematics" are far apart

#### Step 2A: Load Pre-trained FastText Embeddings
- **FastText** (by Facebook AI) is pre-trained on billions of web pages
- We use the "Common Crawl" models: `cc.en.300.vec` (English) and `cc.hi.300.vec` (Hindi)
- 300 dimensions = 300 numbers per word
- These are stored as `.vec.gz` (compressed) files in `embeddings/`

#### Step 2B: Train Custom Word2Vec
- We also trained **Word2Vec** specifically on our Wikipedia corpus
- This captures domain-specific language patterns
- Config: 300 dimensions, skip-gram, window=5, min_count=2, 10 epochs
- Saved as: `embeddings/word2vec_english.model` and `embeddings/word2vec_hindi.model`

#### Step 2C: Bilingual Alignment (The Key Innovation!)
This is the most important step for cross-lingual detection.

**Problem:** English embeddings and Hindi embeddings live in completely separate vector spaces. The word "physics" in English and "भौतिकी" in Hindi have no mathematical relationship.

**Solution: Procrustes Alignment**
1. We use **MUSE** (Multilingual Unsupervised and Supervised Embeddings from Facebook AI)
2. Download a bilingual dictionary of 15,000 Hindi-English word pairs (e.g., "dog" = "कुत्ता")
3. Use these known pairs to learn a **rotation matrix** that maps Hindi vector space onto English vector space
4. After alignment: "भौतिकी" (Hindi for physics) and "physics" (English) have very similar vectors!

```
Before alignment:
  "physics" [en]: [0.3, 0.8, -0.2, ...]
  "भौतिकी" [hi]: [0.9, -0.1, 0.7, ...]  ← completely different

After alignment:
  "physics" [en]:  [0.3, 0.8, -0.2, ...]
  "भौतिकी" [hi]:  [0.31, 0.79, -0.21, ...] ← nearly identical!
```

Files produced:
- `embeddings/aligned_embeddings/muse_english_aligned.pkl` — English word vectors (aligned)
- `embeddings/aligned_embeddings/muse_hindi_aligned.pkl` — Hindi word vectors (aligned to English space)
- `embeddings/aligned_embeddings/hindi_to_english_alignment_matrix.npy` — The learned rotation matrix

---

### Phase 3: Model Training

**Notebook:** `notebooks/notebook_03_training_setup.ipynb`

**Goal:** Train neural networks that learn to classify text pairs as plagiarized or not.

#### The Core Idea: Siamese Network
Instead of looking at one text at a time, we look at **two texts simultaneously** and compare them. This is called a **Siamese Network** (named after Siamese twins who are joined together).

```
Text 1 ──→ [Encoder] ──→ Feature Vector 1 ──┐
                                              ├──→ [Similarity Layer] ──→ Plagiarism Score
Text 2 ──→ [Encoder] ──→ Feature Vector 2 ──┘
```

The same encoder processes both texts (shared weights). Then the similarity layer decides if the features are similar enough to be plagiarism.

#### Three Models Trained

**Model 1: CNN (Convolutional Neural Network)**
- Uses convolutional filters like image recognition, but on text sequences
- Filter sizes: 3, 4, 5 (captures 3-word, 4-word, 5-word patterns)
- Good at: detecting local patterns like specific phrases
- Fast training and inference
- Saved as: `models/cnn_model.pth`

**Model 2: BiLSTM (Bidirectional Long Short-Term Memory)**
- Reads the text forward AND backward simultaneously
- Has an **attention mechanism** — learns which words matter most
- Good at: understanding full sentences and long-range dependencies
- Saved as: `models/bilstm_model.pth`

**Model 3: Hybrid CNN-BiLSTM (Best Model — Used in Production)**
- Combines CNN and BiLSTM in parallel
- CNN captures local n-gram patterns; BiLSTM captures the full context
- Features from both are concatenated and fused
- Achieves 95.40% accuracy
- Saved as: `models/hybrid_cnn_bilstm_model.pth`

#### Training Configuration (`models/training_config.json`)
```json
{
  "embedding_dim": 300,
  "max_seq_length": 100,
  "batch_size": 32,
  "num_epochs": 10,
  "learning_rate": 0.001,
  "cnn_num_filters": 128,
  "cnn_filter_sizes": [3, 4, 5],
  "lstm_hidden_dim": 256,
  "lstm_num_layers": 2,
  "lstm_bidirectional": true,
  "train_ratio": 0.70,
  "val_ratio": 0.15,
  "test_ratio": 0.15
}
```

#### Data Split
- 70% of 792 pairs → Training (554 pairs)
- 15% → Validation (118 pairs, used during training to tune model)
- 15% → Test (118 pairs, used once at the end to report final accuracy)

---

### Phase 4: Web Application

**File:** `app_plagiarism_detector.py`

**Goal:** A user-friendly web interface anyone can use without knowing any code.

Built with **Streamlit** — a Python library that turns Python scripts into web apps.

---

## 7. Project Folder Structure Explained

```
plagiarism_detection/
│
├── app_plagiarism_detector.py      ← The web application (run this!)
│
├── notebooks/                      ← Jupyter notebooks (the pipeline)
│   ├── 01_data_collection_and_prep.ipynb    ← Phase 1: Data
│   ├── n2_cell_embedding_setup.ipynb        ← Phase 2: Embeddings
│   └── notebook_03_training_setup.ipynb     ← Phase 3: Training
│
├── data/
│   ├── raw/                        ← Original scraped data
│   │   ├── english_articles.json   ← 869 English Wikipedia articles
│   │   └── hindi_articles.json     ← 46 Hindi Wikipedia articles
│   │
│   ├── processed/                  ← Cleaned and tokenized data
│   │   ├── english_processed.json  ← 863 articles (cleaned)
│   │   └── hindi_processed.json    ← Hindi articles (cleaned)
│   │
│   └── synthetic/                  ← Generated training pairs
│       ├── plagiarism_pairs.json   ← 792 labeled text pairs
│       └── generation_stats.json   ← Stats about the pairs
│
├── embeddings/
│   ├── cc.en.300.vec(.gz)          ← FastText English (300D, pre-trained)
│   ├── cc.hi.300.vec(.gz)          ← FastText Hindi (300D, pre-trained)
│   ├── word2vec_english.model      ← Our custom Word2Vec (English)
│   ├── word2vec_hindi.model        ← Our custom Word2Vec (Hindi)
│   ├── fasttext_english.pkl        ← FastText English (pickled dict)
│   ├── fasttext_hindi.pkl          ← FastText Hindi (pickled dict)
│   ├── embedding_config.json       ← Word2Vec training hyperparameters
│   │
│   └── aligned_embeddings/         ← Cross-lingual aligned vectors
│       ├── muse_english_aligned.pkl         ← English vectors (MUSE aligned)
│       ├── muse_hindi_aligned.pkl           ← Hindi vectors (in English space)
│       ├── hindi_to_english_alignment_matrix.npy  ← Rotation matrix W
│       ├── alignment_matrix_iterative.npy   ← Iteratively refined matrix
│       ├── muse_en-hi.txt                   ← English→Hindi dictionary
│       ├── muse_hi-en.txt                   ← Hindi→English dictionary
│       ├── wiki.en.align.vec                ← Pre-aligned English vectors
│       ├── wiki.hi.align.vec                ← Pre-aligned Hindi vectors
│       ├── train_dictionary.pkl             ← 12,000 bilingual word pairs
│       └── test_dictionary.pkl              ← 3,000 validation pairs
│
└── models/
    ├── cnn_model.pth                ← Trained CNN model weights
    ├── bilstm_model.pth             ← Trained BiLSTM model weights
    ├── hybrid_cnn_bilstm_model.pth  ← Best model (used in production)
    ├── training_config.json         ← Hyperparameters used for training
    ├── datasets.pkl                 ← Prepared train/val/test datasets
    ├── cnn_training_history.png     ← CNN loss/accuracy curves
    ├── bilstm_training_history.png  ← BiLSTM loss/accuracy curves
    └── hybrid_training_history.png  ← Hybrid model training curves
```

---

## 8. Deep Dive: The Dataset

### Raw Data (`data/raw/`)

**english_articles.json** — 869 articles from English Wikipedia
- Categories: Science (152), Philosophy (135), Geography (135), History (123), Literature (124), Technology (122), Arts (78)
- Each article has: `title`, `text`, `url`, `category`, `length`, `language`
- Average article length: ~35,000+ characters

**hindi_articles.json** — 46 articles from Hindi Wikipedia
- All in विज्ञान (Science) category
- Each article has the same structure as English
- Average length: ~5,649 characters (Hindi Wikipedia articles are shorter)

### Processed Data (`data/processed/`)

The raw text goes through cleaning:
1. Lowercase (English only — Hindi case doesn't apply)
2. Remove punctuation, extra whitespace, special characters
3. Unicode normalization for Hindi (Devanagari script)
4. Split into individual sentences
5. Store metadata: `num_sentences`, `cleaned_length`

### Synthetic Pairs (`data/synthetic/`)

**plagiarism_pairs.json** — 792 labeled text pairs

This is the actual training data. Since we cannot easily get real-world plagiarism examples, we generate them:

- **Direct Copy (200):** Take a sentence exactly as-is. Label: plagiarized.
- **Paraphrased (300):** Replace words with synonyms, reorder phrases. Label: plagiarized.
- **Cross-lingual (92):** Take a Hindi sentence and its English translation. Label: plagiarized.
- **Semantic (200):** Similar sentences from different articles about the same topic. Label: plagiarized.

For negative examples (non-plagiarized), sentences from completely different topics are paired.

---

## 9. Deep Dive: The Embeddings

### Why Do We Need Embeddings?
Neural networks only understand numbers, not words. Embeddings convert every word into a list of 300 numbers (a vector) that captures the word's meaning.

### FastText vs Word2Vec

| | FastText | Word2Vec |
|---|---|---|
| Created by | Facebook AI | Google |
| Handles unknown words | Yes (uses sub-word characters) | No |
| Training data | Billions of web pages | Our Wikipedia corpus |
| Dimensions | 300 | 300 |
| Strength | General language knowledge | Domain-specific patterns |

### The MUSE Alignment Process (Cross-lingual Bridge)

This is the most complex and innovative part of the project. Here's a step-by-step explanation:

**Step 1:** Start with English FastText vectors (word → 300 numbers)
**Step 2:** Start with Hindi FastText vectors (word → 300 numbers)
**Step 3:** These two vector spaces are completely unrelated
**Step 4:** Use a bilingual dictionary (15,000 word pairs like dog=कुत्ता)
**Step 5:** Learn a matrix W such that: `W × hindi_vector ≈ english_vector` for all known pairs
**Step 6:** This W is learned using **Procrustes Analysis** (a mathematical technique from geometry)
**Step 7:** Validate: check if "भौतिकी" (hindi physics) maps close to "physics" in English space
**Step 8:** Achieved 85%+ precision@1 (the nearest English neighbor is the correct translation 85% of the time)

After alignment, ANY Hindi text can be converted to the English vector space, enabling direct mathematical comparison!

---

## 10. Deep Dive: The Neural Network Models

### How Text Becomes Input to the Network

```
"Machine learning is powerful"
        |
        v
Tokenize: ["machine", "learning", "is", "powerful"]
        |
        v
Look up embeddings:
  "machine"  → [0.3, -0.1, 0.8, ..., 0.4]  (300 numbers)
  "learning" → [0.5,  0.2, 0.6, ..., 0.1]  (300 numbers)
  "is"       → [0.1, -0.3, 0.2, ..., 0.7]  (300 numbers)
  "powerful" → [0.9,  0.4, 0.1, ..., 0.5]  (300 numbers)
        |
        v
Stack into a matrix: shape = (100, 300)
[max_seq_length=100 words, embedding_dim=300]
```

If a text has fewer than 100 words, we pad with zeros. If more, we truncate to 100.

### The Hybrid CNN-BiLSTM Architecture (Used in Production)

```
Input: (batch_size, 100, 300)  ← 100 words × 300 dimensions

         ┌─────────────────────────────────────────┐
         │            CNN BRANCH                   │
         │  Conv1D(filters=128, kernel=3)           │
         │  Conv1D(filters=128, kernel=4)           │
         │  Conv1D(filters=128, kernel=5)           │
         │  Max pooling over time                   │
         │  Concatenate → 384 features              │
         └────────────────┬────────────────────────┘
                          │
Input ──→                 │
                          │
         ┌────────────────┴────────────────────────┐
         │           BiLSTM BRANCH                  │
         │  BiLSTM(hidden=256, layers=2)            │
         │  Forward + Backward → 512 features       │
         │  Attention Layer → weighted sum           │
         │  Output: 512 features                    │
         └────────────────┬────────────────────────┘
                          │
              Concatenate (384 + 512 = 896)
                          │
              Linear(896 → 256) + BatchNorm + ReLU
                          │
              Linear(256 → 128) + BatchNorm + ReLU
                          |
              Output: 128-dimensional feature vector
```

This 128-dimensional vector is the "fingerprint" of the text.

### Siamese Comparison

```
Text 1 → HybridEncoder → Vector A (128-dim)
                                               │
                         Concatenate [A, B]    │
                         Linear(256 → 64)      │
                         Linear(64 → 1)        │
                         Sigmoid → probability  │
Text 2 → HybridEncoder → Vector B (128-dim)
```

If probability > 50% → PLAGIARIZED
If probability ≤ 50% → NOT PLAGIARIZED

### Training Details
- **Loss function:** Binary Cross-Entropy (standard for yes/no classification)
- **Optimizer:** Adam (adaptive learning rate, good default choice)
- **Learning rate:** 0.001
- **Batch size:** 32 pairs at a time
- **Epochs:** 10 (full passes over the training data)
- **Dropout:** 0.5 (randomly disabled 50% of neurons during training to prevent memorization)
- **Batch Normalization:** Stabilizes training, makes it converge faster

---

## 11. Deep Dive: The Streamlit App

**File:** `app_plagiarism_detector.py`

### What It Does (Step by Step)

1. **Language Detection**
   ```python
   def detect_language(text):
       hindi_chars = sum(1 for char in text if '\u0900' <= char <= '\u097F')
       return 'Hindi' if hindi_chars > 30% of text else 'English'
   ```
   Unicode range U+0900–U+097F is the Devanagari (Hindi) script block.

2. **Text → Embedding Sequence**
   - Tokenize words by splitting on spaces
   - Look up each word in the aligned embeddings dictionary
   - If word not found: use a zero vector (300 zeros)
   - Truncate or pad to exactly 100 words → shape: (100, 300)

3. **Neural Network Inference**
   - Load the saved model weights (loaded once and cached by Streamlit)
   - Convert numpy array to PyTorch tensor
   - Run forward pass: `model(seq1_tensor, seq2_tensor)`
   - Apply sigmoid: converts raw model output to a 0–100% probability

4. **Explanation Generation**
   - Jaccard similarity: how many words overlap / total unique words × 100
   - Common word extraction
   - Confidence level: Very High (>90%), High (>75%), Moderate (>50%), Low (<50%)

### App Features
- Side-by-side text input areas for Text 1 and Text 2
- Automatic language detection shown below each box
- Sample examples to try (Direct Copy, Paraphrase, Not Plagiarized, Cross-lingual)
- Result box: Red for PLAGIARIZED, Green for NOT PLAGIARIZED
- Four metric cards: Score, Confidence, Detection Type, Word Overlap
- Progress bar (similarity meter)
- Detailed analysis with bullet explanations
- Common words highlighted as tags
- Technical details expandable section

### How to Launch the App
```bash
cd /teamspace/studios/this_studio/plagiarism_detection
streamlit run app_plagiarism_detector.py
```

---

## 12. Core Concepts Explained (For Freshers)

### What is a Neural Network?
A neural network is a system loosely inspired by the human brain. It consists of "neurons" organized in layers. Data flows through the layers, each layer transforming the data slightly, until the final layer gives us an answer (e.g., "70% plagiarized").

The network **learns** by looking at thousands of examples and adjusting its internal numbers (weights) until it gets the right answers most of the time.

### What is CNN (Convolutional Neural Network)?
Originally invented for images (recognizes edges, shapes, faces). For text, it slides a small window across the sentence and detects patterns within that window. Example:
- A 3-word window (filter size=3) on "machine learning is powerful" produces: "machine learning is", "learning is powerful"
- If many documents use "machine learning is" in the same context as the suspicious text → likely copied.

### What is LSTM / BiLSTM?
LSTM = Long Short-Term Memory. It reads a sentence word by word, keeping a "memory" of what it has seen. This helps it understand sentences that make sense only in context.

Bi-directional means it reads the sentence both forwards and backwards simultaneously. This gives it complete context for every word.

### What is Attention?
When you read a sentence, some words are more important than others. Attention mechanisms let the network **learn** which words to focus on for a particular task. In plagiarism detection, it focuses on unique, distinctive phrases.

### What is a Siamese Network?
Named after Siamese twins (conjoined twins). Two identical neural networks (sharing the same weights) process two different inputs. The outputs are compared to measure similarity. It's perfect for comparing pairs of texts.

### What is Overfitting?
When a model memorizes the training data instead of learning general patterns. Like a student who memorizes all past exam questions but fails when asked a new question. We prevent it with:
- **Dropout**: Randomly turn off 50% of neurons during training
- **Batch Normalization**: Keeps the numbers in a healthy range

### What is Word2Vec vs FastText?
- **Word2Vec**: Each word gets exactly one vector. "playing" and "played" are treated as completely different words.
- **FastText**: Breaks words into character pieces. "playing" = "play" + "ing". Unknown words can still get a reasonable vector because their parts were seen during training.

---

## 13. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming Language | Python 3.x | Everything |
| Deep Learning | PyTorch | Model building and training |
| Web Framework | Streamlit | Web application |
| Word Embeddings | FastText (Facebook AI) | Pre-trained word vectors |
| Custom Embeddings | Gensim Word2Vec | Domain-specific vectors |
| Cross-lingual | MUSE (Facebook AI) | Bilingual alignment |
| Data Collection | Wikipedia API | Fetch articles |
| Text Processing | Regex, unicodedata | Cleaning and normalization |
| Numerical Computing | NumPy | Array operations |
| Data Storage | JSON, Pickle | Save/load data and models |
| Notebooks | Jupyter | Development environment |
| Compression | gzip | Embedding file storage |

---

## 14. How to Run the Project

### Prerequisites
```bash
pip install streamlit torch numpy gensim wikipedia-api tqdm
```

### Running the Web App
```bash
cd /teamspace/studios/this_studio/plagiarism_detection
streamlit run app_plagiarism_detector.py
```
The app will open in your browser. Paste two texts and click "Analyze for Plagiarism".

### Running the Notebooks (To Re-train)
Open notebooks in order:
1. `notebooks/01_data_collection_and_prep.ipynb` — Collect and prepare data
2. `notebooks/n2_cell_embedding_setup.ipynb` — Generate embeddings
3. `notebooks/notebook_03_training_setup.ipynb` — Train models

Note: Training requires a GPU (CUDA). The training config shows `"device": "cuda"`.

### What the App Needs (Pre-trained Files)
The app loads these files at startup (already trained and ready):
- `models/hybrid_cnn_bilstm_model.pth` — Model weights
- `models/training_config.json` — Model architecture parameters
- `embeddings/aligned_embeddings/muse_english_aligned.pkl` — English vectors
- `embeddings/aligned_embeddings/muse_hindi_aligned.pkl` — Hindi vectors

---

## 15. Common Questions & Answers

**Q: Why only 869 English articles and 46 Hindi articles?**
A: The Wikipedia API has rate limits and some articles failed to download. The target was ~2000 English and ~900 Hindi, but the collected amount was sufficient to train a working model.

**Q: Why generate synthetic plagiarism? Why not use real plagiarism data?**
A: Real plagiarism data is very hard to find — people who plagiarize don't share their work publicly. Synthetic data lets us control the types and difficulty of plagiarism exactly as needed.

**Q: Why 100 words maximum per text?**
A: Longer sequences make training much slower and memory-intensive. 100 words captures most of the semantic content needed for comparison, and it keeps the model size manageable.

**Q: Why 300 dimensions for embeddings?**
A: This is the standard size used by FastText's pre-trained models. It balances representation quality (more dimensions = richer representation) vs. computational cost (more dimensions = slower).

**Q: Why is the Hybrid model better than CNN or BiLSTM alone?**
A: CNN captures **local** patterns (specific phrases, n-grams), while BiLSTM captures **global** context (how ideas flow through the whole passage). Combining them gives the model both levels of understanding.

**Q: What does 95.40% accuracy really mean?**
A: Out of every 100 text pairs in the test set, the model correctly identifies 95 as either plagiarized or not plagiarized. The test set was never seen during training.

**Q: Can it detect paraphrased Hindi text?**
A: Yes. Since both Hindi and English are in the same aligned vector space after MUSE alignment, paraphrase detection works for Hindi text too.

**Q: What is MUSE?**
A: MUSE (Multilingual Unsupervised and Supervised Embeddings) is a project by Facebook AI Research that provides tools and pre-trained data for aligning word embeddings across languages. We use their bilingual dictionary and pre-aligned embedding vectors.

---

## Summary

This project demonstrates a complete end-to-end deep learning pipeline:

```
Idea → Data Collection → Preprocessing → Embedding → Model Training → Deployment
```

It tackles a real-world academic integrity problem using state-of-the-art NLP techniques (multilingual embeddings, Siamese networks, attention mechanisms), and deploys it as a user-friendly web application. The 95.40% accuracy and 87.50% cross-lingual accuracy show that the approach is effective and practical.

---

*B.Tech Final Year Project | Multilingual Plagiarism Detection System | Deep Learning Based | CNN + BiLSTM + Attention + MUSE Embeddings*
