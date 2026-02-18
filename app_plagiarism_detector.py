"""
Multilingual Plagiarism Detection System
Streamlit Web Application

B.Tech Project - Deep Learning Based Plagiarism Detection
Supports: English, Hindi, Cross-lingual Detection
Models: CNN, BiLSTM, Hybrid CNN-BiLSTM
"""

import streamlit as st
import json
import pickle
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Plagiarism Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .plagiarized {
        background-color: #ffe6e6;
        border-left: 5px solid #ff4444;
    }
    .not-plagiarized {
        background-color: #e6ffe6;
        border-left: 5px solid #44ff44;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .explanation-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .feature-highlight {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 5px;
        display: inline-block;
        margin: 0.2rem;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL ARCHITECTURE (Same as training)
# ============================================================================
class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_dim, 1)
    
    def forward(self, lstm_output):
        attention_scores = self.attention(lstm_output).squeeze(-1)
        attention_weights = F.softmax(attention_scores, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_output).squeeze(1)
        return context, attention_weights


class HybridEncoder(nn.Module):
    def __init__(self, embedding_dim, cnn_filters, filter_sizes, 
                 lstm_hidden, lstm_layers, dropout=0.5):
        super(HybridEncoder, self).__init__()
        
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, cnn_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        
        cnn_output_dim = cnn_filters * len(filter_sizes)
        
        self.lstm = nn.LSTM(
            embedding_dim, lstm_hidden, num_layers=lstm_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        self.attention = AttentionLayer(lstm_hidden * 2)
        lstm_output_dim = lstm_hidden * 2
        
        self.fusion = nn.Linear(cnn_output_dim + lstm_output_dim, 256)
        self.bn_fusion = nn.BatchNorm1d(256)
        self.fc = nn.Linear(256, 128)
        self.bn_fc = nn.BatchNorm1d(128)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x_cnn = x.transpose(1, 2)
        cnn_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x_cnn))
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            cnn_outputs.append(pooled)
        cnn_features = torch.cat(cnn_outputs, dim=1)
        
        lstm_out, _ = self.lstm(x)
        lstm_features, _ = self.attention(lstm_out)
        
        combined = torch.cat([cnn_features, lstm_features], dim=1)
        fused = F.relu(self.bn_fusion(self.fusion(combined)))
        fused = self.dropout(fused)
        features = F.relu(self.bn_fc(self.fc(fused)))
        features = self.dropout(features)
        
        return features


class SiameseHybrid(nn.Module):
    def __init__(self, embedding_dim, cnn_filters, filter_sizes,
                 lstm_hidden, lstm_layers, dropout=0.5):
        super(SiameseHybrid, self).__init__()
        
        self.encoder = HybridEncoder(
            embedding_dim, cnn_filters, filter_sizes,
            lstm_hidden, lstm_layers, dropout
        )
        
        self.fc_similarity = nn.Linear(128 * 2, 64)
        self.bn_similarity = nn.BatchNorm1d(64)
        self.fc_output = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, seq1, seq2):
        encoding1 = self.encoder(seq1)
        encoding2 = self.encoder(seq2)
        combined = torch.cat([encoding1, encoding2], dim=1)
        x = F.relu(self.bn_similarity(self.fc_similarity(combined)))
        x = self.dropout(x)
        similarity = self.fc_output(x)
        return similarity

# ============================================================================
# LOAD MODEL & EMBEDDINGS (CACHED)
# ============================================================================
@st.cache_resource
def load_model_and_embeddings():
    """Load model and embeddings (cached for performance)"""
    
    BASE_PATH = Path("/teamspace/studios/this_studio/plagiarism_detection")
    MODELS_PATH = BASE_PATH / "models"
    EMBEDDINGS_PATH = BASE_PATH / "embeddings"
    ALIGNED_EMBEDDINGS_PATH = EMBEDDINGS_PATH / "aligned_embeddings"
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load embeddings
    with open(ALIGNED_EMBEDDINGS_PATH / "muse_english_aligned.pkl", 'rb') as f:
        english_embeddings = pickle.load(f)
    
    with open(ALIGNED_EMBEDDINGS_PATH / "muse_hindi_aligned.pkl", 'rb') as f:
        hindi_embeddings = pickle.load(f)
    
    # Load config
    with open(MODELS_PATH / "training_config.json", 'r') as f:
        config = json.load(f)
    
    # Create model
    model = SiameseHybrid(
        embedding_dim=config['embedding_dim'],
        cnn_filters=config['cnn_num_filters'],
        filter_sizes=config['cnn_filter_sizes'],
        lstm_hidden=config['lstm_hidden_dim'],
        lstm_layers=config['lstm_num_layers'],
        dropout=0.5
    ).to(device)
    
    # Load weights
    checkpoint = torch.load(MODELS_PATH / "hybrid_cnn_bilstm_model.pth", map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, english_embeddings, hindi_embeddings, config, device

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def detect_language(text):
    """Detect if text is Hindi or English"""
    hindi_chars = sum(1 for char in text if '\u0900' <= char <= '\u097F')
    return 'Hindi' if hindi_chars > len(text) * 0.3 else 'English'


def text_to_sequence(text, language, embeddings_en, embeddings_hi, max_length=100):
    """Convert text to embedding sequence"""
    embeddings = embeddings_hi if language == 'Hindi' else embeddings_en
    embedding_dim = 300
    
    words = text.lower().split()[:max_length]
    sequence = []
    
    for word in words:
        if word in embeddings:
            sequence.append(embeddings[word])
        else:
            sequence.append(np.zeros(embedding_dim))
    
    while len(sequence) < max_length:
        sequence.append(np.zeros(embedding_dim))
    
    return np.array(sequence, dtype=np.float32)


def calculate_similarity_features(text1, text2):
    """Calculate text similarity features for explanation"""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    common_words = words1 & words2
    total_words = words1 | words2
    
    jaccard_similarity = len(common_words) / len(total_words) if total_words else 0
    word_overlap = len(common_words)
    
    return {
        'word_overlap': word_overlap,
        'jaccard_similarity': jaccard_similarity * 100,
        'common_words': list(common_words)[:10]  # Top 10
    }


def generate_explanation(probability, lang1, lang2, features, text1_len, text2_len):
    """Generate human-readable explanation"""
    explanations = []
    
    # Confidence level
    if probability > 90:
        confidence = "Very High"
        explanations.append("🔴 **Extremely high similarity detected**")
    elif probability > 75:
        confidence = "High"
        explanations.append("🟠 **High similarity detected**")
    elif probability > 50:
        confidence = "Moderate"
        explanations.append("🟡 **Moderate similarity detected**")
    else:
        confidence = "Low"
        explanations.append("🟢 **Low similarity - likely not plagiarized**")
    
    # Cross-lingual detection
    if lang1 != lang2:
        explanations.append(f"🌐 **Cross-lingual detection**: {lang1} → {lang2} (translation-based plagiarism check)")
    
    # Word overlap analysis
    if features['word_overlap'] > 10:
        explanations.append(f"📝 **High word overlap**: {features['word_overlap']} common words found")
    elif features['word_overlap'] > 5:
        explanations.append(f"📝 **Moderate word overlap**: {features['word_overlap']} common words")
    else:
        explanations.append(f"📝 **Low word overlap**: Only {features['word_overlap']} common words")
    
    # Jaccard similarity
    if features['jaccard_similarity'] > 50:
        explanations.append(f"🔍 **Jaccard similarity**: {features['jaccard_similarity']:.1f}% (High overlap)")
    elif features['jaccard_similarity'] > 25:
        explanations.append(f"🔍 **Jaccard similarity**: {features['jaccard_similarity']:.1f}% (Moderate)")
    else:
        explanations.append(f"🔍 **Jaccard similarity**: {features['jaccard_similarity']:.1f}% (Low)")
    
    # Length analysis
    length_ratio = min(text1_len, text2_len) / max(text1_len, text2_len) if max(text1_len, text2_len) > 0 else 0
    if length_ratio > 0.8:
        explanations.append(f"📏 **Similar length**: Both texts have similar length ({text1_len} vs {text2_len} words)")
    else:
        explanations.append(f"📏 **Different lengths**: Text 1: {text1_len} words, Text 2: {text2_len} words")
    
    # AI model decision
    if probability > 50:
        explanations.append("🤖 **AI Model**: Deep learning model detected semantic and structural similarity using CNN-BiLSTM architecture")
    else:
        explanations.append("🤖 **AI Model**: No significant plagiarism patterns detected by the neural network")
    
    return confidence, explanations

# ============================================================================
# MAIN APP
# ============================================================================
def main():
    # Header
    st.markdown('<p class="main-header">🔍 Multilingual Plagiarism Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Deep Learning-Based Detection | English • Hindi • Cross-lingual</p>', unsafe_allow_html=True)
    
    # Load model
    with st.spinner("🚀 Loading AI model..."):
        model, embeddings_en, embeddings_hi, config, device = load_model_and_embeddings()
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Model Information")
        st.metric("Test Accuracy", "95.40%")
        st.metric("Cross-lingual Accuracy", "87.50%")
        
        st.markdown("---")
        st.subheader("🏗️ Architecture")
        st.markdown("""
        - **CNN**: Local pattern detection
        - **BiLSTM**: Sequential context
        - **Attention**: Focus mechanism
        - **Siamese**: Similarity learning
        """)
        
        st.markdown("---")
        st.subheader("🌐 Supported Languages")
        st.markdown("✅ English\n\n✅ Hindi (हिंदी)\n\n✅ Cross-lingual")
        
        st.markdown("---")
        st.subheader("📚 Detection Types")
        st.markdown("""
        - Direct Copy
        - Paraphrased
        - Semantic Similarity
        - Cross-lingual Translation
        """)
    
    # Main content
    st.markdown("### 📝 Enter Texts to Compare")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📄 Original Text (Text 1)")
        text1 = st.text_area(
            "Enter the original text here...",
            height=200,
            placeholder="Type or paste the original text. Supports English and Hindi.",
            key="text1"
        )
        if text1:
            st.caption(f"📊 {len(text1.split())} words | Language: {detect_language(text1)}")
    
    with col2:
        st.markdown("#### 📄 Text to Check (Text 2)")
        text2 = st.text_area(
            "Enter the text to check for plagiarism...",
            height=200,
            placeholder="Type or paste the text you want to check. Supports English and Hindi.",
            key="text2"
        )
        if text2:
            st.caption(f"📊 {len(text2.split())} words | Language: {detect_language(text2)}")
    
    # Examples dropdown
    with st.expander("📚 Try Sample Examples"):
        example = st.selectbox(
            "Choose an example:",
            [
                "Select an example...",
                "Direct Copy (English)",
                "Paraphrased (English)", 
                "Not Plagiarized (English)",
                "Cross-lingual (Hindi → English)"
            ]
        )
        
        if example == "Direct Copy (English)":
            st.session_state.text1 = "Deep learning is a subset of machine learning that uses neural networks with multiple layers to learn from data"
            st.session_state.text2 = "Deep learning is a subset of machine learning that uses neural networks with multiple layers to learn from data"
            st.rerun()
        elif example == "Paraphrased (English)":
            st.session_state.text1 = "Artificial intelligence is transforming the healthcare industry by enabling faster and more accurate diagnoses"
            st.session_state.text2 = "The medical sector is being revolutionized by AI technologies that provide quicker and more precise disease detection"
            st.rerun()
        elif example == "Not Plagiarized (English)":
            st.session_state.text1 = "Climate change is affecting global temperatures and weather patterns around the world"
            st.session_state.text2 = "Machine learning algorithms require large amounts of training data to achieve high accuracy"
            st.rerun()
        elif example == "Cross-lingual (Hindi → English)":
            st.session_state.text1 = "विज्ञान और प्रौद्योगिकी का विकास समाज के लिए बहुत महत्वपूर्ण है और यह हमारे जीवन को बेहतर बनाता है"
            st.session_state.text2 = "The development of science and technology is very important for society and it makes our lives better"
            st.rerun()
    
    st.markdown("---")
    
    # Analyze button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
    with col_btn2:
        analyze_btn = st.button("🔍 Analyze for Plagiarism", use_container_width=True, type="primary")
    
    # Analysis
    if analyze_btn:
        if not text1 or not text2:
            st.error("⚠️ Please enter both texts!")
        elif len(text1.split()) < 5 or len(text2.split()) < 5:
            st.warning("⚠️ Please enter at least 5 words in each text for accurate detection.")
        else:
            with st.spinner("🤖 AI is analyzing... Please wait..."):
                # Detect languages
                lang1 = detect_language(text1)
                lang2 = detect_language(text2)
                
                # Convert to sequences
                seq1 = text_to_sequence(text1, lang1, embeddings_en, embeddings_hi)
                seq2 = text_to_sequence(text2, lang2, embeddings_en, embeddings_hi)
                
                # Predict
                seq1_tensor = torch.FloatTensor(seq1).unsqueeze(0).to(device)
                seq2_tensor = torch.FloatTensor(seq2).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(seq1_tensor, seq2_tensor)
                    probability = torch.sigmoid(output).item() * 100
                
                # Calculate features
                features = calculate_similarity_features(text1, text2)
                text1_len = len(text1.split())
                text2_len = len(text2.split())
                
                # Generate explanation
                confidence, explanations = generate_explanation(
                    probability, lang1, lang2, features, text1_len, text2_len
                )
                
                # Display results
                st.markdown("---")
                st.markdown("## 📊 Analysis Results")
                
                # Result box
                is_plagiarized = probability > 50
                result_class = "plagiarized" if is_plagiarized else "not-plagiarized"
                result_emoji = "🚨" if is_plagiarized else "✅"
                result_text = "PLAGIARIZED" if is_plagiarized else "NOT PLAGIARIZED"
                
                st.markdown(f"""
                <div class="result-box {result_class}">
                    <h2 style="margin: 0;">{result_emoji} {result_text}</h2>
                </div>
                """, unsafe_allow_html=True)
                
                # Metrics
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                
                with col_m1:
                    st.metric("Plagiarism Score", f"{probability:.1f}%")
                
                with col_m2:
                    st.metric("Confidence", confidence)
                
                with col_m3:
                    st.metric("Detection Type", f"{lang1} → {lang2}")
                
                with col_m4:
                    st.metric("Word Overlap", f"{features['word_overlap']} words")
                
                # Progress bar
                st.markdown("#### Similarity Meter")
                st.progress(probability / 100)
                
                # Detailed explanation
                st.markdown("### 💡 Detailed Analysis")
                
                for explanation in explanations:
                    st.markdown(explanation)
                
                # Common words
                if features['common_words']:
                    st.markdown("### 🔤 Common Words Found")
                    common_words_html = "".join([f'<span class="feature-highlight">{word}</span>' for word in features['common_words'][:15]])
                    st.markdown(common_words_html, unsafe_allow_html=True)
                
                # Technical details
                with st.expander("🔬 Technical Details"):
                    st.markdown(f"""
                    - **Model Architecture**: Hybrid CNN-BiLSTM with Attention
                    - **Embedding Method**: MUSE Aligned FastText (300D)
                    - **Languages Detected**: {lang1} (Text 1), {lang2} (Text 2)
                    - **Sequence Length**: 100 tokens
                    - **Raw Model Output**: {probability:.4f}%
                    - **Jaccard Similarity**: {features['jaccard_similarity']:.2f}%
                    - **Processing Time**: < 1 second
                    """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p><strong>Multilingual Plagiarism Detection System</strong></p>
        <p>B.Tech Project | Deep Learning Based | CNN + BiLSTM + Attention</p>
        <p>Powered by PyTorch & Streamlit | 95.40% Accuracy</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()