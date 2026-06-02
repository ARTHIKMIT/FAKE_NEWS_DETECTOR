import streamlit as st
import sys
import os

# Add src to path to import predictor
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.append(src_path)

try:
    from predict import FakeNewsPredictor
except ImportError:
    st.error("Could not import predict module. Make sure you are running from the project root.")
    st.stop()

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Custom CSS for premium look
st.markdown("""
<style>
    /* Dark mode background with subtle gradient */
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: #ffffff;
    }
    
    /* Glassmorphism for the main container */
    .block-container {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.18);
        padding: 3rem !important;
        margin-top: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }
    
    /* Vibrant headings */
    h1, h2, h3 {
        background: -webkit-linear-gradient(45deg, #00C9FF, #92FE9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
    }
    
    /* Styled text area */
    .stTextArea textarea {
        background-color: rgba(0, 0, 0, 0.2) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 10px !important;
    }
    .stTextArea textarea:focus {
        border-color: #00C9FF !important;
        box-shadow: 0 0 10px rgba(0, 201, 255, 0.5) !important;
    }
    
    /* Primary button with hover animation */
    .stButton>button {
        background: linear-gradient(45deg, #FF416C, #FF4B2B) !important;
        color: white !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 0.5rem 2rem !important;
        font-weight: bold !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 5px 15px rgba(255, 65, 108, 0.4) !important;
    }
    
    /* Info/success/error cards */
    .stAlert {
        border-radius: 10px;
        border: none;
        background: rgba(255,255,255,0.1) !important;
        backdrop-filter: blur(5px);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'fake_news_bert')
    if not os.path.exists(model_path):
        return None
    return FakeNewsPredictor(model_path)

st.title("📰 Fake News Detector")
st.write("This application uses a fine-tuned BERT Deep Learning model to analyze and detect whether a given news article is Real or Fake.")

st.markdown("<br>", unsafe_allow_html=True)

predictor = load_predictor()

if predictor is None:
    st.error("⚠️ Model not found! Please train the model first by running `python src/train.py`.")
else:
    news_text = st.text_area("📝 Enter news text here:", height=200, placeholder="Paste a news article to verify...")
    
    if st.button("Classify News", type="primary"):
        if not news_text.strip():
            st.warning("Please enter some text to classify.")
        else:
            with st.spinner("Analyzing text with BERT..."):
                result = predictor.predict(news_text)
                
                st.markdown("### Results")
                
                if result['class'] == 'Real':
                    st.success(f"**Prediction:** {result['class']} News ✅")
                else:
                    st.error(f"**Prediction:** {result['class']} News ❌")
                    
                st.info(f"**Confidence Score:** {result['confidence']*100:.2f}%")
