import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ------------------------------
# Load saved files
# ------------------------------
@st.cache_resource
def load_resources():
    # Use compile=False to avoid Keras 3 issues
    model = load_model("lstm_model (1).h5", compile=False)
    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)
    index_to_word = {i: w for w, i in tokenizer.word_index.items()}
    return model, tokenizer, max_len, index_to_word

model, tokenizer, max_len, index_to_word = load_resources()

# ------------------------------
# Prediction functions
# ------------------------------
def get_top_5_predictions(text):
    seq = tokenizer.texts_to_sequences([text.lower()])[0]
    seq = pad_sequences([seq], maxlen=max_len, padding='pre')
    
    probs = model.predict(seq, verbose=0)[0]
    # Get the indices of the top 5 probabilities
    top_indices = probs.argsort()[-5:][::-1]
    
    results = []
    for idx in top_indices:
        word = index_to_word.get(idx, "")
        confidence = probs[idx] * 100
        if word:
            results.append((word, confidence))
    return results

def generate_full_sentence(text, num_words):
    for _ in range(num_words):
        seq = tokenizer.texts_to_sequences([text.lower()])[0]
        seq = pad_sequences([seq], maxlen=max_len, padding='pre')
        probs = model.predict(seq, verbose=0)[0]
        
        # Use argmax for sentence generation
        predicted_idx = int(np.argmax(probs))
        next_word = index_to_word.get(predicted_idx, "")
        
        if not next_word:
            break
        text += " " + next_word
    return text

# ------------------------------
# Streamlit UI
# ------------------------------
st.set_page_config(page_title="Next Word Prediction", layout="centered")

st.title("🧠 Next Word Prediction (LSTM)")
st.write("Enter a sentence and the model will predict the **next word**.")

user_input = st.text_input("✍️ Enter text:", placeholder="Type a sentence here...")

if st.button("Predict Next Word"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        top_5 = get_top_5_predictions(user_input)
        
        # Show the #1 prediction clearly
        st.success(f"**Top Prediction:** {top_5[0][0]}")
        
        # Show the rest of the top 5
        st.write("🔍 **Other likely words (Top 5):**")
        for word, conf in top_5:
            st.write(f"- **{word}** ({conf:.2f}%)")

st.markdown("---")

# ------------------------------
# Sentence Generator
# ------------------------------
st.subheader("📝 Generate a Full Sentence")
st.write("Let the model keep predicting words to finish the sentence.")

gen_input = st.text_input("✍️ Start a sentence:", placeholder="e.g., life is")
num_words = st.slider("How many words to generate?", 1, 20, 10)

if st.button("Generate Text"):
    if gen_input.strip() == "":
        st.warning("Please enter a starting sentence.")
    else:
        with st.spinner("Generating..."):
            full_text = generate_full_sentence(gen_input, num_words)
            st.info(full_text)

# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.caption("LSTM-based Next Word Prediction using Streamlit")