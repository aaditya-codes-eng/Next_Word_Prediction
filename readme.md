# 🧠 Next Word Prediction using LSTM

A Deep Learning project that predicts the next word in a sentence using a Long Short-Term Memory (LSTM) neural network. The model is trained on a dataset of quotes and is deployed using an interactive Streamlit web application.

## 🚀 Features
- **Single Word Prediction:** Predicts the most likely next word based on the input seed text.
- **Top 5 Predictions:** Displays the top 5 likely words along with their confidence percentages, showing the model's thought process.
- **Text Generation:** Continuously generates a full sentence/paragraph starting from a given seed phrase.
- **Interactive UI:** Built completely with Streamlit for a smooth, user-friendly experience.

## 🛠️ Tech Stack
- **Python 3.11**
- **TensorFlow / Keras** (LSTM Model)
- **Streamlit** (Web App)
- **NumPy & Pandas** (Data Handling)
- **Pickle** (Model artifact serialization)

## 📂 Project Structure
```text
Next Word Prediction
│
├── app.py               # Main Streamlit application
├── model.h5             # Trained LSTM model weights
├── tokenizer.pkl        # Saved tokenizer for text-to-sequence mapping
├── max_len.pkl          # Saved padding length (200)
└── README.md            # Project documentation

conda activate nextword
python -m streamlit run app.py
Install Dependencies (Only if not already installed)
python -m streamlit run app.py