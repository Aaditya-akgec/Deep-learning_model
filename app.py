import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


MODEL_PATH = "lstm_model.keras"
TOKENIZER_PATH = "tokenizer.npy"


st.set_page_config(page_title="Next Word Predictor", page_icon="📝", layout="centered")


@st.cache_resource
def load_artifacts():
    """Load the trained Keras model and the tokenizer saved during training."""
    model = load_model(MODEL_PATH)
    tokenizer = np.load(TOKENIZER_PATH, allow_pickle=True).item()
    return model, tokenizer


def predict_next_word(model, tokenizer, text, max_len):
    sequence = tokenizer.texts_to_sequences([text.lower().strip()])[0]
    if not sequence:
        return None

    padded_sequence = pad_sequences([sequence], maxlen=max_len, padding="pre")
    probabilities = model.predict(padded_sequence, verbose=0)[0]

    # Ignore index 0 because it is reserved for padding.
    probabilities[0] = 0
    predicted_index = int(np.argmax(probabilities))
    return tokenizer.index_word.get(predicted_index, "<unknown>")


st.title("📝 Next Word Predictor")
st.write("Enter the beginning of a sentence and let the LSTM predict the next word.")

try:
    model, tokenizer = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files were not found. Save `lstm_model.keras` and `tokenizer.npy` "
        "in the same folder as this app first."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()


seed_text = st.text_input(
    "Seed text",
    value="what are you",
    placeholder="Type a sentence start...",
)

if st.button("Predict next word", type="primary", use_container_width=True):
    if not seed_text.strip():
        st.warning("Please enter some seed text.")
    else:
        # The model's input length is the same max_len used during training.
        max_len = model.input_shape[1]
        next_word = predict_next_word(model, tokenizer, seed_text, max_len)

        if next_word is None:
            st.warning("None of the entered words are in the tokenizer vocabulary.")
        else:
            st.success(f"Predicted next word: **{next_word}**")
            st.markdown(f"### {seed_text.strip()} **{next_word}**")
