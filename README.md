# Deep Learning Models

A collection of small TensorFlow/Keras and scikit-learn experiments covering image classification, tabular classification, sentiment analysis, and next-word prediction. The scripts are standalone learning examples; run them from the project directory so their relative CSV and model paths resolve.

## Models at a glance

| File | Task | Models and approach |
| --- | --- | --- |
| `cnn.py` | Classify handwritten digits from MNIST | A single dense softmax classifier (Perceptron-style), a two-hidden-layer ANN, and a convolutional neural network (CNN). Images are normalized to `[0, 1]`; the CNN uses convolution, max pooling, dropout, and a 10-class softmax output. |
| `iris_prediction.py` | Classify Iris flowers into three species | A scikit-learn Perceptron and a Keras ANN with 16- and 8-unit hidden layers. Features are standardized and labels are encoded as integers / one-hot vectors. |
| `activ_function.py` | Predict whether a plant needs water | A small binary Keras classifier using soil moisture, temperature, and sunlight hours as inputs, with ReLU and sigmoid layers. The example creates its small dataset in the script. |
| `rnn.py` | Classify short sentences as positive or negative | An embedding layer, a SimpleRNN, and a sigmoid output, trained on 30 example sentences. |
| `codefile.py` | Prepare quote text for next-word prediction | Cleans and tokenizes quotes, creates prefix/next-word training pairs, and defines SimpleRNN and LSTM language models. |
| `app.py` | Predict a next word in a Streamlit interface | Loads a trained Keras LSTM and tokenizer, pads the entered text, and displays the most likely next word. It is an inference app, not a training script. |

## Setup

Python 3.10–3.12 is recommended; TensorFlow support depends on the Python version and platform. Create an environment and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn scikit-learn tensorflow streamlit
```

On Windows, activate the environment with `.venv\\Scripts\\activate`.

## Data and model files

- `qoute_dataset.csv` is included and is used by `codefile.py`. Its text and author columns are named `quote` and `Author`.
- `cnn.py` expects `mnist_train.csv` and `mnist_test.csv` in this directory. Each CSV must contain a `label` column and 784 pixel columns for 28 × 28 grayscale images. These files are not included.
- `iris_prediction.py` expects `Iris.csv` in this directory, with `Species`, `Id`, and four numeric feature columns. This file is not included.
- `app.py` expects `lstm_model.keras` and `tokenizer.npy` in this directory. These artifacts are not included, and `codefile.py` currently does not train or save them. The app will show an error until compatible artifacts are provided.

Use datasets you have permission to use, and keep the expected filenames and columns consistent with the scripts.

## Run an example

Run commands from this directory after installing dependencies and placing any required data files here:

```bash
python activ_function.py
python cnn.py
python iris_prediction.py
python rnn.py
python codefile.py
streamlit run app.py
```

The Python scripts print model summaries, training progress, or evaluation results in the terminal. The Streamlit command opens the next-word prediction interface in a browser.

## Notes and limitations

- These are educational prototypes, not production-ready models. Results depend on the data, random initialization, and training environment.
- `rnn.py` uses only 30 hand-written examples and evaluates on those same examples, so its reported accuracy does not measure generalization.
- In `codefile.py`, the RNN and LSTM are constructed but not fitted; its prediction call therefore uses an untrained model. The script also does not export a model or tokenizer for `app.py`.
- `cnn.py` supplies the test set as validation data during training, so its training-time validation results are not an independent final test.
- `iris_prediction.py` fits a new scaler to the test data instead of transforming it with the scaler fitted on training data. For a reliable evaluation, reuse the training scaler with `transform`.
- `activ_function.py` repeatedly trains the same model with different batch configurations; it is a demonstration, not a controlled comparison.

## Repository contents

```text
.
├── activ_function.py
├── app.py
├── cnn.py
├── codefile.py
├── iris_prediction.py
├── qoute_dataset.csv
└── rnn.py
```
