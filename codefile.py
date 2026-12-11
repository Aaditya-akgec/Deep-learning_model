import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


df = pd.read_csv("qoute_dataset.csv")
print(df.head())
print(df["quote"][0])

quotes = df['quote']
print(quotes.head())



quotes = quotes.str.lower()


import string
translator = str.maketrans('', '', string.punctuation)
quotes = quotes.apply(lambda x: x.translate(translator))


print(quotes.head())


from tensorflow.keras.preprocessing.text import Tokenizer


vocab_size = 10000

tokinizer = Tokenizer(num_words=vocab_size)
tokinizer.fit_on_texts(quotes)


word_index = tokinizer.word_index
print(len(word_index))
print(list(word_index.items())[:10])


sequence = tokinizer.texts_to_sequences(quotes)

for i in range(3):
  print(quotes[i])
for i in range(3):
  print(sequence[i])


X = []
y = []

for seq in sequence:
  for i in range(1,len(seq)):
    input_seq = seq[:i]
    output_seq = seq[i]
    X.append(input_seq)
    y.append(output_seq)

print(len(X))
max_len = max(len(x) for x in X)
print(max_len)


from tensorflow.keras.preprocessing.sequence import pad_sequences
X_padded = pad_sequences(X, maxlen=max_len, padding='pre')



y = np.array(y)


print(X_padded.shape)


from tensorflow.keras.utils import to_categorical
y_one_hot = to_categorical(y, num_classes=vocab_size)


print(y.shape)

print(y_one_hot.shape)


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding,SimpleRNN,LSTM, Dense


embedding_dim = 50
rnn_units = 128


rnn_model = Sequential()

rnn_model.add(
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len)
)
rnn_model.add(SimpleRNN(units=rnn_units))
rnn_model.add(Dense(units=vocab_size, activation='softmax'))



rnn_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


print(rnn_model.summary())


lstm_model = Sequential()
lstm_model.add(
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len)
)
lstm_model.add(LSTM(units=rnn_units))
lstm_model.add(Dense(units=vocab_size, activation='softmax'))


lstm_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


print(lstm_model.summary())

from tensorflow.keras.models import load_model


index_to_word = {}
for word, index in word_index.items():
  index_to_word[index] = word


from tensorflow.keras.preprocessing.sequence import pad_sequences


def predictor(model,tokenizer,text,max_len):
  text = text.lower()

  seq = tokenizer.texts_to_sequences([text])[0]
  seq = pad_sequences([seq], maxlen=max_len, padding='pre')

  pred = model.predict(seq,verbose = 0)
  pred_index = np.argmax(pred)
  return index_to_word[pred_index]



seed_text = "what are you"
next_word = predictor(lstm_model,tokinizer,seed_text,max_len)
print(next_word)
