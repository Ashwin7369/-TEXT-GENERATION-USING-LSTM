import sys
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.utils import to_categorical
except ModuleNotFoundError as e:
    print("Missing package:", e.name)
    print("Install with: python3 -m pip install tensorflow numpy")
    sys.exit(1)

text = "deep learning is amazing and lstm helps in sequence prediction"
text = text.lower()
chars = sorted(set(text))
char_to_index = {c: i for i, c in enumerate(chars)}
index_to_char = {i: c for i, c in enumerate(chars)}

seq_length = 5
X = []
y = []
for i in range(len(text) - seq_length):
    seq = text[i:i + seq_length]
    target = text[i + seq_length]
    X.append([char_to_index[c] for c in seq])
    y.append(char_to_index[target])

X = np.reshape(X, (len(X), seq_length, 1)) / float(len(chars))
y = to_categorical(y, num_classes=len(chars))

model = Sequential([
    LSTM(128, input_shape=(X.shape[1], X.shape[2]), return_sequences=True),
    Dropout(0.2),
    LSTM(128),
    Dense(len(chars), activation="softmax"),
])

model.compile(loss="categorical_crossentropy", optimizer="adam")
model.fit(X, y, epochs=50, batch_size=32, verbose=2)

start_index = np.random.randint(0, len(X) - 1)
pattern = X[start_index]
generated_text = ""

for _ in range(100):
    x = np.reshape(pattern, (1, seq_length, 1))
    prediction = model.predict(x, verbose=0)
    index = np.argmax(prediction)
    result = index_to_char[index]
    generated_text += result
    pattern = np.append(pattern[1:], [[index / float(len(chars))]], axis=0)

print("Generated Text:")
print(generated_text)
