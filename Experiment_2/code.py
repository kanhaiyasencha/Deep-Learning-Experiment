# EXPERMENT 2
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, accuracy_score
from tensorflow.keras import layers, Model

# 1. Load SMS Spam dataset (tab separated: label, message)
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'text'])
df['label'] = df['label'].map({'ham': 0, 'spam': 1})   # text label -> number

# 2. Preprocessing + feature extraction (text -> numbers using TF-IDF)
tfidf = TfidfVectorizer(stop_words='english', lowercase=True, max_features=3000)
X = tfidf.fit_transform(df['text']).toarray()
y = df['label'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Functional API model
inp = layers.Input(shape=(3000,))
x = layers.Dense(64, activation='relu')(inp)
x = layers.Dense(32, activation='relu')(x)
out = layers.Dense(1, activation='sigmoid')(x)   # sigmoid -> probability of spam
model = Model(inp, out)

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1)

# 4. Predict: probability > 0.5 means spam
y_pred = (model.predict(X_test) > 0.5).astype(int)

# 5. Metrics
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
