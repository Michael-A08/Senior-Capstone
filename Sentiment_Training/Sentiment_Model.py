import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib

df = pd.read_csv("CSV/msft_news_binary.csv") 

df.dropna(subset=["headline", "sentiment"], inplace=True) 


X = df["headline"]   
y = df["sentiment"]  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000) 
X_train_tfidf = vectorizer.fit_transform(X_train) 
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000, class_weight="balanced") 
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf) 

print("Accuracy: ", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "Sentiment_Models/sentiment_model.pkl")
joblib.dump(vectorizer, "Sentiment_Models/tfidf_vectorizer.pkl")