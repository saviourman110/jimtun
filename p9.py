# Text classification and similarity using word embedding.

#pip install gensim scikit-learn numpy

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

# Training Data
texts = [
    "I love machine learning",
    "AI is amazing",
    "I hate spam emails",
    "Spam messages are annoying"
]

labels = [1, 1, 0, 0]   


vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)


clf = LogisticRegression(max_iter=200)
clf.fit(X, labels)

test_text = "AI and machine learning"
test_vec = vectorizer.transform([test_text])

prediction = clf.predict(test_vec)
print("Classification Result:", prediction)


text1 = "machine learning is powerful"
text2 = "AI is powerful"

vec1 = vectorizer.transform([text1])
vec2 = vectorizer.transform([text2])

similarity = cosine_similarity(vec1, vec2)
print("Similarity Score:", similarity[0][0])

