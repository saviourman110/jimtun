# Language modeling using N-grams for next-word prediction.

import nltk
from nltk import ngrams
from collections import defaultdict
import random

text = """
NLTK is a widely used Python library for working with human language data """
import nltk


words = nltk.word_tokenize(text)

words = [word.lower() for word in words if word.isalnum()]

N = 2


ngrams_list = list(ngrams(words, N))

ngram_freq = defaultdict(int)
for ngram in ngrams_list:
    ngram_freq[ngram] += 1

def predict_next_word(prefix):
    # Filter N-grams that start with the given prefix
    matching_ngrams = [(ngram, freq) for ngram, freq in ngram_freq.items() if ngram[:-1] == prefix]
    if not matching_ngrams:
        return "No prediction available."
    
    max_freq = max(freq for _, freq in matching_ngrams)
    candidates = [ngram[-1] for ngram, freq in matching_ngrams if freq == max_freq]
    return random.choice(candidates)

user_input = input(f"Enter {N-1} word(s) as prefix for next-word prediction: ").lower().split()

if len(user_input) != N - 1:
    print(f"Please enter exactly {N-1} word(s) as prefix.")
else:
    prefix = tuple(user_input)
    prediction = predict_next_word(prefix)
    print(f"Prediction: {prediction}")
