# Information extraction using chunking, chinking, named entity recognition and Word Cloud.

import nltk
from nltk import word_tokenize, pos_tag, RegexpParser, ne_chunk
from wordcloud import WordCloud
import matplotlib.pyplot as plt

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('maxent_ne_chunker')
nltk.download('maxent_ne_chunker_tab')
nltk.download('words')

text = "Artificial intelligence and quantum computing are shaping the future of technology."


tokens = word_tokenize(text)
tags = pos_tag(tokens)

chunk_grammar = "NP: {<DT>?<JJ>*<NN.*>+}"
chunk_parser = RegexpParser(chunk_grammar)
chunk_tree = chunk_parser.parse(tags)
print("\n--- Chunking ---")
print(chunk_tree)

chink_grammar = """
  NP: {<.*>+}
      }<VB.*>+{
"""
chink_parser = RegexpParser(chink_grammar)
chink_tree = chink_parser.parse(tags)
print("\n--- Chinking ---")
print(chink_tree)

ner_tree = ne_chunk(tags)
print("\n--- Named Entity Recognition ---")
print(ner_tree)
wc = WordCloud(width=600, height=400, background_color="white").generate(text)
plt.imshow(wc)
plt.axis("off")
plt.title("Word Cloud")
plt.show()

