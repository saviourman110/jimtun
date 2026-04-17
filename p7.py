# NLP tasks using transformer pipelines: sentiment analysis, text generation,
# text summarization, sentence similarity

# 7.1 Python program to perform sentiment analysis on a given dataset.

import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('vader_lexicon')

import os
if not os.path.exists('data.csv'):
    sample_data = {
        'reviewText': [
            'This product is amazing! I love it so much.',
            'Terrible quality, waste of money.',
            'Excellent service and great quality! Highly recommend.',
            'Good value for money, satisfied with purchase.',
            'Five stars! Perfect product!'
        ]
    }
    df = pd.DataFrame(sample_data)
else:
    df = pd.read_csv('data.csv')

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    filtered_tokens = [token for token in tokens if token not in stopwords.words('english')]
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in filtered_tokens]
    processed_text = ' '.join(lemmatized_tokens)
    return processed_text

df['reviewText'] = df['reviewText'].apply(preprocess_text)

analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    scores = analyzer.polarity_scores(text)
    sentiment = 1 if scores['pos'] > 0 else 0
    return sentiment


df['sentiment'] = df['reviewText'].apply(get_sentiment)
print(df)
print(df['sentiment'].value_counts())

# 7.2 - Python program to perform text generation in NLP.

import nltk
import random
from nltk import ngrams
from collections import defaultdict, Counter

nltk.download('punkt')

text = """
Once upon a luminous, starry night in the quaint, enigmatic town of Serendipity
"""

# Preprocess
tokens = nltk.word_tokenize(text.lower())
words = [w for w in tokens if w.isalnum()]

N = 3 

model = defaultdict(Counter)

for ng in ngrams(words, N):
    prefix = ng[:-1]
    next_word = ng[-1]
    model[prefix][next_word] += 1

def weighted_choice(counter):
    words = list(counter.keys())
    weights = list(counter.values())
    return random.choices(words, weights=weights)[0]

def generate_sentence(start=None, max_words=25):
    if start:
        start_tokens = nltk.word_tokenize(start.lower())
        if len(start_tokens) != N-1:
            return f"Start must have {N-1} words."
        prefix = tuple(start_tokens)
        if prefix not in model:
            return "Start phrase not in model."
    else:
        prefix = random.choice(list(model.keys()))

# 7.3 Python program to perform text summarization in NLP.

#pip install sumy

original_text="""Junk foods taste good that's why it is mostly liked
by everyone of any age group especially kids and school going children.
They generally ask for the junk food daily because they have been trend so
by their parents from the childhood.
They never have been discussed by their parents about the harmful effects
of junk foods over health. According to the research by scientists,
it has been found that junk foods have negative effects on the health
in many ways. They are generally fried food found in the market in the packets.
They become high in calories, high in cholesterol, low in healthy nutrients,
high in sodium mineral, high in sugar, starch, unhealthy fat,
lack of protein and lack of dietary fibers.
Processed and junk foods are the means of rapid and unhealthy weight
gain and negatively impact the whole body throughout the life.
It makes able a person to gain excessive weight which is called as obesity.
Junk foods tastes good and looks good however do not fulfil the
healthy calorie requirement of the body. Some of the foods like french fries,
fried foods, pizza, burgers, candy, soft drinks, baked goods, ice cream,
cookies, etc are the example of high-sugar and high-fat containing foods.
It is found according to the Centres for Disease Control and
Prevention that Kids and children eating junk food are more prone to the
type-2 diabetes. In type-2 diabetes our body become unable to
regulate blood sugar level.
Risk of getting this disease is increasing as one become more obese or overweight.
It increases the risk of kidney failure. Eating junk food daily lead us to the
nutritional deficiencies in the body because it is lack of essential nutrients,
vitamins, iron, minerals and dietary fibers. It increases risk of
cardiovascular diseases because it is rich in saturated fat, sodium and bad cholesterol.
High sodium and bad cholesterol diet increases blood pressure and overloads the heart functioning.
One who like junk food develop more risk to put on extra weight and become fatter and unhealthier.
Junk foods contain high level carbohydrate which spike blood sugar level and make person more lethargic,
sleepy and less active and alert. Reflexes and senses of the people eating this food become
dull day by day thus they live more sedentary life.
Junk foods are the source of constipation and other disease like diabetes,
heart ailments, clogged arteries, heart attack, strokes, etc because of being poor in nutrition.
Junk food is the easiest way to gain unhealthy weight. The amount of fats and sugar in the food
makes you gain weight rapidly. However, this is not a healthy weight. It is more of fats and
cholesterol which will have a harmful impact on your health.
Junk food is also one of the main reasons for the increase in obesity nowadays.
This food only looks and tastes good, other than that, it has no positive points.
The amount of calorie your body requires to stay fit is not fulfilled by this food.
For instance, foods like French fries, burgers, candy, and cookies, all have high
amounts of sugar and fats. Therefore, this can result in long-term illnesses
like diabetes and high blood pressure. This may also result in kidney failure. Above all, you can get various nutritional deficiencies when you don’t consume the essential nutrients, vitamins, minerals and more. You become prone to cardiovascular diseases due to the consumption of bad cholesterol and fat plus sodium. In other words, all this interferes with the functioning of your heart. Furthermore, junk food contains a higher level of carbohydrates. It will instantly spike your blood sugar levels. This will result in lethargy, inactiveness, and sleepiness. A person reflex becomes dull overtime and they lead an inactive life. To make things worse, junk food also clogs your arteries and increases the risk of a heart attack. Therefore, it must be avoided at the first instance to save your life from becoming ruined.The main problem with junk food is that people don’t realize its ill effects now. When the time comes, it is too late. Most importantly, the issue is that it does not impact you instantly. It works on your overtime; you will face the consequences sooner or later. Thus, it is better to stop now.You can avoid junk food by encouraging your children from an early age to eat green vegetables. Their taste buds must be developed as such that they find healthy food tasty. Moreover, try to mix things up. Do not serve the same green vegetable daily in the same style. Incorporate different types of healthy food in their diet following different recipes. This will help them to try foods at home rather than being attracted to junk food.In short, do not deprive them completely of it as that will not help. Children will find one way or the other to have it.
Make sure you give them junk food in limited quantities and at healthy periods of time. """
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
my_parser = PlaintextParser.from_string(original_text,Tokenizer('english'))

# Summary of 3 sentences.
lex_rank_summarizer = LexRankSummarizer()
lexrank_summary = lex_rank_summarizer(my_parser.document,sentences_count=3)

# Display summary
for sentence in lexrank_summary:
  print(sentence)

