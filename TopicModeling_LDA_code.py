#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec 30 12:46:15 2026

@author: mariamajalloh
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

## 1. Load Dataset
url = "https://raw.githubusercontent.com/AnhNguyen121203/KLU_Fundamentals_Of_Data_Science/main/article_data.csv"
df = pd.read_csv(url)

print("Dataset successfully loaded!")
print("Number of rows and columns:", df.shape)

## 2. Prepare Text Data
documents = df["article_text"].dropna().astype(str).tolist()

texts = [
    [word.lower() for word in document.split() if re.search(r"[a-zA-ZÀ-ỹ]", word)]
    for document in documents
]

print("Number of documents:", len(texts))
print("Sample cleaned words:", texts[0][:15])

## 3. Create Document-Term Matrix & Dictionary
cleaned_documents = [" ".join(doc) for doc in texts]

vectorizer = CountVectorizer(
    max_df=0.95,
    min_df=2,
    token_pattern=r"(?u)\b[^\d\W_]+(?:_[^\d\W_]+)*\b"
)

dtm = vectorizer.fit_transform(cleaned_documents)
feature_names = vectorizer.get_feature_names_out()

print("Document-term matrix shape:", dtm.shape)

dictionary = Dictionary(texts)
dictionary.filter_extremes(no_below=2, no_above=0.95)

print("Number of unique words:", len(dictionary))
print("First 10 dictionary items:", list(dictionary.items())[:10])

## 4. Train and Validate LDA Models (K = 2 to 6)
results = []
lda_models = {}

for k in range(2, 7):
    lda = LatentDirichletAllocation(
        n_components=k,
        random_state=42,
        learning_method="batch",
        max_iter=10
    )
    lda.fit(dtm)

    perplexity = lda.perplexity(dtm)

    topics = []
    for topic in lda.components_:
        top_indices = topic.argsort()[:-11:-1]
        top_words = [feature_names[i] for i in top_indices]
        topics.append(top_words)

    cm = CoherenceModel(
        topics=topics,
        texts=texts,
        dictionary=dictionary,
        coherence="c_v"
    )
    coherence = cm.get_coherence()

    overlaps = []
    for i in range(k):
        for j in range(i + 1, k):
            overlap = len(set(topics[i]) & set(topics[j])) / len(set(topics[i]) | set(topics[j]))
            overlaps.append(overlap)
    avg_overlap = np.mean(overlaps)

    results.append({
        "K": k,
        "Coherence": coherence,
        "Perplexity": perplexity,
        "Average Topic Overlap": avg_overlap
    })
    lda_models[k] = lda
    print(f"K = {k} completed")

validation_table = pd.DataFrame(results)
print("\nValidation Metrics:")
print(validation_table.round(3))

## 5. Inspect Selected Model (K = 4) Keywords
lda_4 = lda_models[4]
n_top_words = 10
topic_keywords = {}

print("\nSelected model: K = 4")
for topic_idx, topic in enumerate(lda_4.components_):
    top_word_indices = topic.argsort()[:-n_top_words-1:-1]
    top_words = [feature_names[i] for i in top_word_indices]
    topic_keywords[topic_idx + 1] = top_words
    print(f"Topic {topic_idx + 1}: {', '.join(top_words)}")

## 6. Calculate Topic Prevalence Across Articles
topic_data = df.dropna(subset=["article_text"]).reset_index(drop=True).copy()
doc_topic_dist = lda_4.transform(dtm)

topic_labels = [
    "Topic 1: Construction & Investment",
    "Topic 2: Aviation Operations & Airlines",
    "Topic 3: Flight Schedules & Connectivity",
    "Topic 4: Urban & Regional Development"
]

for idx, label in enumerate(topic_labels):
    topic_data[label] = doc_topic_dist[:, idx]

print("\nSample Article Topic Probabilities:")
print(topic_data[["title"] + topic_labels].head().round(3))

topic_shares = topic_data[topic_labels].mean() * 100

overall_topic_shares = pd.DataFrame({
    "Topic": topic_labels,
    "Topic Share (%)": topic_shares.values
})
print("\nOverall Topic Shares:")
print(overall_topic_shares.round(2))

## 7. Figure 6: Overall Topic Distribution Plot
fig, ax = plt.subplots(figsize=(10, 3))
colors = ['#4472C4', '#ED7D31', '#A5A5A5', '#70AD47']
left = 0

for label, color in zip(topic_labels, colors):
    value = topic_shares[label]
    ax.barh('All Articles', value, left=left, color=color, label=label)

    if value >= 5:
        ax.text(
            left + value / 2,
            0,
            f'{value:.1f}%',
            ha='center',
            va='center',
            color='white',
            fontweight='bold'
        )
    left += value

ax.set_xlim(0, 100)
ax.set_xlabel('Topic Share (%)')
ax.set_title('Figure 6. Overall Topic Distribution Across 36 Articles')
ax.legend(title='Topics', bbox_to_anchor=(1.02, 1), loc='upper left')

plt.tight_layout()
plt.show()
