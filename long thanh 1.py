import pandas as pd
from collections import Counter

url = "https://raw.githubusercontent.com/AnhNguyen121203/KLU_Fundamentals_Of_Data_Science/main/article_data.csv"

df = pd.read_csv(url)

print(df.head())
print(df.shape)
print(df.columns)
print(Counter(df['domain']))
print(Counter(df['category']))

body = df['article_text'].fillna('').str.strip()
print(df['article_text'].isna().sum())
print(df[df['article_text'].isna()][['title', 'category']])
body = df['article_text'].fillna('').str.strip()
print(body.isna().sum())
body = df['article_text'].fillna('').str.strip()

docs = body[body != '']

print(docs)
print(len(docs))
df_clean = df[body != '']

print(df_clean.shape)

df_clean['length'] = df_clean['article_text'].str.split().str.len()
print(df_clean.columns)
table1 = df_clean.groupby('category')['length'].agg(['count', 'mean', 'median', 'std'])
table1 = table1.sort_values('count', ascending=False)
table1.loc['Total'] = [
    len(df_clean),
    df_clean['length'].mean(),
    df_clean['length'].median(),
    df_clean['length'].std()
]

table1.insert(1, 'Share %', table1['count'] / len(df_clean) * 100)
table1.columns = [
    'Clean Article Count',
    'Share %',
    'Mean Word Count',
    'Median Word Count',
    'Standard Deviation'
]

table1.index.name = 'Category'
table1 = table1.round(2)

table1['Clean Article Count'] = table1['Clean Article Count'].astype(int)

table1['Share %'] = table1['Share %'].map('{:.2f}%'.format)

print(table1)
table1.to_csv('Table_1.csv', encoding='utf-8-sig')

import os
print(os.getcwd())

from matplotlib import pyplot as plt

df_time = df.copy()
df_time['date'] = pd.to_datetime(df_time['published_at'].str[:10])
if df_time['date'].isna().any():
    raise ValueError("Missing publication date. Check published_at.")

start = df_time['date'].min()
end = df_time['date'].max()
df_time['week'] = df_time['date'].dt.to_period('W-SUN')
weeks = pd.period_range(start, end, freq='W-SUN')
weekly = df_time.groupby('week').size().reindex(weeks, fill_value=0)
print(weekly)
print("Total articles:", weekly.sum())
assert weekly.sum() == len(df)

weekly_table = pd.DataFrame({
    'Start': [max(start, w.start_time) for w in weeks],
    'End': [min(end, w.end_time.normalize()) for w in weeks],
    'Number of Articles': weekly.values
})
weekly_table.to_csv('Weekly_Coverage.csv', index=False, encoding='utf-8-sig')

labels = weekly_table['Start'].dt.strftime('%d %b %Y')
plt.figure(figsize=(12, 6))
plt.plot(range(len(weekly)), weekly.values, color='#1B365D', marker='o', linewidth=2)
step = max(1, (len(weekly) + 11) // 12)
plt.xticks(range(0, len(weekly), step), labels.iloc[::step], rotation=30, ha='right')
plt.title(f"Weekly News Coverage Trend ({start:%d %b %Y} – {end:%d %b %Y})")
plt.xlabel('Week starting')
plt.ylabel('Number of Articles')
plt.ylim(0, weekly.max() + 2)
plt.grid(axis='y', alpha=0.3)
for i, count in enumerate(weekly):
    if count == weekly.max():
        plt.annotate(f'{count} articles', (i, count), xytext=(0, 14),
                     textcoords='offset points', ha='center', color='#D95F02')
plt.tight_layout()
plt.savefig('Figure_2.png', dpi=300)
plt.show()
plt.close()

category_count = df['category'].value_counts()

print(category_count)
category_count = category_count.sort_values(ascending=True)

plt.figure(figsize=(10, 5))

plt.barh(category_count.index,
         category_count.values,
         color='#1B365D')

plt.title('Article Distribution Across News Sections')
plt.xlabel('Number of Articles')
plt.ylabel('Editorial Category')

plt.tight_layout()
plt.savefig('Figure_3.png', dpi=300)
plt.show()
plt.close()
category_count.to_csv('Figure_3.csv', encoding='utf-8-sig')

import re

texts = df_clean['article_text']

print(texts.head())
texts = texts.str.lower()

print(texts.head())
texts = texts.str.replace(r'[\W\d_]+', ' ', regex=True)

texts = texts.str.strip()

print(texts.head())

phrases = [
    'sân bay', 'long thành', 'dự án',
    'cảng hàng không', 'quốc tế', 'thanh niên',
    'khai thác', 'hàng không', 'hành khách',
    'chuyến bay', 'đường bay', 'máy bay',
    'xây dựng', 'công trình', 'thi công',
    'hoàn thành', 'tiến độ', 'công suất',
    'nhà ga', 'đường băng', 'sân đỗ',
    'cao tốc', 'giao thông', 'kết nối',
    'vận tải', 'vận hành', 'vận chuyển',
    'hàng hóa', 'kho bãi', 'hải quan',
    'đầu tư', 'giải ngân', 'quy hoạch',
    'giải phóng mặt bằng', 'hạ tầng',
    'đồng nai', 'thời gian', 'giai đoạn',
    'cho biết', 'cơ quan', 'thủ tướng',
    'bồi thường', 'tái định cư','an toàn',
    'kiểm tra', 'chạy thử'
]
for phrase in sorted(phrases, key=len, reverse=True):
    texts = texts.str.replace(
        r'\b' + phrase + r'\b',
        phrase.replace(' ', '_'),
        regex=True
    )

print(texts.iloc[0][:500])

from pathlib import Path

from urllib.request import urlopen
stop_url = url.rsplit('/', 1)[0] + '/vietnamese-stopwords.txt'
with urlopen(stop_url, timeout=30) as response:
    stopwords = set(response.read().decode('utf-8-sig').splitlines())

custom_stopwords = {
    'sân_bay', 'long_thành', 'dự_án',
    'thanh_niên', 'cho_biết', 'quốc_tế',
    'cảng_hàng_không', 'ảnh', 'video'
}

stopwords.update(custom_stopwords)
clean_text = texts.apply(
    lambda text: ' '.join(
        word for word in text.split()
        if word not in stopwords
        and '_' in word
    )
)
print("Trước khi lọc:")
print(texts.iloc[0][:500])

print("Sau khi lọc:")
print(clean_text.iloc[0][:500])
print(clean_text.str.count(r'\blong_thành\b').sum())

from collections import Counter
import matplotlib.pyplot as plt

word_count = Counter(' '.join(clean_text).split())

terms, frequencies = zip(*word_count.most_common(15))

plt.figure(figsize=(10, 6))

plt.barh(terms, frequencies, color='#1B365D')

plt.gca().invert_yaxis()

plt.title('Top 15 Most Frequent Terms')
plt.xlabel('Frequency')
plt.ylabel('Terms')

plt.tight_layout()
plt.savefig('Term_Frequency.png', dpi=300)
plt.show()
plt.close()
pd.DataFrame(
    word_count.most_common(15),
    columns=['Term', 'Frequency']
).to_csv('Term_Frequency.csv', index=False, encoding='utf-8-sig')

from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter

word_count = Counter(' '.join(clean_text).split())
cloud = WordCloud(
    width=1200,
    height=600,
    background_color='white',
    random_state=42,
    color_func=lambda word, **kwargs:
        '#D95F02' if word in ['khai_thác', 'kết_nối', 'xây_dựng', 'hàng_không','giai_đoạn']
        else '#1B365D'
)
cloud.generate_from_frequencies(word_count)

plt.figure(figsize=(12, 6))
plt.imshow(cloud)
plt.axis('off')

plt.savefig('Word_Cloud.png', dpi=300)
plt.show()
plt.close()

lexicon = {
    'Airport Infrastructure': [
        'nhà ga', 'đường băng', 'sân đỗ', 'đường lăn'
    ],
    'Transport Connectivity': [
        'cao tốc', 'đường sắt', 'vành đai', 'kết nối'
    ],
    'Government and Investment': [
        'đầu tư', 'giải ngân', 'vốn', 'giải phóng mặt bằng'
    ],
    'Logistics and Operations': [
        'logistics', 'hàng hóa', 'kho bãi', 'hải quan'
    ]
}

texts = df['article_text'].str.lower().str.replace('_', ' ', regex=False)

results = []

for category, keywords in lexicon.items():
    pattern = r'\b(?:' + '|'.join(keywords) + r')\b'
    count = texts.str.contains(pattern, na=False).sum()

    results.append([category, count])

lexicon_table = pd.DataFrame(
    results,
    columns=['Category', 'Number of Articles']
)

print(lexicon_table)

lexicon_table.to_csv('Lexicon.csv', index=False, encoding='utf-8-sig')
