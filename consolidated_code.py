#!/usr/bin/env python3
"""Scrape Thanh Niên articles, parse them into article_data.csv, and analyze it."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud

try:
    from underthesea import word_tokenize
except ImportError:
    word_tokenize = None

BASE_DIR = Path(__file__).resolve().parent
ARTICLE_CSV = BASE_DIR / "article_data.csv"
STOPWORDS_URL = (
    "https://raw.githubusercontent.com/stopwords/"
    "vietnamese-stopwords/master/vietnamese-stopwords.txt"
)

KEYWORDS = ("sân bay long thành", "long thành airport", "san bay long thanh")
DEFAULT_START = date(2026, 1, 1)
DEFAULT_END = date(2026, 12, 29)
SITEMAP_URL = "https://thanhnien.vn/sitemap.xml"
ARTICLE_COLUMNS = [
    "title",
    "url",
    "lastmod",
    "content",
    "author",
    "published_date",
    "article_id",
    "canonical_url",
    "domain",
    "publisher",
    "language",
    "description",
    "sapo",
    "published_at",
    "modified_at",
    "category",
    "subcategory",
    "source_keywords",
    "source_tags",
    "word_count",
    "section_count",
    "article_text",
    "content_hash",
]


def clean_text(value):
    if value is None:
        return None
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None


def is_category(value, target):
    if not value:
        return False
    return clean_text(value).casefold() == target.casefold()


def tokenize_text(value):
    value = clean_text(value)
    if not value:
        return None
    if word_tokenize:
        return word_tokenize(value, format="text")
    return value


def load_stopwords():
    response = requests.get(STOPWORDS_URL, timeout=30)
    response.raise_for_status()
    return {
        line.strip()
        for line in response.content.decode("utf-8-sig").splitlines()
        if line.strip()
    }


def remove_stopwords(value):
    value = clean_text(value)
    if not value:
        return None
    stopwords = load_stopwords()
    tokens = value.split()
    result = [token for token in tokens if token not in stopwords]
    return " ".join(result) or None


def get_meta(soup, *, name=None, prop=None):
    attrs = {"name": name} if name else {"property": prop}
    tag = soup.find("meta", attrs=attrs)
    return clean_text(tag.get("content")) if tag else None


def extract_article_id(url):
    match = re.search(r"-(\d+)\.htm(?:\?.*)?$", url or "")
    return match.group(1) if match else None


def hash_text(text):
    if not text:
        return None
    normalized = clean_text(text).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_json_ld(soup):
    records = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return records


def find_news_article_json_ld(records):
    types = {"NewsArticle", "Article", "ReportageNewsArticle"}
    for item in records:
        if isinstance(item, dict):
            if item.get("@type") in types:
                return item
            graph = item.get("@graph")
            if isinstance(graph, list):
                for obj in graph:
                    if isinstance(obj, dict) and obj.get("@type") in types:
                        return obj
    return {}


def extract_author(article, soup):
    author = article.get("author")
    if isinstance(author, dict):
        name = clean_text(author.get("name"))
        if name:
            return name
    if isinstance(author, list):
        names = [
            clean_text(person.get("name"))
            for person in author
            if isinstance(person, dict) and clean_text(person.get("name"))
        ]
        if names:
            return "; ".join(names)
    tag = soup.select_one('[data-role="author"] .name')
    if tag:
        return clean_text(tag.get_text(" ", strip=True))
    return get_meta(soup, prop="article:author")


def extract_category(soup):
    tag = soup.select_one('[data-role="cate-name-parent"]')
    if tag:
        return clean_text(tag.get_text(" ", strip=True))
    return get_meta(soup, prop="mrf:sections")


def extract_subcategory(soup):
    tag = soup.select_one('[data-role="cate-name"]')
    if tag:
        return clean_text(tag.get_text(" ", strip=True))
    return get_meta(soup, prop="article:section")


def parse_article_html(html):
    """Parse one Thanh Niên HTML page and return one article-data record."""
    soup = BeautifulSoup(html, "lxml")
    json_ld = extract_json_ld(soup)
    article = find_news_article_json_ld(json_ld)

    canonical_tag = soup.find("link", rel="canonical")
    canonical_url = (
        canonical_tag.get("href")
        if canonical_tag
        else get_meta(soup, prop="og:url")
    )
    canonical_url = canonical_url or get_meta(soup, prop="og:url")
    domain = urlparse(canonical_url).netloc if canonical_url else None

    title_tag = soup.select_one('[data-role="title"]')
    title = (
        clean_text(title_tag.get_text(" ", strip=True))
        if title_tag
        else None
    )
    title = title or clean_text(article.get("headline")) or get_meta(soup, prop="og:title")

    sapo_tag = soup.select_one('[data-role="sapo"]')
    sapo = (
        clean_text(sapo_tag.get_text(" ", strip=True))
        if sapo_tag
        else None
    )

    content = soup.select_one('[data-role="content"][itemprop="articleBody"]')
    content = content or soup.select_one('[data-role="content"]')
    paragraphs = []
    if content:
        for paragraph in content.find_all("p"):
            if paragraph.find_parent("figcaption"):
                continue
            widget = paragraph.find_parent(
                class_=lambda value: value and "VCSortableInPreviewMode" in str(value)
            )
            if widget:
                continue
            text = clean_text(paragraph.get_text(" ", strip=True))
            if text:
                paragraphs.append(text)

    article_text = remove_stopwords(tokenize_text("\n\n".join(paragraphs)))
    section_count = 0
    if content:
        section_count = len(content.find_all(["h2", "h3"]))

    publisher = article.get("publisher")
    if isinstance(publisher, dict):
        publisher = clean_text(publisher.get("name"))
    publisher = publisher or get_meta(soup, prop="og:site_name")

    description = clean_text(article.get("description")) or get_meta(soup, name="description")
    published_at = clean_text(article.get("datePublished")) or get_meta(
        soup, prop="article:published_time"
    )
    modified_at = clean_text(article.get("dateModified"))
    if not modified_at:
        modified_meta = soup.find("meta", attrs={"itemprop": "dateModified"})
        modified_at = clean_text(modified_meta.get("content")) if modified_meta else None

    keywords = article.get("keywords")
    if isinstance(keywords, str):
        source_keywords = [clean_text(item) for item in keywords.split(",")]
    elif isinstance(keywords, list):
        source_keywords = [clean_text(item) for item in keywords]
    else:
        keyword_meta = get_meta(soup, name="keywords")
        source_keywords = (
            [clean_text(item) for item in keyword_meta.split(",")] if keyword_meta else []
        )
    source_keywords = [item for item in source_keywords if item]

    source_tags = []
    for tag in soup.select('.detail-tab[data-role="tags"] a.item'):
        text = clean_text(tag.get_text(" ", strip=True))
        if text:
            source_tags.append(text)
    source_tags = list(dict.fromkeys(source_tags))

    word_count = article.get("wordCount")
    if word_count is None and article_text:
        word_count = len(article_text.split())

    record = {
        "title": tokenize_text(title),
        "url": canonical_url,
        "lastmod": None,
        "content": None,
        "author": tokenize_text(extract_author(article, soup)),
        "published_date": None,
        "article_id": extract_article_id(canonical_url),
        "canonical_url": canonical_url,
        "domain": domain,
        "publisher": tokenize_text(publisher),
        "language": soup.html.get("lang") if soup.html else None,
        "description": tokenize_text(description),
        "sapo": tokenize_text(sapo),
        "published_at": published_at,
        "modified_at": modified_at,
        "category": tokenize_text(extract_category(soup)),
        "subcategory": tokenize_text(extract_subcategory(soup)),
        "source_keywords": " | ".join(source_keywords),
        "source_tags": " | ".join(source_tags),
        "word_count": word_count,
        "section_count": section_count,
        "article_text": article_text,
        "content_hash": hash_text(article_text),
    }
    return record


def parse_sitemaps(start=DEFAULT_START, end=DEFAULT_END, url=SITEMAP_URL):
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "lxml")
    sitemap_entries = []
    for sitemap in soup.find_all("sitemap"):
        link = clean_text(sitemap.loc.get_text(strip=True)) if sitemap.loc else None
        if not link:
            continue
        match = re.search(r"sitemaps-(\d{4})-(\d{2})-(\d{2})-(\d{2})\.xml$", link)
        if not match:
            continue
        year, month, day, end_day = map(int, match.groups())
        sitemap_start = date(year, month, day)
        sitemap_end = date(year, month, end_day)
        if sitemap_start >= start and sitemap_end <= end:
            sitemap_entries.append({"link": link, "start_date": sitemap_start, "end_date": sitemap_end})
    return sitemap_entries


def parse_articles(sitemap_entry):
    while True:
        try:
            response = requests.get(sitemap_entry["link"], timeout=30)
            response.raise_for_status()
            break
        except requests.RequestException:
            continue
    soup = BeautifulSoup(response.content, "lxml")
    articles = []
    seen = set()
    for item in soup.find_all("url"):
        loc = item.find("loc")
        url = clean_text(loc.get_text(strip=True)) if loc else None
        if not url or url in seen:
            continue
        seen.add(url)
        title_tag = item.find("image:title")
        title = clean_text(title_tag.get_text(strip=True)) if title_tag else None
        if not title and url:
            title = os.path.splitext(os.path.basename(urlparse(url).path))[0].replace("-", " ")
        lastmod_tag = item.find("lastmod")
        articles.append(
            {
                "title": title,
                "url": url,
                "lastmod": clean_text(lastmod_tag.get_text(strip=True))
                if lastmod_tag
                else None,
            }
        )
    return articles


def scrape_and_parse(start=DEFAULT_START, end=DEFAULT_END):
    sitemaps = parse_sitemaps(start, end)
    articles = []
    for index, sitemap_entry in enumerate(sitemaps, start=1):
        print(f"Parsing sitemap {index}/{len(sitemaps)}")
        articles.extend(parse_articles(sitemap_entry))

    relevant = [
        article
        for article in articles
        if any(keyword in (article["title"] or "").lower() for keyword in KEYWORDS)
    ]

    records = []
    for index, article in enumerate(relevant, start=1):
        print(f"Parsing article {index}/{len(relevant)}")
        response = requests.get(article["url"], timeout=30)
        response.raise_for_status()
        record = parse_article_html(response.content)
        record["title"] = record["title"] or article["title"]
        record["lastmod"] = article["lastmod"]
        if is_category(record["category"], "video"):
            continue
        records.append(record)

    output = pd.DataFrame(records, columns=ARTICLE_COLUMNS)
    output = output[
        ~output["category"].fillna("").map(
            lambda category: is_category(category, "video")
        )
    ].copy()
    output.to_csv(ARTICLE_CSV, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(output)} records to {ARTICLE_CSV}")
    return output


def load_article_data():
    if not ARTICLE_CSV.exists():
        raise FileNotFoundError(
            f"{ARTICLE_CSV} not found. Run the scraper/parser first."
        )
    try:
        df = pd.read_csv(ARTICLE_CSV)
    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"{ARTICLE_CSV} is empty or has no header. Run the scraper/parser "
            "to regenerate article_data.csv."
        ) from error
    if "category" in df.columns:
        df = df[
            ~df["category"].fillna("").map(
                lambda category: is_category(category, "video")
            )
        ].copy()
    validate_article_data(df)
    return df


def validate_article_data(df):
    required = {"article_text", "category", "published_at"}
    missing = required.difference(df.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(
            f"{ARTICLE_CSV} is missing required column(s): {missing_list}. "
            "Run the scraper/parser to regenerate article_data.csv."
        )
    if df.empty:
        raise ValueError(
            f"{ARTICLE_CSV} contains no articles. Run the scraper/parser "
            "to regenerate article_data.csv."
        )


def run_visualizations():
    df = load_article_data()
    validate_article_data(df)
    df = df.copy()
    df["article_text"] = df["article_text"].fillna("").str.strip()
    clean = df[df["article_text"] != ""].copy()
    clean["length"] = clean["article_text"].str.split().str.len()

    table = clean.groupby("category", dropna=False)["length"].agg(
        ["count", "mean", "median", "std"]
    )
    table = table.sort_values("count", ascending=False)
    table.loc["Total"] = [
        len(clean),
        clean["length"].mean(),
        clean["length"].median(),
        clean["length"].std(),
    ]
    table.insert(1, "Share %", table["count"] / len(clean) * 100)
    table.columns = [
        "Clean Article Count",
        "Share %",
        "Mean Word Count",
        "Median Word Count",
        "Standard Deviation",
    ]
    table["Clean Article Count"] = table["Clean Article Count"].astype(int)
    table["Share %"] = table["Share %"].map("{:.2f}%".format)
    table.round(2).to_csv(BASE_DIR / "Table_1.csv", encoding="utf-8-sig")

    df_time = df.copy()
    df_time["date"] = pd.to_datetime(df_time["published_at"].astype(str).str[:10])
    df_time = df_time.dropna(subset=["date"])
    weekly = df_time.set_index("date").resample("W-SUN").size()
    weekly_table = pd.DataFrame(
        {"Start": weekly.index, "Number of Articles": weekly.values}
    )
    weekly_table.to_csv(BASE_DIR / "Weekly_Coverage.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(12, 6))
    plt.plot(range(len(weekly)), weekly.values, color="#1B365D", marker="o")
    plt.title(
        f"Figure 2. Weekly News Coverage ({df_time['date'].min():%d %b %Y} "
        f"– {df_time['date'].max():%d %b %Y})"
    )
    plt.xlabel("Week")
    plt.ylabel("Number of Articles")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "Figure_2.png", dpi=300)
    plt.close()

    category_count = df["category"].value_counts().sort_values()
    plt.figure(figsize=(10, 5))
    plt.barh(category_count.index, category_count.values, color="#1B365D")
    plt.title(f"Figure 3. Distribution of {len(df)} Published Items Across Sections")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "Figure_3.png", dpi=300)
    plt.close()
    category_count.to_csv(BASE_DIR / "Figure_3.csv", encoding="utf-8-sig")

    texts = clean["article_text"].str.lower().str.replace(r"[\W\d_]+", " ", regex=True)
    phrases = [
        "sân bay", "long thành", "dự án", "cảng hàng không", "quốc tế",
        "khai thác", "hàng không", "hành khách", "chuyến bay", "đường bay",
        "máy bay", "xây dựng", "công trình", "thi công", "hoàn thành",
        "tiến độ", "công suất", "nhà ga", "đường băng", "sân đỗ",
        "cao tốc", "giao thông", "kết nối", "vận tải", "vận hành",
        "hàng hóa", "kho bãi", "hải quan", "đầu tư", "giải ngân",
        "quy hoạch", "giải phóng mặt bằng", "hạ tầng", "đồng nai",
        "giai đoạn", "an toàn", "kiểm tra", "chạy thử",
    ]
    for phrase in sorted(phrases, key=len, reverse=True):
        texts = texts.str.replace(
            rf"\b{re.escape(phrase)}\b", phrase.replace(" ", "_"), regex=True
        )
    stopwords = load_stopwords()
    stopwords.update(
        {"sân_bay", "long_thành", "dự_án", "thanh_niên", "cho_biết", "quốc_tế"}
    )
    cleaned = texts.apply(
        lambda text: " ".join(
            word for word in text.split()
            if word not in stopwords and "_" in word
        )
    )
    word_count = Counter(" ".join(cleaned).split())
    terms, frequencies = zip(*word_count.most_common(15))
    plt.figure(figsize=(10, 6))
    plt.barh(terms, frequencies, color="#1B365D")
    plt.gca().invert_yaxis()
    plt.title(f"Figure 4. Top 15 Most Frequent Terms in {len(clean)} Article Bodies")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "Term_Frequency.png", dpi=300)
    plt.close()
    pd.DataFrame(word_count.most_common(15), columns=["Term", "Frequency"]).to_csv(
        BASE_DIR / "Term_Frequency.csv", index=False, encoding="utf-8-sig"
    )

    cloud = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        random_state=42,
        color_func=lambda word, **kwargs: (
            "#D95F02"
            if word in {
                "khai_thác",
                "kết_nối",
                "xây_dựng",
                "hàng_không",
                "giai_đoạn",
            }
            else "#1B365D"
        ),
    )
    cloud.generate_from_frequencies(word_count)
    plt.figure(figsize=(12, 6))
    plt.imshow(cloud)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(BASE_DIR / "Figure_5.png", dpi=300)
    plt.close()

    lexicon = {
        "Airport Infrastructure": ["nhà ga", "đường băng", "sân đỗ", "đường lăn"],
        "Transport Connectivity": ["cao tốc", "đường sắt", "vành đai", "kết nối"],
        "Government and Investment": ["đầu tư", "giải ngân", "vốn", "giải phóng mặt bằng"],
        "Logistics and Operations": ["logistics", "hàng hóa", "kho bãi", "hải quan"],
    }
    lexical_text = df["article_text"].fillna("").str.lower().str.replace("_", " ", regex=False)
    lexicon_table = pd.DataFrame(
        [
            (
                category,
                lexical_text.str.contains(
                    r"\b(?:"
                    + "|".join(re.escape(keyword) for keyword in keywords)
                    + r")\b",
                    na=False,
                ).sum(),
            )
            for category, keywords in lexicon.items()
        ],
        columns=["Category", "Number of Articles"],
    )
    lexicon_table.to_csv(BASE_DIR / "Lexicon.csv", index=False, encoding="utf-8-sig")


def run_sentiment_analysis():
    df = load_article_data()
    validate_article_data(df)

    positive_indicators = [
        "hoàn_thành",
        "hoàn_thiện",
        "sẵn_sàng",
        "thành_công",
        "khai_trương",
        "hoàn_tất",
        "tăng_tốc",
        "bảo_đảm",
        "thử_nghiệm",
        "triển_khai",
        "phát_triển",
        "đồng_bộ",
    ]
    negative_indicators = [
        "lùi",
        "vướng_mắc",
        "thiếu_hụt",
        "trễ_hẹn",
        "chậm_trễ",
        "chậm",
        "trễ",
        "nguy_cơ",
        "lo_ngại",
        "bất_cập",
        "hạn_chế",
        "điều_chỉnh",
        "khó",
    ]

    def normalize_sentiment_text(value):
        value = str(value).lower()
        value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
        return value.strip()

    sentiment_text = df["article_text"].fillna("").map(normalize_sentiment_text)

    def count_indicator(text, indicator):
        return text.split().count(indicator)

    sentiment_rows = []
    for article_number, (source_row, text) in enumerate(
        sentiment_text.items(), start=1
    ):
        positive_count = sum(
            count_indicator(text, term) for term in positive_indicators
        )
        negative_count = sum(
            count_indicator(text, term) for term in negative_indicators
        )
        net_score = positive_count - negative_count
        if net_score > 0:
            sentiment_class = "Positive"
        elif net_score < 0:
            sentiment_class = "Negative/Cautionary"
        else:
            sentiment_class = "Neutral"
        sentiment_rows.append(
            [
                article_number,
                source_row,
                df.loc[source_row, "title"],
                positive_count,
                negative_count,
                net_score,
                sentiment_class,
            ]
        )

    sentiment_results = pd.DataFrame(
        sentiment_rows,
        columns=[
            "Article Number",
            "Source Row",
            "Title",
            "Positive Count",
            "Negative Count",
            "Net Score",
            "Sentiment",
        ],
    )

    indicator_rows = []
    for polarity, indicators in [
        ("Positive", positive_indicators),
        ("Negative/Cautionary", negative_indicators),
    ]:
        for indicator in indicators:
            counts = sentiment_text.map(
                lambda text: count_indicator(text, indicator)
            )
            indicator_rows.append(
                [
                    polarity,
                    indicator,
                    int(counts.sum()),
                    int((counts > 0).sum()),
                ]
            )

    sentiment_lexicon = pd.DataFrame(
        indicator_rows,
        columns=[
            "Polarity",
            "Indicator",
            "Total Occurrences",
            "Articles Containing",
        ],
    )

    sentiment_summary = (
        sentiment_results["Sentiment"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative/Cautionary"], fill_value=0)
        .rename_axis("Sentiment")
        .reset_index(name="Articles")
    )
    sentiment_summary["Share %"] = (
        sentiment_summary["Articles"] / len(sentiment_results) * 100
    ).round(2)

    print("\nSentiment indicators:")
    print(f"Positive indicators: {len(positive_indicators)}")
    print(f"Negative indicators: {len(negative_indicators)}")
    print(
        "Total positive indicator occurrences: "
        f'{sentiment_results["Positive Count"].sum()}'
    )
    print(
        "Total negative indicator occurrences: "
        f'{sentiment_results["Negative Count"].sum()}'
    )
    print("\nSentiment classification by article:")
    print(sentiment_summary.to_string(index=False))

    sentiment_lexicon.to_csv(
        BASE_DIR / "Sentiment_Lexicon.csv",
        index=False,
        encoding="utf-8-sig",
    )
    sentiment_results.to_csv(
        BASE_DIR / "Sentiment_Article_Scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    sentiment_summary.to_csv(
        BASE_DIR / "Sentiment_Summary.csv",
        index=False,
        encoding="utf-8-sig",
    )


def run_lda():
    df = load_article_data()
    validate_article_data(df)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    documents = df["article_text"].dropna().astype(str).tolist()
    texts = [
        [word.lower() for word in document.split() if re.search(r"[a-zA-ZÀ-ỹ]", word)]
        for document in documents
    ]
    cleaned_documents = [" ".join(document) for document in texts]
    vectorizer = CountVectorizer(
        max_df=0.95,
        min_df=2,
        token_pattern=r"(?u)\b[^\d\W_]+(?:_[^\d\W_]+)*\b",
    )
    dtm = vectorizer.fit_transform(cleaned_documents)
    feature_names = vectorizer.get_feature_names_out()
    if dtm.shape[1] == 0:
        print("Not enough text to run LDA.")
        return

    lda = LatentDirichletAllocation(
        n_components=4,
        random_state=42,
        learning_method="batch",
        max_iter=10,
    )
    lda.fit(dtm)
    topic_labels = [
        "Topic 1: Construction & Investment",
        "Topic 2: Aviation Operations & Airlines",
        "Topic 3: Flight Schedules & Connectivity",
        "Topic 4: Urban & Regional Development",
    ]

    topic_word_lists = []
    for topic_index, topic in enumerate(lda.components_, start=1):
        indices = topic.argsort()[-10:][::-1]
        words = [feature_names[index] for index in indices]
        topic_word_lists.append(words)
        print(f"Topic {topic_index}: {', '.join(words)}")

    topic_labels = [
        "Airport Infrastructure\nInvestment and\nConstruction Progress",
        "Airline Operations and\nAirport Readiness",
        "Flight Connectivity\nand Passenger Access",
        "Urban Development\nand Regional\nConnectivity",
    ]
    core_narratives = [
        "Coverage of infrastructure investment, construction packages, project implementation and progress towards completion.",
        "Coverage of airline operations, international flights, passenger services, airport systems and operational readiness.",
        "Coverage of flight connections, passenger movement, airport access, accessibility and the relationship between Long Thanh and Ho Chi Minh City.",
        "Coverage of urban development, regional services, spatial planning and the airport's potential influence on surrounding areas.",
    ]
    topic_table = pd.DataFrame(
        {
            "Topic ID": [f"Topic {i}" for i in range(1, 5)],
            "Business-Aligned\nTopic Label": topic_labels,
            "Top 10 Weighted\nKeywords": [
                ", ".join(words) for words in topic_word_lists
            ],
            "Core Narrative\nSummary": core_narratives,
        }
    )
    topic_table.to_csv(
        BASE_DIR / "Topic_Summary_Table.csv",
        index=False,
        encoding="utf-8-sig",
    )

    doc_topic_dist = lda.transform(dtm)
    topic_shares = doc_topic_dist.mean(axis=0) * 100

    fig, ax = plt.subplots(figsize=(10, 3))
    colors = ["#4472C4", "#ED7D31", "#A5A5A5", "#70AD47"]
    left = 0

    for label, value, color in zip(topic_labels, topic_shares, colors):
        ax.barh("All Articles", value, left=left, color=color, label=label)
        if value >= 5:
            ax.text(
                left + value / 2,
                0,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
            )
        left += value

    ax.set_xlim(0, 100)
    ax.set_xlabel("Topic Share (%)")
    ax.set_title(
        f"Figure 6. Overall Topic Distribution Across {len(documents)} Articles"
    )
    ax.legend(title="Topics", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "Figure_6.png", dpi=300)
    plt.close(fig)

    pd.DataFrame(
        {"Topic": topic_labels, "Topic Share (%)": topic_shares}
    ).to_csv(BASE_DIR / "Figure_6.csv", index=False, encoding="utf-8-sig")


def main():
    scrape_and_parse()
    run_visualizations()
    run_sentiment_analysis()
    run_lda()


if __name__ == "__main__":
    main()
