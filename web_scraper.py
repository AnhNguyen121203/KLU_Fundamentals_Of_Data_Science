import requests
from bs4 import BeautifulSoup
import pandas as pd

def create_urls(pages):

    root_urls = [
        'https://vnexpress.net/thoi-su',
        'https://vnexpress.net/the-gioi',
        'https://vnexpress.net/kinh-doanh',
        'https://vnexpress.net/khoa-hoc-cong-nghe',
        'https://vnexpress.net/bat-dong-san'
    ]

    urls = []
    for root_url in root_urls:
        urls.append(root_url)
        for page in range(2, pages, 1):
            urls.append(root_url + f"-p{page}")

    return urls

keywords = ['sân bay long thành', 'long thanh airport']
relevant_articles = []
i = 0
urls = create_urls(50)
total_urls = len(urls)

for url in urls:
    response = requests.get(url)
    soup = BeautifulSoup(response.content,"html.parser")

    i += 1
    print(f"Progress: {i} out of {total_urls}")

    articles = []

    # Extract article titles and links
    for article in soup.select("article"):
        title_tag = article.select_one("h1.title-news a, h3.title-news a")
        desc_tag = article.select_one("p.description")

        if title_tag:
            title = title_tag.get_text(strip=True)
            link = title_tag.get("href")
            description = (
                desc_tag.get_text(strip=True)
                if desc_tag
                else ""
            )

            if title and link:
                articles.append({
                    "title": title,
                    "link": link,
                    "description": description,
                    "sitemap": i
                })

    # Remove duplicates
    seen = set()
    unique_articles = []

    for item in articles:
        if item["link"] not in seen:
            seen.add(item["link"])
            unique_articles.append(item)

    # Print results
    for article in unique_articles:

        searchable_text = (
            article["title"] + " " + article["description"]
        ).lower()

        if any(keyword.lower() in searchable_text for keyword in keywords):
            relevant_articles.append(article)

    df = pd.DataFrame(unique_articles)
    df.to_csv("unique.csv", index=False, encoding="utf-8-sig")

# Optional: save to CSV
df = pd.DataFrame(relevant_articles)
df.to_csv("articles.csv", index=False, encoding="utf-8-sig")

