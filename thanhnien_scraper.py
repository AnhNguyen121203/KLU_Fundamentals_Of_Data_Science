import requests
from bs4 import BeautifulSoup, CData
from datetime import datetime
import pandas as pd
from urllib.parse import urlparse
import os
import re
import html_parser as parser

def parse_sitemaps(start, end, url='https://thanhnien.vn/sitemap.xml'):

    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'lxml')
    urls = []
    

    for sitemap in soup.find_all('sitemap'):
        site_link = sitemap.loc.text

        #Using the sitemap link regex pattern to determine the archive date range
        site_name = os.path.basename(urlparse(site_link).path)
        match = re.search(r'sitemaps-(\d{4})-(\d{2})-(\d{2})-(\d{2})\.xml$', site_name)

        if match:
            site_start_date = datetime.date(datetime(int(match.group(1)),int(match.group(2)),int(match.group(3))))
            site_end_date = datetime.date(datetime(int(match.group(1)),int(match.group(2)),int(match.group(4))))

            if site_start_date >= start and site_end_date <= end:
                urls.append({
                    "link": site_link,
                    "start_date": site_start_date,
                    "end_date": site_end_date
                })

    return urls

def parse_articles(url):
    
    articles = []
    while True:
        try:
            response = requests.get(url["link"])
            soup = BeautifulSoup(response.content, 'lxml')
            break
        except:
            continue
    
    for item in soup.find_all("url"):

        loc = item.find("loc")
        lastmod = item.find("lastmod")

        title_tag = item.find("image:title")

        articles.append({
            "title": title_tag.get_text(strip=True) if title_tag else os.path.splitext(os.path.basename(urlparse(loc.get_text(strip=True)).path))[0].replace("-", " ") if loc else "",
            "url": loc.get_text(strip=True) if loc else "",
            "lastmod": lastmod.get_text(strip=True) if lastmod else ""
        })

    seen = set()
    unique_links = []
    for article in articles:
        if article["url"] not in seen:
            seen.add(article["url"])
            unique_links.append(article)
    return unique_links

def article_filter(articles):

    relevant_articles = []
    
    for article in articles:
        if any(keyword in article["title"].lower() for keyword in keywords):
            relevant_articles.append(article)

    return relevant_articles

def article_extract(relevant_articles):

    for article in relevant_articles:
        response = requests.get(article["url"])
        soup = BeautifulSoup(response.content, 'html.parser')
        parser.parse(soup)


keywords = [
    "sân bay long thành",
    "long thành airport",
    "san bay long thanh"
]
start = datetime.date(datetime(2026,1,1))
end = datetime.date(datetime(2026,12,1))

urls = parse_sitemaps(start, end)
total = len(urls)
articles = []
i = 0

for url in urls:
    articles.extend(parse_articles(url))
    i += 1
    print(f"Progress: {i} out of {total}")

relevant_articles = article_filter(articles)

article_extract(relevant_articles)

df = pd.DataFrame(articles)
df.to_csv("articles.csv", index=False, encoding="utf-8-sig")

df = pd.DataFrame(relevant_articles)
df.to_csv("relevant_articles.csv", index=False, encoding="utf-8-sig")