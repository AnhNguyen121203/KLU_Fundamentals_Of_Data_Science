import requests
from bs4 import BeautifulSoup
from datetime import datetime

def parse_sitemaps(url='https://thanhnien.vn/sitemap.xml'):

    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'lxml')
    urls = []

    for sitemap in soup.find_all('sitemap'):
        urls.append({
            "link": sitemap.loc.text,
            "date": datetime.date(datetime.fromisoformat(sitemap.lastmod.text))
        })

    return urls

def parse_articles(url):

    articles = []
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'lxml')

    for item in soup.find_all("url"):

        loc = item.find("loc")
        lastmod = item.find("lastmod")

        title_tag = item.find("image:title")

        articles.append({
            "title": title_tag.get_text(strip=True) if title_tag else "",
            "url": loc.get_text(strip=True) if loc else "",
            "lastmod": lastmod.get_text(strip=True) if lastmod else ""
        })

print(parse_sitemaps)