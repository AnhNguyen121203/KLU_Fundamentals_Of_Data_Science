# ============================================================
# NEWS ARTICLE HTML PARSER
# Designed for saved Thanh Nien article HTML
#
# pip install beautifulsoup4 pandas lxml underthesea
# ============================================================

from bs4 import BeautifulSoup
from pathlib import Path
from urllib.parse import urlparse, urljoin
import pandas as pd
import json
import re
import hashlib
from underthesea import word_tokenize

# ============================================================
# GENERAL HELPERS
# ============================================================

STOPWORDS_PATH = Path(__file__).with_name("vietnamese-stopwords.txt")


def load_stopwords():
    """Load Vietnamese stopwords from the project stopword file."""

    if not STOPWORDS_PATH.exists():
        raise FileNotFoundError(
            f"Vietnamese stopword file not found: {STOPWORDS_PATH}"
        )

    with STOPWORDS_PATH.open(encoding="utf-8") as stopword_file:
        return {
            word_tokenize(line.strip(), format="text")
            for line in stopword_file
            if line.strip()
        }


VIETNAMESE_STOPWORDS = load_stopwords()

STOPWORD_PATTERN = re.compile(
    r"(?<!\S)(?:{})(?!\S)".format("|".join(
        re.escape(stopword)
        for stopword in sorted(
            VIETNAMESE_STOPWORDS,
            key=lambda item: len(item),
            reverse=True
        )
    ))
)


def clean_text(value):
    """Normalize whitespace in extracted text."""

    if value is None:
        return None

    value = str(value)

    value = re.sub(r"\s+", " ", value).strip()

    return value or None


def tokenize_text(value):
    """Normalize and tokenize Vietnamese text for storage."""

    value = clean_text(value)

    if not value:
        return None

    return word_tokenize(value, format="text")


def remove_stopwords(value):
    """Remove Vietnamese stopwords from tokenized text."""

    value = clean_text(value)

    if not value:
        return None

    value = STOPWORD_PATTERN.sub(" ", value)

    return " ".join(value.split()) or None


def tokenize_values(values):
    """Tokenize a collection of text values, excluding empty entries."""

    return [
        tokenized
        for value in values
        if (tokenized := tokenize_text(value))
    ]


def get_meta(soup, *, name=None, prop=None):
    """
    Return content from a <meta> tag.

    Examples:
        get_meta(soup, name="description")
        get_meta(soup, prop="og:title")
    """

    attrs = {}

    if name:
        attrs["name"] = name

    if prop:
        attrs["property"] = prop

    tag = soup.find("meta", attrs=attrs)

    if not tag:
        return None

    return clean_text(tag.get("content"))


def absolute_url(url, base_url):
    """Convert relative URLs to absolute URLs."""

    if not url:
        return None

    if not base_url:
        return url

    return urljoin(base_url, url)


def extract_article_id(url):
    """
    Thanh Nien URLs commonly end with something like:

        ...-185261029224823348.htm

    Returns:
        185261029224823348
    """

    if not url:
        return None

    match = re.search(r"-(\d+)\.htm(?:\?.*)?$", url)

    return match.group(1) if match else None


def hash_text(text):
    """SHA256 hash for duplicate detection."""

    if not text:
        return None

    normalized = clean_text(text).lower()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# ============================================================
# JSON-LD
# ============================================================

def extract_json_ld(soup):
    """
    Return all valid JSON-LD blocks.
    """

    results = []

    for script in soup.find_all(
        "script",
        attrs={"type": "application/ld+json"}
    ):

        raw = script.string

        if not raw:
            continue

        try:
            data = json.loads(raw)
            results.append(data)

        except json.JSONDecodeError:
            # Do not allow malformed JSON-LD to kill the parser.
            continue

    return results


def find_news_article_json_ld(json_ld):
    """
    Locate the NewsArticle object.
    """

    for item in json_ld:

        if isinstance(item, dict):

            if item.get("@type") in {
                "NewsArticle",
                "Article",
                "ReportageNewsArticle"
            }:
                return item

            graph = item.get("@graph")

            if isinstance(graph, list):

                for obj in graph:

                    if (
                        isinstance(obj, dict)
                        and obj.get("@type") in {
                            "NewsArticle",
                            "Article",
                            "ReportageNewsArticle"
                        }
                    ):
                        return obj

    return {}


# ============================================================
# ARTICLE CONTENT
# ============================================================

def get_content_container(soup):
    """
    Main article body on the example page:

        <div data-role="content" itemprop="articleBody">
    """

    content = soup.select_one(
        '[data-role="content"][itemprop="articleBody"]'
    )

    if content:
        return content

    # Fallback
    return soup.select_one('[data-role="content"]')


def paragraph_is_article_text(tag):
    """
    Determine whether a paragraph belongs to the normal article
    text rather than an image/video caption or embedded widget.
    """

    if tag.name != "p":
        return False

    # Paragraphs inside these elements should not be counted as
    # normal article paragraphs.
    excluded_parents = [
        "figcaption",
    ]

    for parent_name in excluded_parents:
        if tag.find_parent(parent_name):
            return False

    # Exclude CMS media/widget content.
    widget = tag.find_parent(
        class_=lambda x:
            x and "VCSortableInPreviewMode" in str(x)
    )

    if widget:
        return False

    return True


def extract_paragraphs(content):
    """
    Return clean article paragraphs.
    """

    if not content:
        return []

    paragraphs = []

    for p in content.find_all("p"):

        if not paragraph_is_article_text(p):
            continue

        text = clean_text(
            p.get_text(" ", strip=True)
        )

        if text:
            paragraphs.append(text)

    return paragraphs


# ============================================================
# ARTICLE SECTIONS
# ============================================================

def extract_sections(content):
    """
    Extract H2/H3 sections together with their following text.

    Result example:

    [
        {
            "section_number": 1,
            "section_title": "...",
            "section_text": "..."
        }
    ]
    """

    if not content:
        return []

    sections = []

    current_title = None
    current_paragraphs = []

    section_number = 0

    for element in content.children:

        if not getattr(element, "name", None):
            continue

        # --------------------------------------------
        # Heading
        # --------------------------------------------

        if element.name in {"h2", "h3"}:

            # Save previous section
            if current_title or current_paragraphs:

                section_number += 1

                sections.append({
                    "section_number": section_number,
                    "section_title": tokenize_text(current_title),
                    "section_text": tokenize_text(
                        " ".join(current_paragraphs)
                    )
                })

            current_title = element.get_text(" ", strip=True)

            current_paragraphs = []

            continue

        # --------------------------------------------
        # Normal paragraph
        # --------------------------------------------

        if element.name == "p":

            text = clean_text(
                element.get_text(" ", strip=True)
            )

            if text:
                current_paragraphs.append(text)

    # Save final section

    if current_title or current_paragraphs:

        section_number += 1

        sections.append({
            "section_number": section_number,
            "section_title": tokenize_text(current_title),
            "section_text": tokenize_text(
                " ".join(current_paragraphs)
            )
        })

    return sections


# ============================================================
# IMAGES
# ============================================================

def extract_images(content, base_url):
    """
    Extract article images, captions and credits.
    """

    if not content:
        return []

    images = []

    for seq, figure in enumerate(
        content.find_all(
            lambda tag:
                tag.name == "figure"
                and (
                    tag.get("type", "").lower() == "photo"
                    or tag.find("img")
                )
        ),
        start=1
    ):

        img = figure.find("img")

        if not img:
            continue

        caption_tag = figure.select_one(
            ".PhotoCMS_Caption"
        )

        author_tag = figure.select_one(
            ".PhotoCMS_Author"
        )

        original_url = (
            img.get("data-original")
            or img.get("src")
        )

        display_url = img.get("src")

        images.append({
            "image_number": seq,

            "image_url": absolute_url(
                display_url,
                base_url
            ),

            "original_image_url": absolute_url(
                original_url,
                base_url
            ),

            "alt_text": clean_text(
                img.get("alt")
            ),

            "caption": (
                clean_text(
                    caption_tag.get_text(
                        " ",
                        strip=True
                    )
                )
                if caption_tag
                else None
            ),

            "credit": (
                clean_text(
                    author_tag.get_text(
                        " ",
                        strip=True
                    )
                )
                if author_tag
                else None
            ),

            "width": img.get("w") or img.get("width"),
            "height": img.get("h") or img.get("height"),

            "photo_id": (
                img.get("photoid")
                or img.get("id")
            )
        })

    return images


# ============================================================
# VIDEOS
# ============================================================

def extract_videos(content, base_url):
    """
    Extract embedded CMS videos.
    """

    if not content:
        return []

    videos = []

    video_elements = content.find_all(
        attrs={"type": "VideoStream"}
    )

    for seq, video in enumerate(
        video_elements,
        start=1
    ):

        caption = video.select_one(
            ".VideoCMS_Caption"
        )

        videos.append({
            "video_number": seq,

            "video_id": (
                video.get("videoid")
                or video.get("data-info")
            ),

            "video_url": absolute_url(
                video.get("data-vid"),
                base_url
            ),

            "thumbnail_url": absolute_url(
                video.get("data-thumb"),
                base_url
            ),

            "caption": (
                clean_text(
                    caption.get_text(
                        " ",
                        strip=True
                    )
                )
                if caption
                else None
            )
        })

    return videos


# ============================================================
# TAGS
# ============================================================

def extract_tags(soup):
    """
    Extract tags displayed at the bottom of the article.
    """

    tags = []

    for tag in soup.select(
        '.detail-tab[data-role="tags"] a.item'
    ):

        text = clean_text(
            tag.get_text(" ", strip=True)
        )

        if text:
            tags.append(text)

    # Remove duplicate tags while preserving order
    return list(dict.fromkeys(tags))


# ============================================================
# RELATED ARTICLES
# ============================================================

def extract_related_articles(soup, base_url):
    """
    Extract articles inside the 'Tin liên quan' block.
    """

    related = []

    container = soup.select_one(
        "#box-detail-related"
    )

    if not container:
        return related

    seen = set()

    links = container.select(
        "a.box-category-link-title"
    )

    for link in links:

        title = clean_text(
            link.get_text(" ", strip=True)
        )

        href = absolute_url(
            link.get("href"),
            base_url
        )

        if not href or href in seen:
            continue

        seen.add(href)

        related.append({
            "related_article_id":
                extract_article_id(href),

            "related_article_title":
                title,

            "related_article_url":
                href
        })

    return related


# ============================================================
# AUTHOR
# ============================================================

def extract_author(json_article, soup):

    author = json_article.get("author")

    if isinstance(author, dict):
        name = clean_text(author.get("name"))

        if name:
            return name

    elif isinstance(author, list):

        names = []

        for person in author:

            if isinstance(person, dict):
                name = clean_text(
                    person.get("name")
                )

                if name:
                    names.append(name)

        if names:
            return "; ".join(names)

    # HTML fallback

    tag = soup.select_one(
        '[data-role="author"] .name'
    )

    if tag:
        return clean_text(
            tag.get_text(" ", strip=True)
        )

    return get_meta(
        soup,
        prop="article:author"
    )


# ============================================================
# CATEGORY
# ============================================================

def extract_category(soup):

    tag = soup.select_one(
        '[data-role="cate-name-parent"]'
    )

    if tag:
        return clean_text(
            tag.get_text(" ", strip=True)
        )

    return get_meta(
        soup,
        prop="mrf:sections"
    )


def extract_subcategory(soup):

    tag = soup.select_one(
        '[data-role="cate-name"]'
    )

    if tag:
        return clean_text(
            tag.get_text(" ", strip=True)
        )

    return get_meta(
        soup,
        prop="article:section"
    )


def is_video_category(category):
    """Return whether an article category identifies video content."""

    category = clean_text(category)

    return bool(
        category
        and category.casefold() == "video"
    )


# ============================================================
# MAIN PARSER
# ============================================================

def parse_article(soup):

    # --------------------------------------------
    # JSON-LD
    # --------------------------------------------

    json_ld = extract_json_ld(soup)

    json_article = find_news_article_json_ld(
        json_ld
    )

    # --------------------------------------------
    # URL
    # --------------------------------------------

    canonical = soup.find(
        "link",
        rel="canonical"
    )

    canonical_url = (
        canonical.get("href")
        if canonical
        else None
    )

    canonical_url = (
        canonical_url
        or get_meta(soup, prop="og:url")
    )

    domain = (
        urlparse(canonical_url).netloc
        if canonical_url
        else None
    )

    # --------------------------------------------
    # Title
    # --------------------------------------------

    title_tag = soup.select_one(
        '[data-role="title"]'
    )

    title = tokenize_text(
        clean_text(
            title_tag.get_text(" ", strip=True)
        )
        if title_tag
        else None
    )

    title = (
        title
        or tokenize_text(json_article.get("headline"))
        or tokenize_text(get_meta(soup, prop="og:title"))
    )

    # --------------------------------------------
    # Sapo
    # --------------------------------------------

    sapo_tag = soup.select_one(
        '[data-role="sapo"]'
    )

    sapo = tokenize_text(
        clean_text(
            sapo_tag.get_text(" ", strip=True)
        )
        if sapo_tag
        else None
    )

    # --------------------------------------------
    # Main content
    # --------------------------------------------

    content = get_content_container(soup)

    paragraphs = extract_paragraphs(
        content
    )

    article_text = remove_stopwords(
        tokenize_text(
            "\n\n".join(paragraphs)
        )
    )

    # --------------------------------------------
    # Sections
    # --------------------------------------------

    sections = extract_sections(
        content
    )

    # --------------------------------------------
    # Publisher
    # --------------------------------------------

    publisher = json_article.get(
        "publisher"
    )

    if isinstance(publisher, dict):
        publisher = clean_text(
            publisher.get("name")
        )

    else:
        publisher = None

    publisher = (
        publisher
        or get_meta(
            soup,
            prop="og:site_name"
        )
    )

    # --------------------------------------------
    # Metadata
    # --------------------------------------------

    description = (
        tokenize_text(json_article.get("description"))
        or tokenize_text(get_meta(
            soup,
            name="description"
        ))
    )

    published_at = (
        clean_text(
            json_article.get("datePublished")
        )
        or get_meta(
            soup,
            prop="article:published_time"
        )
    )

    modified_at = clean_text(
        json_article.get("dateModified")
    )

    if not modified_at:

        modified_meta = soup.find(
            "meta",
            attrs={
                "itemprop": "dateModified"
            }
        )

        if modified_meta:
            modified_at = clean_text(
                modified_meta.get("content")
            )

    # --------------------------------------------
    # Keywords
    # --------------------------------------------

    keywords = json_article.get(
        "keywords"
    )

    if isinstance(keywords, str):

        source_keywords = tokenize_values(
            keywords.split(",")
        )

    elif isinstance(keywords, list):

        source_keywords = tokenize_values(keywords)

    else:

        keyword_meta = get_meta(
            soup,
            name="keywords"
        )

        source_keywords = (
            tokenize_values(keyword_meta.split(","))
            if keyword_meta
            else []
        )

    source_tags = tokenize_values(
        extract_tags(soup)
    )

    # --------------------------------------------
    # Word count
    # --------------------------------------------

    word_count = json_article.get(
        "wordCount"
    )

    if word_count is None and article_text:
        word_count = len(
            article_text.split()
        )

    # --------------------------------------------
    # Article record
    # --------------------------------------------

    article = {

        "article_id":
            extract_article_id(canonical_url),

        "url":
            canonical_url,

        "canonical_url":
            canonical_url,

        "domain":
            domain,

        "publisher":
            tokenize_text(publisher),

        "language":
            soup.html.get("lang")
            if soup.html
            else None,

        "title":
            title,

        "description":
            description,

        "sapo":
            sapo,

        "author":
            tokenize_text(extract_author(
                json_article,
                soup
            )),

        "published_at":
            published_at,

        "modified_at":
            modified_at,

        "category":
            tokenize_text(extract_category(soup)),

        "subcategory":
            tokenize_text(extract_subcategory(soup)),

        "source_keywords":
            source_keywords,

        "source_tags":
            source_tags,

        "word_count":
            word_count,

        "section_count":
            len(sections),

        "article_text":
            article_text,

        "content_hash":
            hash_text(article_text)
    }

    # --------------------------------------------
    # Other tables
    # --------------------------------------------

    images = extract_images(
        content,
        canonical_url
    )

    videos = extract_videos(
        content,
        canonical_url
    )

    related_articles = extract_related_articles(
        soup,
        canonical_url
    )

    return {
        "article": article,
        "sections": sections,
        "images": images,
        "videos": videos,
        "related_articles": related_articles,
        "json_ld": json_ld
    }

def parse(html_soup):

    # ============================================================
    # CONFIGURATION
    # ============================================================

    # Optional output files
    ARTICLE_CSV = "article.csv"
    SECTIONS_CSV = "article_sections.csv"
    IMAGES_CSV = "article_images.csv"
    VIDEOS_CSV = "article_videos.csv"
    RELATED_CSV = "related_articles.csv"

    # ============================================================
    # RUN PARSER
    # ============================================================

    result = parse_article(
        html_soup
    )

    article = result["article"]

    if is_video_category(article.get("category")):
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            []
        )


    # ============================================================
    # PRINT SUMMARY
    # ============================================================

    print("=" * 70)
    print("ARTICLE")
    print("=" * 70)

    print("ID:          ", article["article_id"])
    print("Title:       ", article["title"])
    print("Author:      ", article["author"])
    print("Publisher:   ", article["publisher"])
    print("Published:   ", article["published_at"])
    print("Modified:    ", article["modified_at"])
    print("Category:    ", article["category"])
    print("Subcategory: ", article["subcategory"])
    print("Word count:  ", article["word_count"])
    print("URL:         ", article["url"])

    print()
    print("Keywords:")
    print(article["source_keywords"])

    print()
    print("Tags:")
    print(article["source_tags"])

    print()
    print("Sections:")
    for section in result["sections"]:
        print(
            section["section_number"],
            section["section_title"]
        )

    print()
    print("Images:", len(result["images"]))
    print("Videos:", len(result["videos"]))
    print(
        "Related articles:",
        len(result["related_articles"])
    )


    # ============================================================
    # CONVERT TO DATAFRAMES
    # ============================================================

    # Lists cannot be stored cleanly in CSV, so convert them to
    # pipe-delimited strings for the flat article table.

    article_for_csv = article.copy()

    article_for_csv["source_keywords"] = " | ".join(
        article_for_csv["source_keywords"]
    )

    article_for_csv["source_tags"] = " | ".join(
        article_for_csv["source_tags"]
    )


    article_df = pd.DataFrame(
        [article_for_csv]
    )

    sections_df = pd.DataFrame(
        result["sections"]
    )

    images_df = pd.DataFrame(
        result["images"]
    )

    videos_df = pd.DataFrame(
        result["videos"]
    )

    related_df = pd.DataFrame(
        result["related_articles"]
    )


    # Add article_id to child tables

    for df in [
        sections_df,
        images_df,
        videos_df,
        related_df
    ]:
        if not df.empty:
            df.insert(
                0,
                "article_id",
                article["article_id"]
            )


    return article_df, sections_df, images_df, videos_df, related_df, result["json_ld"]