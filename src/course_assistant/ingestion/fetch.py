### potrebujem si otvorit subor s urls pre predmetove listy
### potrebujem fetchnut ten predmetovy list z webu
### potrebujem parsovat predmetovy list a vytiahnut z neho data o kurzoch a vytvorit z nich Course objekty

from pathlib import Path
from time import time
import requests

def load_urls(path: str | Path) -> list[str]:
    urls = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                line = (line.split(",")[1]).strip()
                urls.append(line)
    return urls


def fetch_course_page(url: str, save_html_path: str | Path) -> str:
    headers = {
        "User-Agent": "Mozilla/5.0"
    }
    response = requests.get(url, headers=headers, timeout=10)
    response.encoding = "utf-8"
    response.raise_for_status()

    if save_html_path:
        save_html_path = Path(save_html_path)
        save_html_path.mkdir(parents=True, exist_ok=True)
        course_id = url.split("/")[-1].split(".")[0]
        file_path = save_html_path / f"{course_id}.html"
        with file_path.open("w", encoding="utf-8") as file:
            file.write(response.text)

    return response.text


"""
def fetch_course_pages(urls: list[str], save_html_path: str | Path) -> list[str]:
    html_pages = []
    for url in urls:
        try:
            html = fetch_course_page(url, save_html_path)
            html_pages.append(html)
        except requests.RequestException as e:
            print(f"Error fetching {url}: {e}")

        time.sleep(0.5)

    return html_pages
"""

if __name__ == "__main__":
    fetch_urls_path = Path("system\\data\\input\\courses_url.txt")
    save_html_path = Path("system\\data\\raw\\infolists\\")

    url = load_urls(fetch_urls_path)[0]
    html_page = fetch_course_page(url, save_html_path)
    print(html_page)


