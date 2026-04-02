import json
import requests
from bs4 import BeautifulSoup
import time

with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

urls = [item["url"] for item in data if "url" in item]

scraped_data = []

headers = {
    "User-Agent": "Mozilla/5.0 (compatible; WebScraper/1.0)"
}

for url in urls:
    try:
        print(f"Scraping: {url}")

        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Extract title
        title = soup.title.text.strip() if soup.title else None

        # Extract visible text (cleaned)
        text = " ".join(
            soup.stripped_strings
        )

        scraped_data.append({
            "url": url,
            "title": title,
            "text": text
        })

        time.sleep(1)  # polite delay

    except Exception as e:
        scraped_data.append({
            "url": url,
            "error": str(e)
        })


with open("data2.json", "w", encoding="utf-8") as f:
    json.dump(scraped_data, f, indent=2, ensure_ascii=False)

print("Scraping complete. Data saved to data.json")
