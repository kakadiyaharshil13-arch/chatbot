import time
import json
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup


# =========================
# Selenium Setup
# =========================
def setup_driver():
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--no-sandbox")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options
    )
    return driver


# =========================
# Scrape Single Page
# =========================
def scrape_page(driver, url):
    driver.get(url)
    time.sleep(4)  # wait for JS rendering

    soup = BeautifulSoup(driver.page_source, "lxml")

    title = None
    h1 = soup.find("h1")
    if h1:
        title = h1.get_text(strip=True)
    elif soup.title:
        title = soup.title.get_text(strip=True)

    text = soup.get_text(separator=" ", strip=True)

    return {
        "url": url,
        "title": title,
        "text": text
    }


# =========================
# Main Runner
# =========================
def main():
    driver = setup_driver()

    with open("work.txt", "r") as f:
        urls = [line.strip() for line in f if line.strip()]

    results = []

    for i, url in enumerate(urls, 1):
        print(f"Scraping {i}/{len(urls)}")
        try:
            results.append(scrape_page(driver, url))
        except Exception as e:
            print(f"Failed: {url} | {e}")

    driver.quit()

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("✅ Done. Saved to data.json")

if __name__ == "__main__":
    main()


