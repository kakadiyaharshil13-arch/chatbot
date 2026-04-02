import json

INPUT_FILE = "data.json"
OUTPUT_FILE = "urls.txt"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

urls = []

# Case 1: List of objects
if isinstance(data, list):
    for item in data:
        if isinstance(item, dict) and "url" in item:
            urls.append(item["url"])

# Case 2: Nested structure
elif isinstance(data, dict):
    for value in data.values():
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and "url" in item:
                    urls.append(item["url"])

# Remove duplicates & empty values
urls = list(dict.fromkeys(u.strip() for u in urls if u))

# Save to urls.txt
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for url in urls:
        f.write(url + "\n")

print(f"✅ Extracted {len(urls)} URLs and saved to {OUTPUT_FILE}")
