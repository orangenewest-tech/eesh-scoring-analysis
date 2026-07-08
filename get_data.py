import os
import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import random

subjects = {
    1: "history",
    2: "physics",
    3: "chemistry",
    4: "geography",
    5: "english",
    6: "biology",
    7: "math",
    8: "mongolian",
    9: "russian",
    10: "society"
}

year = 2026
max_area = 23

headers = {"User-Agent": "Mozilla/5.0"}

os.makedirs("data", exist_ok=True)

for subject_num in range(1, 11):
    combined_rows = []
    combined_headers = None

    print(f"\nStarting subject {subject_num}: {subjects[subject_num]}")

    for area_num in range(1, max_area + 1):
        url = f"http://list.eec.mn/{year}/{area_num}/{subject_num}.html"
        try:
            response = requests.get(url, headers=headers, timeout=10)
            response.encoding = 'utf-8'

            if response.status_code != 200:
                print(f"Skipping area {area_num} (HTTP {response.status_code})")
                continue

            soup = BeautifulSoup(response.text, 'html.parser')
            table = soup.find('table', class_='tbl')

            if not table:
                print(f"No table found for area {area_num}, subject {subject_num}")
                continue

            thead = table.find('thead')
            if not thead:
                print(f"No thead found for area {area_num}, subject {subject_num}")
                continue

            headers_row = [td.get_text(strip=True) for td in thead.find_all('td')]
            if combined_headers is None:
                combined_headers = headers_row

            tbody = table.find('tbody')
            if tbody:
                data_rows = tbody.find_all('tr')
            else:
                data_rows = table.find_all('tr')[1:]  # no tbody, skip header row

            for tr in data_rows:
                row = [td.get_text(strip=True) for td in tr.find_all('td')]
                if row:
                    combined_rows.append([str(area_num)] + row)

            print(f"Fetched area {area_num} with {len(data_rows)} rows")

            time.sleep(random.uniform(1.5, 3.5))  # don't hammer the portal

        except Exception as e:
            print(f"Error fetching area {area_num}, subject {subject_num}: {e}")
            continue

    if combined_rows:
        headers_with_area = ["Area"] + combined_headers
        df = pd.DataFrame(combined_rows, columns=headers_with_area)
        filename = os.path.join("data", f"eec_{year}_{subjects[subject_num]}_areas_1_to_{max_area}.csv")
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"Saved combined data for subject {subject_num} to {filename}")
    else:
        print(f"No data found for subject {subject_num}, skipping CSV")

# list.eec.mn only serves the current cycle, so this can't fetch 2025 or earlier.
# The 2025 data came from the kaggle dataset instead (see README).