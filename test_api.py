#!/usr/bin/env python3
import requests
import json

# Test API call with the correct author ID
author_id = "2151757"  # Yunlong Guo
url = f"https://api.semanticscholar.org/graph/v1/author/{author_id}?fields=name,affiliations,papers.title,papers.year,papers.citationCount"

print(f"Testing API call for author ID: {author_id}")
print(f"URL: {url}")

try:
    response = requests.get(url, timeout=30)
    print(f"Status Code: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"Success! Author name: {data.get('name')}")
        print(f"Paper count: {len(data.get('papers', []))}")
        if data.get('papers'):
            print(f"First paper title: {data['papers'][0].get('title')}")
    else:
        print(f"Error: {response.text}")
except Exception as e:
    print(f"Exception: {e}")