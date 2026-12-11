import requests
from bs4 import BeautifulSoup
import re
import csv

url = "https://quotes.toscrape.com/"

all_data = []

while(url):
    response = requests.get(url, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text,"html.parser")

    quotes = soup.find_all("div",class_="quote")

    print("Total Quotes: ", len(quotes))

    print("=========================")
    for quote in quotes:
        dic = {}
        quote_text = quote.find("span",class_="text").get_text()
        quote_text = re.sub(r"\s+"," ",quote_text).strip()
        
        dic["quote"] = quote_text

        author = quote.find("small",class_="author").get_text()
        author = re.sub(r"\s+"," ",author).strip()
        
        dic["author"] = author

        tag_elements = quote.find_all("a",class_="tag")
        
        tags = []

        for tag in tag_elements:
        	tag_text = tag.get_text()
        	tag_text = re.sub(r"\s+"," ",tag_text).strip()
        	tags.append(tag_text)
	
        dic["tags"] = tags
        
        print("\nQuote:  ",quote_text)
        print("Author:  ", author)
        print("Tags:  ", tags)
        print("\n\n\n")
    
        all_data.append(dic)
    next_btn = soup.find("li", class_="next")
    if next_btn:
        next_link = requests.compat.urljoin(url, (next_btn.find("a"))["href"])
        url = next_link
        print("Next URL: ", next_link)
    else:
	    print("No More Pages!")
	    url = None
print("\n\nTotal Records Collected:", len(all_data))
if all_data:
    print("\nFirst Record:", all_data[0])
    print("\nLast Record:", all_data[-1])
else:
    print("No records collected!")

	    
with open("scraped_data.csv", "w", newline = "",encoding= "utf-8") as file:
	
	writer = csv.DictWriter(file,
	          fieldnames=["quote","author","tags"])
	writer.writeheader()
	writer.writerows(all_data)

print("\n\nCSV Created Successfully!")