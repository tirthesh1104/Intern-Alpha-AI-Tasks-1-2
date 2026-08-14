"""
Optional Cornell Movie-Dialogs Corpus downloader.

The official Cornell page listed in the internship task is:
https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html

This script downloads the dataset ZIP when the downloadable archive URL is
available. Because public archive URLs can change, the script also prints
instructions if the URL is unavailable.

After downloading the corpus manually, extract it and use the conversation
files to expand data/conversations.json.
"""

from pathlib import Path
from urllib.request import urlretrieve

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "data"
OUT_DIR.mkdir(exist_ok=True)

# Common archive URL historically used for the Cornell Movie-Dialogs Corpus.
DATA_URL = "https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip"
OUTPUT = OUT_DIR / "cornell_movie_dialogs_corpus.zip"

def main():
    print("Downloading Cornell Movie-Dialogs Corpus...")
    print("Source page:")
    print("https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html")

    try:
        urlretrieve(DATA_URL, OUTPUT)
        print(f"Downloaded to: {OUTPUT}")
        print("Extract the ZIP and use its conversation data to expand")
        print("data/conversations.json if required by the internship.")
    except Exception as exc:
        print("\nAutomatic download failed:", exc)
        print("\nManual steps:")
        print("1. Open the official Cornell corpus page.")
        print("2. Download the Movie-Dialogs Corpus.")
        print("3. Extract it.")
        print("4. Convert useful conversations into data/conversations.json.")
        print("5. Run python train.py")

if __name__ == "__main__":
    main()
