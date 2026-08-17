import urllib.request
from pathlib import Path

ARFF_URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def arff_to_csv(arff_path, csv_path):
    cols = []
    with open(arff_path, "r") as f, open(csv_path, "w") as o:
        in_data = False
        for line in f:
            line = line.rstrip("\n")
            if not in_data:
                if line.lower().startswith("@attribute"):
                    cols.append(line.split()[1])
                elif line.lower().startswith("@data"):
                    in_data = True
                    o.write(",".join(cols) + "\n")
                continue
            if not line.strip():
                continue
            o.write(line.replace("'", "") + "\n")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    arff_path = RAW_DIR / "creditcard.arff"
    csv_path = RAW_DIR / "creditcard.csv"

    print("Downloading creditcard.arff (~150 MB) ...")
    req = urllib.request.Request(ARFF_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    arff_path.write_bytes(data)
    print(f"  saved {len(data):,} bytes -> {arff_path}")

    print("Converting to CSV ...")
    arff_to_csv(arff_path, csv_path)
    print(f"  saved -> {csv_path}")


if __name__ == "__main__":
    main()
