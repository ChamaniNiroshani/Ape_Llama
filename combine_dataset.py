import json
from pathlib import Path

DOWNLOADS = Path.home() / "Downloads"
OUTPUT = Path("data/dev_train.jsonl")

json_files = sorted(DOWNLOADS.glob("*.json"))
records = []

for path in json_files:
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path.name} is not a JSON array")
    records.extend(data)
    print(f"{path.name} -> {len(data)} records")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8", newline="\n") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        f.write("\n")

print(f"\nTotal records: {len(records)}")
print(f"Output: {OUTPUT}")
print("Encoding: UTF-8 without BOM")
