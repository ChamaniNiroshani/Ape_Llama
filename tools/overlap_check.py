import json
import argparse

def load_dataset(path):
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    row = json.loads(line)
                    if "question" in row:
                        questions.append(row["question"].strip())
                except json.JSONDecodeError:
                    pass
    return questions

def main():
    parser = argparse.ArgumentParser(description="Check question overlap between dev set and public training set")
    parser.add_argument("--dev", required=True, help="Path to dev.jsonl")
    parser.add_argument("--public", required=True, help="Path to public dataset JSONL file")
    args = parser.parse_args()

    dev_questions = set(load_dataset(args.dev))
    public_questions = set(load_dataset(args.public))

    print(f"Loaded {len(dev_questions)} unique questions from Dev set")
    print(f"Loaded {len(public_questions)} unique questions from Public set")

    overlap = dev_questions.intersection(public_questions)
    
    print(f"\nFound {len(overlap)} exact question matches between dev and public sets.")
    
    if overlap:
        print("\nOverlapping questions:")
        for i, q in enumerate(list(overlap)[:5]):
            print(f"{i+1}. {q}")
        if len(overlap) > 5:
            print(f"... and {len(overlap) - 5} more.")

if __name__ == "__main__":
    main()
