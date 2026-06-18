import argparse
import csv
import re
from pathlib import Path

PROCESSED_DIR = Path("data/processed")


PARTS_OF_SPEECH = {
    "adj": "adjective",
    "adv": "adverb",
    "conj": "conjunction",
    "interj": "interjection",
    "n": "noun",
    "prep": "preposition",
    "pron": "pronoun",
    "v": "verb",
}


def part_of_speech_name(raw_part_of_speech: str) -> str:
    part_key = raw_part_of_speech.strip().rstrip(".").lower()
    if part_key in {"intr. v", "intrans. verb", "intransitive verb", "tr. v", "tr. verb", "transitive verb"}:
        return "verb"
    return PARTS_OF_SPEECH.get(part_key, part_key)


def format_definition(definition: str) -> str:
    # Definitions usually start with a marker like "(v.)"; make it speakable.
    match = re.match(r"^\(([^)]+)\)\s*(.+)$", definition)
    if not match:
        return normalize_part_of_speech_markers(definition)

    raw_part_of_speech, meaning = match.groups()
    part_of_speech = part_of_speech_name(raw_part_of_speech)
    return f"{part_of_speech}, {normalize_part_of_speech_markers(meaning.strip())}"


def normalize_part_of_speech_markers(text: str) -> str:
    def replace_match(match: re.Match[str]) -> str:
        marker = f"{part_of_speech_name(match.group(1))}, "
        prefix = text[: match.start()].rstrip()
        if not prefix:
            return marker
        if prefix.endswith(";"):
            return f" {marker}"
        return f"; {marker}"

    # Convert repeated markers inside multi-definition entries.
    text = re.sub(r"\s*\(([^)]+)\)\s*", replace_match, text)
    # Repair already-expanded markers so they consistently read "noun, ...".
    return re.sub(
        r"(^|;\s+)(noun|verb|adjective|adverb|conjunction|interjection|preposition|pronoun)\s+",
        r"\1\2, ",
        text,
    )


def parse_vocab_row(line: str, row_number: int) -> tuple[str, str] | None:
    line = line.strip()
    if not line:
        return None

    # Normal rows are two quoted fields: "word","definition".
    match = re.match(r'^"([^"]+)","(.*)"$', line)
    if match:
        return match.group(1).strip(), match.group(2).strip()

    # Some GRE rows are missing a closing quote; recover the word and definition.
    match = re.match(r'^"([^"]+)","(.*)$', line)
    if match:
        return match.group(1).strip(), match.group(2).strip().rstrip('"')

    # Broken continuation lines sometimes still contain "word: definition".
    match = re.match(r'^([^:,"]+):\s*(.*?)"?$', line)
    if match:
        return match.group(1).strip(), match.group(2).strip()

    if "," in line and '"' not in line:
        word, definition = line.split(",", 1)
        return word.strip(), definition.strip()

    row = next(csv.reader([line]))
    if len(row) < 2:
        return None
    return row[0].strip(), row[1].strip()


def punctuate_entry(entry: str) -> str:
    # Ensure every generated entry ends with exactly one period for TTS pauses.
    return f"{entry.rstrip(' .!?')}."


def convert_csv_to_text(input_path: Path, output_path: Path) -> None:
    if not input_path.is_file():
        raise SystemExit(f"CSV file not found: {input_path}")

    lines: list[str] = []
    with input_path.open(encoding="utf-8-sig") as csv_file:
        for row_number, line in enumerate(csv_file, start=1):
            # Parse one physical line at a time so malformed CSV rows do not swallow later words.
            parsed = parse_vocab_row(line, row_number)
            if parsed is None:
                continue

            word, definition = parsed
            if not word or not definition:
                continue

            entry = f"{word}: {format_definition(definition)}"
            lines.append(punctuate_entry(entry))

    if not lines:
        raise SystemExit(f"No vocabulary entries found in {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert GRE vocabulary CSV to text.")
    parser.add_argument("input", help="Input CSV file.")
    parser.add_argument(
        "output",
        nargs="?",
        help="Output TXT file. Defaults to data/processed/<input-name>.txt.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else PROCESSED_DIR / f"{input_path.stem}.txt"
    convert_csv_to_text(input_path, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
