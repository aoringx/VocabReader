import argparse
import random
from pathlib import Path

from csv_to_txt import parse_vocab_row

OUTPUT_PATH = Path("data/processed/combined.csv")


def normalize_word(word: str) -> str:
    return word.strip().casefold()


def clean_cell(value: str) -> str:
    return value.replace('"', "").strip()


def read_entries(input_path: Path) -> list[tuple[str, str]]:
    if not input_path.is_file():
        raise SystemExit(f"CSV file not found: {input_path}")

    entries: list[tuple[str, str]] = []
    with input_path.open(encoding="utf-8-sig") as csv_file:
        for row_number, line in enumerate(csv_file, start=1):
            # Parse one physical line at a time so malformed rows do not swallow later words.
            parsed = parse_vocab_row(line, row_number)
            if parsed is None:
                continue

            word, definition = (clean_cell(parsed[0]), clean_cell(parsed[1]))
            if word and definition:
                entries.append((word, definition))
    return entries


def combine_and_shuffle_csv_files(
    input_paths: list[Path],
    output_path: Path,
    should_shuffle: bool = True,
    seed: int | None = None,
) -> None:
    seen_words: set[str] = set()
    combined_entries: list[tuple[str, str]] = []

    for input_path in input_paths:
        for word, definition in read_entries(input_path):
            key = normalize_word(word)
            if key in seen_words:
                continue

            seen_words.add(key)
            combined_entries.append((word, definition))

    if not combined_entries:
        raise SystemExit("No vocabulary entries found.")

    if should_shuffle:
        rng = random.Random(seed)
        rng.shuffle(combined_entries)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(f"{word},{definition}" for word, definition in combined_entries) + "\n",
        encoding="utf-8",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Combine vocabulary CSV files and keep the first definition for duplicates."
    )
    parser.add_argument("inputs", nargs="+", help="Input CSV files, in priority order.")
    parser.add_argument(
        "--seed",
        type=int,
        help="Optional shuffle seed for reproducible output order. Ignored with --no-shuffle.",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Keep input order after deduplication instead of shuffling.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_paths = [Path(input_path) for input_path in args.inputs]
    output_path = OUTPUT_PATH
    combine_and_shuffle_csv_files(
        input_paths,
        output_path,
        should_shuffle=not args.no_shuffle,
        seed=args.seed,
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
