import argparse
import csv
import json
from pathlib import Path


def is_number(value: str) -> bool:
    if value is None:
        return False

    text = value.strip()
    if text == "":
        return False

    try:
        float(text)
        return True
    except ValueError:
        return False


def detect_categorical_columns(rows, fieldnames):
    categorical_columns = []

    for column in fieldnames:
        values = [row[column] for row in rows if row[column] is not None and row[column].strip() != ""]
        if values and not all(is_number(value) for value in values):
            categorical_columns.append(column)

    return categorical_columns


def build_mappings(rows, categorical_columns):
    mappings = {}

    for column in categorical_columns:
        unique_values = sorted({row[column].strip() for row in rows if row[column] is not None and row[column].strip() != ""})
        mappings[column] = {value: index for index, value in enumerate(unique_values)}

    return mappings


def encode_rows(rows, mappings):
    encoded_rows = []

    for row in rows:
        encoded_row = row.copy()
        for column, mapping in mappings.items():
            value = encoded_row[column].strip()
            if value != "":
                encoded_row[column] = mapping[value]
        encoded_rows.append(encoded_row)

    return encoded_rows


def main():
    parser = argparse.ArgumentParser(
        description="Encode all non-numeric CSV columns as integer indices and save the mappings."
    )
    parser.add_argument("input_csv", help="Path to the source CSV file")
    parser.add_argument(
        "--output-csv",
        help="Path to the encoded CSV file (default: <input_name>_encoded.csv)",
    )
    parser.add_argument(
        "--mapping-json",
        help="Path to the JSON mapping file (default: <input_name>_mappings.json)",
    )
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_csv = Path(args.output_csv) if args.output_csv else input_path.with_name(f"{input_path.stem}_encoded.csv")
    mapping_json = Path(args.mapping_json) if args.mapping_json else input_path.with_name(f"{input_path.stem}_mappings.json")

    with input_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("The CSV file does not contain a header row.")
        rows = list(reader)

    categorical_columns = detect_categorical_columns(rows, fieldnames)
    mappings = build_mappings(rows, categorical_columns)
    encoded_rows = encode_rows(rows, mappings)

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(encoded_rows)

    with mapping_json.open("w", encoding="utf-8") as json_file:
        json.dump(mappings, json_file, indent=2, ensure_ascii=True)

    print(f"Encoded CSV written to: {output_csv}")
    print(f"Mappings written to: {mapping_json}")
    if categorical_columns:
        print("Encoded columns:")
        for column in categorical_columns:
            print(f"  - {column}: {len(mappings[column])} categories")
    else:
        print("No non-numeric columns were found.")


if __name__ == "__main__":
    main()
