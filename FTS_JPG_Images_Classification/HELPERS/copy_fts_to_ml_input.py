
import argparse
import shutil
from pathlib import Path


def get_unique_filename(output_dir: Path, filename: str) -> str:
    """
    Generate a unique filename in output_dir.

    If filename already exists, append the lowest available integer
    before the file extension.

    Example:
        image.fts -> image_1.fts
        image_1.fts -> image_2.fts

    Parameters
    ----------
    output_dir : Path
        Destination directory.
    filename : str
        Original filename.

    Returns
    -------
    str
        Unique filename.
    """
    original_path = Path(filename)

    if not (output_dir / filename).exists():
        return filename

    name = original_path.stem
    extension = original_path.suffix

    i = 1
    while True:
        new_filename = f"{name}_{i}{extension}"

        if not (output_dir / new_filename).exists():
            return new_filename

        i += 1


def main(output_dir: str, input_dir: str = ".",
         extensions: str = "fts|fits"):
    """
    Recursively copy files with specified extensions into output_dir.

    Duplicate filenames are automatically renamed.

    Parameters
    ----------
    output_dir : str
        Mandatory destination directory.
    input_dir : str
        Source directory (default: current working directory).
    extensions : str
        File extensions separated by '|'.
        Example: "fts|fits".
    """

    input_path = Path(input_dir).resolve()
    output_path = Path(output_dir).resolve()

    # Validate input directory
    if not input_path.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {input_path}"
        )

    # Create output directory if necessary
    output_path.mkdir(parents=True, exist_ok=True)

    # Normalize extensions
    allowed_extensions = {
        f".{ext.strip().lower().lstrip('.')}"
        for ext in extensions.split("|")
        if ext.strip()
    }

    if not allowed_extensions:
        raise ValueError("No valid file extensions specified.")

    copied_count = 0

    # Recursively find matching files
    for source_file in input_path.rglob("*"):

        if not source_file.is_file():
            continue

        if source_file.suffix.lower() not in allowed_extensions:
            continue

        # Determine destination filename
        destination_filename = get_unique_filename(
            output_path, source_file.name
        )

        destination_file = output_path / destination_filename

        # Copy file
        shutil.copy2(source_file, destination_file)

        copied_count += 1

        print(
            f"Copied: {source_file} -> {destination_file}"
        )

    print("\nCopy operation completed.")
    print(f"Input directory : {input_path}")
    print(f"Output directory: {output_path}")
    print(f"Extensions      : {', '.join(sorted(allowed_extensions))}")
    print(f"Files copied    : {copied_count}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Recursively copy FTS/FITS files into a single "
            "output directory, avoiding filename collisions."
        )
    )

    parser.add_argument(
        "-o", "--output-dir",
        required=True,
        help="Path to the output directory."
    )

    parser.add_argument(
        "-i", "--input-dir",
        default=".",
        help="Relative or absolute path to the input directory "
             "(default: current working directory)."
    )

    parser.add_argument(
        "-e", "--extensions",
        default="fts|fits",
        help="File extensions separated by '|'. "
             "Default: fts|fits."
    )

    args = parser.parse_args()

    main(
        output_dir=args.output_dir,
        input_dir=args.input_dir,
        extensions=args.extensions
    )
