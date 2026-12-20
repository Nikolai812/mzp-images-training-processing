
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Delete files according to k-value or c-value in their paths."
    )

    parser.add_argument(
        "-k", "--keep-only",
        type=str,
        default=None,
        help="Keep only files whose full paths contain this k-value."
    )

    parser.add_argument(
        "-c", "--clean-from",
        type=str,
        default=None,
        help="Delete files whose full paths contain this c-value."
    )

    parser.add_argument(
        "-d", "--dry-run",
        type=lambda x: x.lower() in ("true", "1", "yes"),
        nargs="?",
        const=True,
        default=False,
        help="Dry-run mode: only report files that would be deleted (default: False)."
    )

    args = parser.parse_args()

    # Validate parameters
    if args.keep_only is None and args.clean_from is None:
        print("WARNING: You must specify either -k (--keep-only) or -c (--clean-from).")
        sys.exit(1)

    if args.keep_only is not None and args.clean_from is not None:
        print("WARNING: Specify only one parameter: -k or -c, not both.")
        sys.exit(1)

    # Starting directory: current working directory
    start_dir = os.path.abspath(os.getcwd())
    
    # Full path of this script (must never be deleted)
    script_path = os.path.abspath(__file__)
    

    deleted_count = 0
    preserved_count = 0
    failed_count = 0

    print(f"Starting directory: {start_dir}")
    print(f"Dry-run mode: {args.dry_run}\n")

    # Process files recursively
    for root, dirs, files in os.walk(start_dir):

        for filename in files:
            file_path = os.path.abspath(os.path.join(root, filename))

            # Never delete this script
            if file_path == script_path:
                #preserved_count += 1
                print(f"Skipping script file (not counting it as preserved): {file_path}")
                continue

            # Match against the full file path
            should_delete = False

            if args.keep_only is not None:
                if args.keep_only not in file_path:
                    should_delete = True

            elif args.clean_from is not None:
                if args.clean_from in file_path:
                    should_delete = True

            if should_delete:
                if args.dry_run:
                    deleted_count += 1
                    print(f"Would delete: {file_path}")
                else:
                    try:
                        os.remove(file_path)
                        deleted_count += 1
                        print(f"Deleted: {file_path}")
                    except OSError as e:
                        failed_count += 1
                        print(f"ERROR deleting {file_path}: {e}")
            else:
                preserved_count += 1

    # Remove empty directories (only when not in dry-run mode)
    removed_dirs_count = 0

    if not args.dry_run:
        for root, dirs, files in os.walk(start_dir, topdown=False):

            # Never remove the starting directory itself
            if root == start_dir:
                continue

            try:
                if not os.listdir(root):
                    os.rmdir(root)
                    removed_dirs_count += 1
                    print(f"Removed empty directory: {root}")
            except OSError as e:
                print(f"ERROR removing directory {root}: {e}")

    # Print summary
    print("\nProcessing completed.")
    print(f"Starting directory:       {start_dir}")
    print(f"Dry-run mode:             {args.dry_run}")
    print(f"Files deleted:            {deleted_count}")
    print(f"Files preserved:          {preserved_count}")
    print(f"Failed file deletions:    {failed_count}")
    print(f"Empty directories removed: {removed_dirs_count}")


if __name__ == "__main__":
    main()
