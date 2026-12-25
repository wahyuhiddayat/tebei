import argparse
import hashlib
from pathlib import Path


def fingerprint(images_dir: Path) -> str:
    """Return one line per photo with its SHA-256 checksum and name, sorted by name."""
    lines = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
        for path in sorted(images_dir.glob("*.jpg"))
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Save the checksums of all photos, or compare the photos with a saved list."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("action", choices=["save", "verify"])
    parser.add_argument("images_dir", type=Path)
    parser.add_argument("checksums", type=Path)
    args = parser.parse_args()
    found = fingerprint(args.images_dir)
    if args.action == "save":
        args.checksums.write_text(found, encoding="utf-8")
        return
    expected = args.checksums.read_text(encoding="utf-8")
    if found != expected:
        different = set(expected.splitlines()) ^ set(found.splitlines())
        raise SystemExit(f"The photos differ from the checksum list in {len(different)} lines")
    print(f"All {len(expected.splitlines())} photos match")


if __name__ == "__main__":
    main()
