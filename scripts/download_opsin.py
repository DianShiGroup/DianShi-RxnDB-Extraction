"""Download the OPSIN version used by the source pipeline and verify its bytes."""

import argparse
import hashlib
from pathlib import Path
import urllib.request

URL = "https://github.com/dan2097/opsin/releases/download/2.8.0/opsin-cli-2.8.0-jar-with-dependencies.jar"
SHA256 = "d25bc08f41b8f6fcd6f35e18ab83f3b8d9218cdb003d55c5f74aaefe2e0c68ab"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "tools" / URL.rsplit("/", 1)[1])
    args = parser.parse_args()
    if args.output.exists():
        data = args.output.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("OPSIN checksum mismatch; destination has not been overwritten.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"Verified OPSIN 2.8.0: {args.output}")


if __name__ == "__main__":
    main()
