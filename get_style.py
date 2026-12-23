"""Fetch only the pinned JMLR style when explicitly invoked."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
from build import STYLE_SHA, STYLE_URL, verify_style


def main():
    here = Path(__file__).resolve().parent
    target = here / "jmlr2e.sty"
    if not target.exists():
        with urlopen(STYLE_URL, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != STYLE_SHA:
            raise SystemExit("Unexpected style digest. No file written.")
        with target.open("xb") as stream:
            stream.write(raw)
    verify_style(here)
    print("Verified jmlr2e.sty", STYLE_SHA)


if __name__ == "__main__":
    main()
