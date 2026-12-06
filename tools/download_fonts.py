"""Download the open-licensed fonts used by the synthetic data generators.

Fonts come from the Google Fonts repository (SIL Open Font License or Apache 2.0). Each family's
license is saved next to its font files. Usage::

    python tools/download_fonts.py            # all groups into fonts/
    python tools/download_fonts.py receipt    # one group
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path
from urllib.parse import quote

BASE = "https://raw.githubusercontent.com/google/fonts/main"
FONTS = {
    "handwriting": [
        ("ofl/caveat", "Caveat[wght].ttf"), ("ofl/dancingscript", "DancingScript[wght].ttf"),
        ("ofl/indieflower", "IndieFlower-Regular.ttf"), ("ofl/kalam", "Kalam-Regular.ttf"),
        ("ofl/kalam", "Kalam-Light.ttf"), ("ofl/patrickhand", "PatrickHand-Regular.ttf"),
        ("ofl/shadowsintolight", "ShadowsIntoLight.ttf"), ("ofl/nothingyoucoulddo", "NothingYouCouldDo.ttf"),
        ("ofl/reeniebeanie", "ReenieBeanie.ttf"), ("ofl/gochihand", "GochiHand-Regular.ttf"),
        ("ofl/cedarvillecursive", "Cedarville-Cursive.ttf"), ("ofl/zeyada", "Zeyada.ttf"),
        ("ofl/annieuseyourtelescope", "AnnieUseYourTelescope-Regular.ttf"),
        ("ofl/dawningofanewday", "DawningofaNewDay.ttf"), ("ofl/labelleaurore", "LaBelleAurore.ttf"),
        ("ofl/marckscript", "MarckScript-Regular.ttf"), ("ofl/kristi", "Kristi-Regular.ttf"),
        ("apache/homemadeapple", "HomemadeApple-Regular.ttf"),
    ],
    "print": [
        ("ofl/lora", "Lora[wght].ttf"), ("ofl/crimsontext", "CrimsonText-Regular.ttf"),
        ("ofl/ptserif", "PT_Serif-Web-Regular.ttf"), ("ofl/opensans", "OpenSans[wdth,wght].ttf"),
        ("ofl/lato", "Lato-Regular.ttf"), ("ofl/sourceserif4", "SourceSerif4[opsz,wght].ttf"),
    ],
    "receipt": [
        ("ofl/courierprime", "CourierPrime-Regular.ttf"), ("ofl/courierprime", "CourierPrime-Bold.ttf"),
        ("ofl/spacemono", "SpaceMono-Regular.ttf"), ("ofl/ibmplexmono", "IBMPlexMono-Regular.ttf"),
        ("ofl/ibmplexmono", "IBMPlexMono-Medium.ttf"), ("ofl/inconsolata", "Inconsolata[wdth,wght].ttf"),
        ("ofl/vt323", "VT323-Regular.ttf"), ("ofl/sharetechmono", "ShareTechMono-Regular.ttf"),
        ("ofl/ptmono", "PTM55FT.ttf"), ("ofl/cutivemono", "CutiveMono-Regular.ttf"),
        ("apache/specialelite", "SpecialElite-Regular.ttf"),
    ],
}


def fetch(url: str, path: Path) -> None:
    if path.exists():
        return
    with urllib.request.urlopen(url, timeout=60) as response:
        path.write_bytes(response.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="*", help=f"Font groups among {', '.join(FONTS)} (default: all).")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "fonts")
    args = parser.parse_args()
    unknown = set(args.groups) - set(FONTS)
    if unknown:
        parser.error(f"unknown group(s): {', '.join(sorted(unknown))}")
    for group in args.groups or FONTS:
        directory = args.output / group
        (directory / "licenses").mkdir(parents=True, exist_ok=True)
        for family, filename in FONTS[group]:
            name = family.split("/")[1]
            fetch(f"{BASE}/{family}/{quote(filename)}", directory / filename)
            license_name = "OFL.txt" if family.startswith("ofl/") else "LICENSE.txt"
            fetch(f"{BASE}/{family}/{license_name}", directory / "licenses" / f"{name}-{license_name}")
        print(f"{group}: {len(FONTS[group])} fonts in {directory}")


if __name__ == "__main__":
    main()
