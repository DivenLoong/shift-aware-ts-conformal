"""Stage 1: Download and verify raw public datasets (UCI Beijing Air-Quality & ETTh1)."""

from __future__ import annotations

import json

from ts_conformal.data.download import download_all


def main() -> None:
    manifest = download_all()
    print("[01_download_data] Verified datasets:")
    print(json.dumps({
        "beijing_num_csv": manifest["beijing_air"]["num_files"],
        "beijing_zip_sha256": manifest["beijing_air"]["outer_zip_sha256"],
        "etth1_bytes": manifest["etth1"]["bytes"],
        "etth1_sha256": manifest["etth1"]["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
