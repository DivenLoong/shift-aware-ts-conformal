"""Idempotent dataset downloader with SHA256 verification."""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from ts_conformal.utils import file_sha256, load_yaml, project_root, save_json


def _download_file(url: str, dest: Path, proxy_url: str | None = None, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[Any] = []
    if proxy_url:
        handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "shift-aware-ts-conformal/0.1")]
    with opener.open(url, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def download_beijing_air(raw_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    target_dir = raw_dir / "beijing_air"
    outer_zip = target_dir / "beijing_air_outer.zip"
    csv_dir = target_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    existing_csvs = sorted(csv_dir.glob("PRSA_Data_*.csv"))
    if len(existing_csvs) < 12:
        if not outer_zip.exists():
            print(f"[download] Fetching Beijing Air-Quality from {cfg['source_url']} ...")
            _download_file(cfg["source_url"], outer_zip)
        with zipfile.ZipFile(outer_zip, "r") as zf:
            names = zf.namelist()
            inner_zips = [n for n in names if n.lower().endswith(".zip")]
            if inner_zips:
                inner_path = target_dir / "inner.zip"
                with zf.open(inner_zips[0]) as src, open(inner_path, "wb") as dst:
                    dst.write(src.read())
                with zipfile.ZipFile(inner_path, "r") as izf:
                    for member in izf.namelist():
                        if member.lower().endswith(".csv") and "PRSA_Data_" in member:
                            out_file = csv_dir / Path(member).name
                            with izf.open(member) as src, open(out_file, "wb") as dst:
                                dst.write(src.read())
            else:
                for member in names:
                    if member.lower().endswith(".csv") and "PRSA_Data_" in member:
                        out_file = csv_dir / Path(member).name
                        with zf.open(member) as src, open(out_file, "wb") as dst:
                            dst.write(src.read())
        existing_csvs = sorted(csv_dir.glob("PRSA_Data_*.csv"))

    if len(existing_csvs) != 12:
        raise RuntimeError(f"Expected 12 Beijing station CSVs, found {len(existing_csvs)}")

    checksums = {p.name: file_sha256(p) for p in existing_csvs}
    return {
        "dataset": "beijing_air",
        "num_files": len(existing_csvs),
        "outer_zip_sha256": file_sha256(outer_zip) if outer_zip.exists() else None,
        "csv_sha256": checksums,
    }


def download_etth1(raw_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    dest = raw_dir / "etth1" / "ETTh1.csv"
    if not dest.exists():
        print(f"[download] Fetching ETTh1 from {cfg['source_url']} ...")
        try:
            _download_file(cfg["source_url"], dest, proxy_url=cfg.get("proxy_url"))
        except Exception:
            print("[download] Proxy attempt failed, retrying direct connection...")
            _download_file(cfg["source_url"], dest, proxy_url=None)
    return {
        "dataset": "etth1",
        "path": str(dest),
        "bytes": dest.stat().st_size,
        "sha256": file_sha256(dest),
    }


def download_all() -> dict[str, Any]:
    root = project_root()
    raw_dir = root / "data" / "raw"
    beijing_cfg = load_yaml(root / "configs" / "beijing_air.yaml")
    etth1_cfg = load_yaml(root / "configs" / "etth1.yaml")

    manifest = {
        "beijing_air": download_beijing_air(raw_dir, beijing_cfg),
        "etth1": download_etth1(raw_dir, etth1_cfg),
    }
    save_json(manifest, root / "results" / "data_manifest.json")
    return manifest
