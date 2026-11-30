"""Download only the pinned Chronos-Bolt files, with explicit disk/byte guards."""
from pathlib import Path
import hashlib
import json
import shutil
import urllib.request
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REVISION = "772f3d25d38aec6d914c8949dab4462e2d46f5d8"
MODEL_ID = "amazon/chronos-bolt-small"
DEST = ROOT / "models" / "chronos-bolt-small"
MAX_BYTES = 210_000_000


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 3 * 1024**3:
        raise RuntimeError("Fewer than 3 GiB free; model download stopped.")
    files = []
    for name in ["config.json", "README.md", "model.safetensors"]:
        path = DEST / name
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".partial")
            total = 0
            try:
                with urllib.request.urlopen(url, timeout=90) as source, partial.open("wb") as out:
                    while block := source.read(1024 * 1024):
                        total += len(block)
                        if total > MAX_BYTES:
                            raise RuntimeError("Model file exceeds the explicit download limit.")
                        out.write(block)
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        files.append({"file": str(path.relative_to(ROOT)), "url": url,
                      "bytes": path.stat().st_size, "sha256": digest})
        print(name, path.stat().st_size, flush=True)
    manifest = {"model_id": MODEL_ID, "revision": REVISION,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "files": files}
    directory = ROOT / "data" / "manifests"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
