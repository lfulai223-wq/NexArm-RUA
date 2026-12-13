"""Create a private, offline-only replay archive. Never publish the room photos."""
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main(dest):
    folder = ROOT / "evals/t1_1212"
    files = [folder / "inputs.sha256", folder / "results/first_pass.sha256",
             folder / "results/toner_replay.csv", folder / "results/toner_review.md",
             folder / "results/first_pass.md", ROOT / "scripts/audit_t1_toner.py",
             ROOT / "docs/offline-20261213.md"]
    src = ROOT / "src/nexarm_rt"
    files.extend(src / rel for rel in ("__init__.py", "config.py", "contracts.py", "library.py",
                                       "verify.py", "register.py", "backends/__init__.py", "backends/base.py"))
    files.extend(ROOT / "libraries/scenes/desk_v1" / f for f in ("scene.yaml", "empty_pad.png"))
    files.extend(ROOT / "libraries/objects" / o / "appearance.npz" for o in ("cup", "toner", "plush"))
    for line in (folder / "results/first_pass.sha256").read_text().splitlines():
        digest, name = line.split()
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        label, = [v for v in json.loads(path.read_text())["labels"] if v["object"] == "toner"]
        image = Path(label["evidence"][0])
        run = ROOT / "runs" / image.parts[-5] / "p2"
        files.extend([path, run / "commands.jsonl", run / "calibration/stand_camera.json",
                      run / "agent_runs/img" / (image.stem + "_raw.jpg")])
    with ZipFile(dest, "x", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.resolve().relative_to(ROOT))


if __name__ == "__main__":
    main(sys.argv[1])
