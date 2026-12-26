"""Create and import hash-verified handoffs without touching the training receipt."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZIP_STORED, ZipFile

from .g17_protocol import G4
from .g7_crps import require

PAIR = re.compile(r"[PF]-L[012]")
PUBLISHED = {
    "S03", "S04", "S06",
    "F01_EoMT", "F02_SAM2_UNeXT", "F03_FocalTransNet",
    "F04_MK_UNet", "F05_UGA_UNet", "F06_Hyperbolic_UNet",
}
SAFE_NAME = re.compile(r"[a-zA-Z0-9_.-]+")
ALLOWED = {"config.json", "history.csv", "checkpoint_comparison.json", "unrestricted_validation.csv",
           "eligible_validation.csv", "best_gap_constrained.pt", "best_val_dice.pt"}
LIMIT = 4 * 2**30


def verify_zip(path):
    with ZipFile(path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and all(SAFE_NAME.fullmatch(n) and n not in {".", ".."} for n in names),
                "Unsafe or duplicate archive path")
        require(sum(item.file_size for item in archive.infolist()) < LIMIT, "Archive exceeds handoff size limit")
        require(archive.getinfo("package_manifest.json").file_size < 65536, "Oversized package metadata")
        manifest = json.loads(archive.read("package_manifest.json"))
        require(set(manifest["files"]) == set(names) - {"package_manifest.json"}, "Archive inventory differs")
        for name, expected in manifest["files"].items():
            with archive.open(name) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, f"Checksum differs: {name}")
    return manifest


def pack(folder, output):
    receipt = G4.saved_json(folder / "handoff.json")
    code = receipt["model"]
    require((PAIR.fullmatch(code) or code in PUBLISHED) and code == folder.name and receipt["test_locked"],
            "Unexpected model")
    names = set(receipt["files"])
    require({"config.json", "history.csv", "checkpoint_comparison.json", "best_val_dice.pt",
             "unrestricted_validation.csv"} <= names <= ALLOWED, "Incomplete or unexpected training artifacts")
    for name, sha in receipt["files"].items():
        require(G4.digest(folder / name) == sha, f"Training receipt checksum differs: {name}")
    for name in ("hardware_and_environment.json", "run.log"):
        if (folder / name).is_file():
            names.add(name)
    names.add("handoff.json")
    role = (G4.saved_json(folder / "hardware_and_environment.json")["assigned_role"]
            if code in PUBLISHED else code[0])
    proof = dict(model=code, role=role, study=receipt["study"], test_locked=True,
                 files={name: G4.digest(folder / name) for name in sorted(names)})
    output.mkdir(parents=True, exist_ok=True)
    token = proof["files"]["handoff.json"][:12]
    target = output / f"{code}_{token}_RESULT.zip"
    sidecar = target.with_suffix(".zip.sha256")
    if target.exists():
        require(verify_zip(target) == proof, "Existing package differs")
    else:
        with tempfile.TemporaryDirectory(dir=output) as temp:
            tmp = Path(temp) / target.name
            with ZipFile(tmp, "w", compression=ZIP_STORED) as archive:
                for name in sorted(names):
                    archive.write(folder / name, name)
                archive.writestr("package_manifest.json", json.dumps(proof, sort_keys=True))
            require(verify_zip(tmp) == proof, "Archive verification failed")
            tmp.rename(target)
    expected = f"{G4.digest(target)}  {target.name}\n"
    if sidecar.exists():
        require(sidecar.read_text(encoding="ascii") == expected, "Existing ZIP checksum differs")
    else:
        G4.atomic(sidecar, lambda tmp: tmp.write_text(expected, encoding="ascii"))
    return target


def receive(path, incoming):
    companion = path.with_suffix(".zip.sha256")
    require(companion.read_text(encoding="ascii").split() == [G4.digest(path), path.name], "Outer ZIP checksum differs")
    info = verify_zip(path)
    code = info["model"]
    require(((PAIR.fullmatch(code) and code[0] == info["role"]) or
             (code in PUBLISHED and info["role"] in {"P", "F"})) and info["test_locked"], "Wrong handoff role")
    incoming.mkdir(parents=True, exist_ok=True)
    target = incoming / code
    if target.exists():
        require(all((target / name).is_file() and G4.digest(target / name) == sha
                    for name, sha in info["files"].items()), "Different handoff already imported")
        return target
    with tempfile.TemporaryDirectory(dir=incoming) as temp:
        stage = Path(temp) / code
        stage.mkdir()
        with ZipFile(path) as archive:
            for name in info["files"]:
                with archive.open(name) as source, (stage / name).open("xb") as output:
                    shutil.copyfileobj(source, output)
        stage.rename(target)
    return target
