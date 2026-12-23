import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.plantseg import (
    g18_team as team,
    g18_team_collect as collector,
    team_packages as pack,
    team_platform,
    team_published,
    team_registry,
    team_toan_queue,
)
from src.plantseg.g17_protocol import G4
from src.plantseg.g7_crps import member_guard


class PlatformTests(unittest.TestCase):
    def test_registry_covers_all_policies(self):
        planned = team_registry.registry()
        self.assertEqual(len(planned), 90)
        for protocol in ("P", "F-fixed", "F-full"):
            self.assertEqual(sum(r["protocol"] == protocol for r in planned), 30)
        self.assertEqual(len(team_registry.EXTRA), 16)
        self.assertEqual(len(team_registry.merge(planned[:-16], planned[-16:])), 90)
        with self.assertRaises(ValueError):
            team_registry.merge(planned[:-1], planned[:1])

    def test_development_and_receipt_contract(self):
        lock, dev, heldout, monitor, _ = team.checked_inputs(check_assets=False)
        self.assertEqual((len(dev), len(heldout), len(monitor)), (5191, 4442, 512))
        with tempfile.TemporaryDirectory() as temp:
            accepted, missing = collector.receipts(Path(temp), lock, dev, heldout)
            self.assertEqual(accepted, {})
            self.assertEqual(len(missing), 6)
        with self.assertRaises(ValueError):
            member_guard({**dev[0], "split": "test"})

    def test_package_round_trip_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "P-L0"
            folder.mkdir()
            expected = {"config.json", "history.csv", "checkpoint_comparison.json", "best_val_dice.pt",
                        "unrestricted_validation.csv"}
            for name in expected:
                (folder / name).write_text(name, encoding="ascii")
            receipt = dict(model=folder.name, study=team.LOCK, test_locked=True,
                           files={n: G4.digest(folder / n) for n in expected})
            (folder / "handoff.json").write_text(json.dumps(receipt), encoding="ascii")
            target = pack.pack(folder, root / "upload")
            self.assertEqual(pack.pack(folder, root / "upload"), target)
            imported = pack.receive(target, root / "incoming")
            self.assertEqual(pack.receive(target, root / "incoming"), imported)
            (folder / "best_val_dice.pt").write_text("bad", encoding="ascii")
            with self.assertRaises(ValueError):
                pack.pack(folder, root / "upload")
            with ZipFile(target, "a") as archive:
                archive.writestr("../escape", "unsafe")
            with self.assertRaises(ValueError):
                pack.verify_zip(target)

    def test_resume_and_overlap_rules(self):
        history = [{"validation_f1": .7, "loss_gap": .09, "f1_gap": .09},
                   {"validation_f1": .72, "loss_gap": .10, "f1_gap": .09}]
        self.assertEqual(G4.selected_epochs(history), (2, 1))

    def test_worker_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "worker.lock"
            with G4.process_lock(path):
                with self.assertRaises((ValueError, OSError, RuntimeError)):
                    with G4.process_lock(path):
                        self.fail("Second worker took the same lock")

    def test_toan_queue_runs_only_pending_published_models(self):
        self.assertEqual(team_toan_queue.TASKS, ("S06", "S04", "S03"))

        def make_envelope(root, code):
            upload = root / "runs/team_platform/upload/P"
            upload.mkdir(parents=True, exist_ok=True)
            zpath = upload / f"{code}_abc123def456_RESULT.zip"
            zpath.write_bytes(b"zip")
            zpath.with_suffix(".zip.sha256").write_text("0" * 64 + f"  {zpath.name}\n", encoding="ascii")

        # Case 1: Missing FocalTransNet_RESUME blocks S06, while S04 and S03 still run and complete.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            calls = []

            def fake_exec(cmd, cwd, check):
                calls.append(cmd)
                if "src.plantseg.team_published" in cmd:
                    idx = cmd.index("src.plantseg.team_published") + 1
                    make_envelope(root, cmd[idx])

            with patch.object(team_toan_queue.importlib.util, "find_spec", return_value=object()):
                rc = team_toan_queue.run_queue(root=root, execute=fake_exec)
            self.assertEqual(rc, 1)
            status = json.loads((root / "runs/g18_team/P/toan_queue/status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "BLOCKED")
            self.assertEqual(status["tasks"]["S06"]["state"], "BLOCKED")
            self.assertEqual(status["tasks"]["S04"]["state"], "COMPLETED")
            self.assertEqual(status["tasks"]["S03"]["state"], "COMPLETED")
            self.assertTrue(status["test_locked"])
            self.assertFalse(any("team_platform" in c for c in calls))

        # Case 2: FocalTransNet_RESUME present -> all three complete and exit code is 0.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            direct = root / "incoming/FocalTransNet_RESUME"
            direct.mkdir(parents=True)
            (direct / "resume_manifest.json").write_text("{}", encoding="utf-8")
            calls = []

            def fake_exec(cmd, cwd, check):
                calls.append(cmd)
                if "src.plantseg.team_published" in cmd:
                    idx = cmd.index("src.plantseg.team_published") + 1
                    make_envelope(root, cmd[idx])

            with patch.object(team_toan_queue.importlib.util, "find_spec", return_value=object()):
                rc = team_toan_queue.run_queue(root=root, execute=fake_exec)
            self.assertEqual(rc, 0)
            status = json.loads((root / "runs/g18_team/P/toan_queue/status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "COMPLETED")
            for code in ("S06", "S04", "S03"):
                self.assertEqual(status["tasks"][code]["state"], "COMPLETED")

    def test_resolve_focal_origin_variants(self):
        # Direct folder
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            direct = root / "incoming/FocalTransNet_RESUME"
            direct.mkdir(parents=True)
            (direct / "resume_manifest.json").write_text("{}", encoding="utf-8")
            self.assertEqual(team_published.resolve_focal_origin(root), direct)

        # Double-nested folder from Windows Extract All
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nested = root / "incoming/FocalTransNet_RESUME/FocalTransNet_RESUME"
            nested.mkdir(parents=True)
            (nested / "resume_manifest.json").write_text("{}", encoding="utf-8")
            self.assertEqual(team_published.resolve_focal_origin(root), nested)

        # Valid zip auto-extraction with verified SHA-256
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            incoming = root / "incoming"
            incoming.mkdir()
            zpath = incoming / "FocalTransNet_RESUME.zip"
            with ZipFile(zpath, "w") as zf:
                zf.writestr("FocalTransNet_RESUME/resume_manifest.json", '{"epoch": 13}')
                zf.writestr("FocalTransNet_RESUME/config.json", "{}")
            digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
            zpath.with_suffix(".zip.sha256").write_text(f"{digest}  {zpath.name}\n", encoding="ascii")
            with patch.object(team_published, "FOCAL_RESUME_ZIP_SHA", digest):
                origin = team_published.resolve_focal_origin(root)
            self.assertEqual(origin, incoming / "FocalTransNet_RESUME")
            self.assertTrue((origin / "resume_manifest.json").is_file())
            self.assertTrue((origin / "config.json").is_file())

            # Mismatched SHA rejected
            with self.assertRaises(ValueError):
                (incoming / "FocalTransNet_RESUME/resume_manifest.json").unlink()
                with patch.object(team_published, "FOCAL_RESUME_ZIP_SHA", "f" * 64):
                    team_published.resolve_focal_origin(root)

        # Path traversal / unexpected entry rejected
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            incoming = root / "incoming"
            incoming.mkdir()
            zpath = incoming / "FocalTransNet_RESUME.zip"
            with ZipFile(zpath, "w") as zf:
                zf.writestr("FocalTransNet_RESUME/resume_manifest.json", "{}")
                zf.writestr("FocalTransNet_RESUME/../evil.txt", "bad")
            digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
            with patch.object(team_published, "FOCAL_RESUME_ZIP_SHA", digest):
                with self.assertRaises(ValueError):
                    team_published.resolve_focal_origin(root)

    def test_pack_existing_includes_assigned_published_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "runs/team_platform"
            folder = out / "comparators/S06/S06"
            folder.mkdir(parents=True)
            expected = {"config.json", "history.csv", "checkpoint_comparison.json", "best_val_dice.pt",
                        "unrestricted_validation.csv"}
            for name in expected:
                (folder / name).write_text(name, encoding="ascii")
            receipt = dict(model="S06", study=team.LOCK, test_locked=True,
                           files={n: G4.digest(folder / n) for n in expected})
            (folder / "handoff.json").write_text(json.dumps(receipt), encoding="ascii")
            (folder / "hardware_and_environment.json").write_text(json.dumps({"assigned_role": "P"}), encoding="ascii")
            with patch.object(team_platform, "OUT", out), patch.object(team, "RUNS", root / "runs/g18_team"):
                team_platform.pack_existing("P")
            zips = list((out / "upload/P").glob("S06_*_RESULT.zip"))
            self.assertEqual(len(zips), 1)
            self.assertTrue(zips[0].with_suffix(".zip.sha256").is_file())

    def test_curl_bin_cross_platform(self):
        with patch.object(team_published.os, "name", "posix"):
            self.assertEqual(team_published.curl_bin(), "curl")
        with patch.object(team_published.os, "name", "nt"):
            self.assertEqual(team_published.curl_bin(), "curl.exe")


if __name__ == "__main__":
    unittest.main()
