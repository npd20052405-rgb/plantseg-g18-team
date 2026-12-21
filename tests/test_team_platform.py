import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from src.plantseg import g18_team as team, g18_team_collect as collector, team_packages as pack, team_registry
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


if __name__ == "__main__":
    unittest.main()
