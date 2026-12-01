import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from phase_ii.common import Budget, Job, WorkLimitExceeded, population, PROTOCOL


class CommonTests(unittest.TestCase):
    def test_frozen_population(self):
        tracks = population()
        self.assertEqual(Counter(t.partition for t in tracks),
                         {"train": 84, "validation": 24, "test": 108})
        self.assertEqual(len({t.scene for t in tracks}), 36)
        pilot = population(pilot=True)
        self.assertEqual(len({t.scene for t in pilot}), 12)
        self.assertEqual(set(Counter(t.camera for t in pilot).values()), {2})
        self.assertTrue(all(t.partition == "train" for t in pilot))
        geometry = json.loads((PROTOCOL / "ceiling_geometry_blocks.json").read_bytes())["blocks"]
        self.assertTrue(all(t.scene in geometry[t.condition] for t in tracks))

    def test_budget_rejection_is_nonmutating(self):
        b = Budget(5)
        b.charge(4)
        with self.assertRaises(WorkLimitExceeded):
            b.charge(2)
        self.assertEqual(b.used, 4)

    def test_resume_does_not_run_accepted_operation_again(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Job(directory, {"source": "frozen"}, {"number": 2})
            state = job.execute(lambda previous: [1, 2])
            self.assertEqual(state["status"], "accepted")
            self.assertEqual(state, job.execute(lambda previous: self.fail("duplicate")))
            with self.assertRaises(ValueError):
                Job(directory, {"source": "changed"}, {"number": 2}).load()
            path = Path(directory) / "checkpoint.json"
            checkpoint = json.loads(path.read_bytes())
            checkpoint["state"]["output"] = [1, 3]
            path.write_text(json.dumps(checkpoint))
            with self.assertRaises(ValueError):
                job.load()


if __name__ == "__main__":
    unittest.main()
