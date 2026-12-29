import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import aragorn_challenge as challenge
import feedback


class CorrectedScoreTest(unittest.TestCase):
    def test_uses_the_plan_weights(self):
        # Only domain and seniority score, so the total is their two plan weights.
        dims = {"title_match": 0, "domain_match": 1, "seniority_match": 0.5,
                "requirements_fit": 0, "compensation_fit": 0}
        raw = json.dumps({"scores": {d: {"score": s, "reasoning": ""} for d, s in dims.items()}})
        with mock.patch.object(feedback, "lookup_item_in_log",
                               return_value={"score": {"raw_response": raw}}):
            out = feedback.build_corrected_scoring({"item_id": "a"}, Path("run"))
        self.assertEqual(json.loads(out)["total_score"], 0.275)  # 0.15 + 0.5 * 0.25


class ResumedBatchTest(unittest.TestCase):
    def resume(self, done, pool, saved_size):
        """Resume a batch with `done` saved results out of `pool` scored items."""
        items = [{"item_id": str(n), "total_score": 0.1, "extracted": {}, "scoring": {}}
                 for n in range(pool)]
        result = {"status": "ok", "delta": 0.0, "is_disagreement": False}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        scratch = Path(tmp.name) / "batch-in-progress.json"
        output = Path(tmp.name) / "aragorn-challenges.json"
        scratch.write_text(json.dumps({
            "sample_size": saved_size,
            "results": [dict(result, item_id=str(n), source="batch") for n in range(done)],
        }))
        args = argparse.Namespace(sample_size=None, dry_run=False, triage_delta=0.2)
        with mock.patch.multiple(
            challenge, BATCH_SCRATCH_PATH=scratch, OUTPUT_PATH=output,
            load_all_scored_items=lambda: items,
            challenge_item=lambda item, *a: dict(result, item_id=item["item_id"]),
            warm_up_model=mock.DEFAULT, cool_down_model=mock.DEFAULT,
        ):
            challenge.run_batch(args, {}, "model", "")
        self.assertFalse(scratch.exists())
        return json.loads(output.read_text())

    def test_tops_up_to_the_saved_batch_size(self):
        out = self.resume(done=3, pool=20, saved_size=5)
        self.assertEqual(len(out["items"]), 5)
        self.assertEqual(out["items_challenged"], 5)

    def test_writes_saved_results_when_the_batch_is_complete(self):
        self.assertEqual(len(self.resume(done=5, pool=20, saved_size=5)["items"]), 5)

    def test_writes_saved_results_when_no_items_are_left(self):
        self.assertEqual(len(self.resume(done=3, pool=3, saved_size=5)["items"]), 3)


if __name__ == "__main__":
    unittest.main()
