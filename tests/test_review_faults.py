import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import aragorn_challenge as challenge
import enrich_queue
import feedback
import runner


class CorrectedScoreTest(unittest.TestCase):
    # A strong listing: every rating at the top of the rubric.
    TOP = {"title_match": 1.0, "domain_match": 1.0, "seniority_match": 1.0,
           "requirements_fit": 1.0, "compensation_fit": 1.0}

    def correct(self, dims, company_size="midmarket", suggested=None):
        """Correct a logged score; `suggested` is the reviewer-accepted ratings."""
        score = {"scores": {d: {"score": s, "reasoning": ""} for d, s in dims.items()},
                 "bonuses_applied": [], "penalties_applied": []}
        listing = {"title": "CX Manager", "company": "Intercom", "company_size": company_size}
        log = {"score": {"raw_response": json.dumps(score)},
               "extract": {"raw_response": json.dumps(listing)}}
        item = {"item_id": "a", "challenges": [
            {"dimension": d, "suggested_score": s} for d, s in (suggested or {}).items()]}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        penalty_log = Path(tmp.name) / "floor_penalties.json"
        with mock.patch.object(feedback, "lookup_item_in_log", return_value=log), \
                mock.patch.object(runner, "FLOOR_PENALTIES_PATH", penalty_log):
            out = feedback.build_corrected_scoring(item, Path("run"))
        # That file is the pipeline's history; a review must not add to it.
        self.assertFalse(penalty_log.exists())
        return json.loads(out)

    def test_uses_the_plan_weights(self):
        # title 0.4 * 0.25 (clears its floor) + domain 0.15 + seniority 0.5 * 0.25
        # + compensation 0.2 * 0.15 (the rubric's lowest rating).
        dims = {"title_match": 0.4, "domain_match": 1, "seniority_match": 0.5,
                "requirements_fit": 0, "compensation_fit": 0.2}
        self.assertEqual(self.correct(dims)["total_score"], 0.405)

    def test_takes_the_pipeline_penalty_for_a_very_low_title_match(self):
        out = self.correct(self.TOP, suggested={"title_match": 0.0})
        self.assertEqual(out["total_score"], 0.5)  # 0.75 - 0.25

    def test_takes_the_pipeline_penalty_for_a_very_low_seniority_match(self):
        out = self.correct(self.TOP, suggested={"seniority_match": 0.0})
        self.assertEqual(out["total_score"], 0.55)  # 0.75 - 0.20

    def test_takes_the_pipeline_penalty_for_a_very_large_company(self):
        out = self.correct(self.TOP, company_size="enterprise",
                           suggested={"domain_match": 0.0})
        self.assertEqual(out["total_score"], 0.55)  # 0.85 - 0.30

    def test_snaps_an_accepted_rating_to_the_rubric_as_the_pipeline_does(self):
        out = self.correct(self.TOP, suggested={"title_match": 0.8})
        self.assertEqual(out["scores"]["title_match"]["score"], 0.7)
        self.assertEqual(out["total_score"], 0.925)  # 0.75 + 0.7 * 0.25


class RescoredListingTest(unittest.TestCase):
    """Re-scoring a thin listing gives the score the pipeline would (follow-up to #11, #12)."""

    PROFILE = "Target role: lighthouse keeper"

    def rescore(self, title_match=1.0, company_size="midmarket", model_total=1.0,
                profile=PROFILE):
        """Process a one-listing queue; return the listing as saved afterwards.

        `profile` is the text of the pipeline's profile file; None means no such file.
        """
        listing = {"title": "CX Manager", "company": "Intercom", "company_size": company_size}
        ratings = {"title_match": title_match, "domain_match": 1.0, "seniority_match": 1.0,
                   "requirements_fit": 1.0, "compensation_fit": 1.0}
        score = {"scores": {d: {"score": s, "reasoning": ""} for d, s in ratings.items()},
                 "bonuses_applied": [], "penalties_applied": [],
                 "weighted_total": model_total, "total_score": model_total}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        queue = Path(tmp.name) / "enrich-queue.json"
        penalty_log = Path(tmp.name) / "floor_penalties.json"
        profile_path = Path(tmp.name) / "candidate.md"
        if profile is not None:
            profile_path.write_text(profile)
        queue.write_text(json.dumps([{
            "item_id": "a", "title": "CX Manager", "company": "Intercom",
            "url": "https://example.com/jobs/1", "score": 0.6}]))
        self.model = mock.Mock(side_effect=[
            {"response": json.dumps(listing)}, {"response": json.dumps(score)}])
        with mock.patch.multiple(
            enrich_queue, QUEUE_PATH=queue,
            fetch_description=lambda *a: {"success": True, "description": "Lead the CX team."},
            call_ollama=self.model,
            warm_up_model=mock.DEFAULT, cool_down_model=mock.DEFAULT,
        ), mock.patch.multiple(runner, FLOOR_PENALTIES_PATH=penalty_log,
                               PROFILE_PATH=profile_path):
            enrich_queue.process_queue()
        # The pipeline already logged this listing once; re-scoring must not log it again.
        self.assertFalse(penalty_log.exists())
        return json.loads(queue.read_text())[0]

    def test_takes_the_pipeline_floor_penalties(self):
        out = self.rescore(title_match=0.0, company_size="enterprise", model_total=0.75)
        self.assertEqual(out["enriched_score"], 0.2)  # 0.75 - 0.25 (title) - 0.30 (size)
        self.assertEqual(out["score_delta"], -0.4)  # from the queued 0.6

    def test_snaps_ratings_before_checking_the_floors(self):
        # 0.25 is under the title floor (0.3), but its nearest rubric step, 0.4, is not.
        out = self.rescore(title_match=0.25, company_size="midmarket", model_total=0.8125)
        self.assertEqual(out["enriched_score"], 0.85)  # 0.75 + 0.4 * 0.25

    def test_scores_against_the_pipeline_profile(self):
        self.rescore()
        scoring_prompt = self.model.call_args_list[1].args[0]
        self.assertIn(self.PROFILE, scoring_prompt)

    def test_stops_before_scoring_when_the_profile_is_missing(self):
        with self.assertRaises(FileNotFoundError):
            self.rescore(profile=None)
        self.model.assert_not_called()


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
