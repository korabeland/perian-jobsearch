#!/usr/bin/env python3
"""Aragorn — Adversarial challenge scorer for Perian.

Optional step after a pipeline run. Aragorn (gemma4:26b) reviews high-scoring items and challenges any
dimension that looks over- or under-scored. Disagreements become correction
candidates for human review.

Usage:
    python3 scripts/aragorn_challenge.py          # Challenge latest run
    python3 scripts/aragorn_challenge.py --threshold 0.6  # Lower threshold
    python3 scripts/aragorn_challenge.py --dry-run        # Show what would be challenged
    python3 scripts/aragorn_challenge.py --batch          # Batch challenge historical items
    python3 scripts/aragorn_challenge.py --batch --sample-size 50  # Smaller batch
"""

import argparse
import json
import logging
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

from ollama_utils import warm_up_model, cool_down_model
from schemas import CHALLENGE_SCHEMA

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "env.yaml"
FLEET_PATH = ROOT / "config" / "fleet.yaml"
STATE_DIR = ROOT / "state"
OUTPUT_PATH = STATE_DIR / "aragorn-challenges.json"
RUN_LOG_DIR = ROOT / "run-log"
PROMPTS_DIR = ROOT / "prompts"
CHALLENGE_PROMPT_PATH = PROMPTS_DIR / "challenge.md"
BATCH_SCRATCH_PATH = STATE_DIR / "batch-in-progress.json"

# Aragorn uses gemma4:26b — cross-family adversarial challenger (MoE, 3.8B active)
ARAGORN_MODEL_ID = "gemma4-26b"
DEFAULT_THRESHOLD = 0.7
DEFAULT_SAMPLE_SIZE = 200
DEFAULT_TRIAGE_DELTA = 0.2
DISAGREEMENT_DELTA = 0.20

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("aragorn")


# ---------------------------------------------------------------------------
# Helpers (duplicated from feedback.py to avoid import coupling)
# ---------------------------------------------------------------------------
def find_latest_run_log() -> Path | None:
    """Find the most recent run-log directory that has prompt logs."""
    # run-log/ is gitignored, so it does not exist before the first pipeline run.
    if not RUN_LOG_DIR.is_dir():
        return None
    run_dirs = sorted(
        [d for d in RUN_LOG_DIR.iterdir() if d.is_dir() and d.name != ".gitkeep"],
        reverse=True,
    )
    for d in run_dirs:
        if (d / "extract_prompts.json").exists() or (d / "score_prompts.json").exists():
            return d
    return run_dirs[0] if run_dirs else None


def load_json(path: Path) -> list | dict:
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def save_json(path: Path, data) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def parse_json_response(text: str) -> dict | None:
    """Extract JSON from an LLM response, handling common quirks."""
    if not text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group())
        except json.JSONDecodeError:
            pass
    return None


def call_ollama(prompt: str, model: str, config: dict) -> dict | None:
    """Call Ollama /api/chat with think=false."""
    ollama_cfg = config.get("ollama", {})
    base_url = ollama_cfg.get("base_url", "http://localhost:11434")
    num_ctx = ollama_cfg.get("num_ctx", 8192)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "format": CHALLENGE_SCHEMA,
        "options": {
            "num_ctx": num_ctx,
        },
    }
    try:
        resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        if "message" in data and "response" not in data:
            data["response"] = data["message"].get("content", "")
        return data
    except requests.RequestException as e:
        log.error(f"Ollama call failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------
def resolve_model_name(fleet_path: Path, model_id: str) -> str:
    """Look up the ollama_name for a model ID in fleet.yaml."""
    fleet = yaml.safe_load(open(fleet_path))
    for m in fleet.get("fleet", {}).get("models", []):
        if m["id"] == model_id:
            return m["ollama_name"]
    raise ValueError(f"Model {model_id} not found in fleet.yaml")


def load_scored_items(run_log_dir: Path) -> list[dict]:
    """Load and parse scored items from a run-log directory.

    Returns list of dicts with item_id, extracted (parsed), scoring (parsed),
    total_score, and raw metadata.
    """
    score_path = run_log_dir / "score_prompts.json"
    extract_path = run_log_dir / "extract_prompts.json"

    if not score_path.exists():
        log.error(f"No score_prompts.json in {run_log_dir}")
        return []

    score_entries = load_json(score_path)
    extract_entries = load_json(extract_path) if extract_path.exists() else []

    # Index extractions by item_id
    extract_by_id = {}
    for e in extract_entries:
        parsed = parse_json_response(e.get("raw_response", ""))
        if parsed:
            extract_by_id[e["item_id"]] = parsed

    items = []
    for se in score_entries:
        scoring = parse_json_response(se.get("raw_response", ""))
        if not scoring:
            continue
        total_score = scoring.get("total_score", 0)
        extracted = extract_by_id.get(se["item_id"], {})
        items.append({
            "item_id": se["item_id"],
            "model": se.get("model", "unknown"),
            "extracted": extracted,
            "scoring": scoring,
            "total_score": total_score,
        })
    return items


def load_all_scored_items() -> list[dict]:
    """Load scored items from ALL run-log directories, newest first.

    Each item gets a 'run_log_dir' field with the directory name.
    Deduplicates by item_id (newest run wins).
    """
    if not RUN_LOG_DIR.is_dir():
        return []
    run_dirs = sorted(
        [d for d in RUN_LOG_DIR.iterdir() if d.is_dir() and d.name != ".gitkeep"],
        reverse=True,
    )
    seen_ids: set[str] = set()
    all_items = []
    for d in run_dirs:
        items = load_scored_items(d)
        for item in items:
            if item["item_id"] not in seen_ids:
                item["run_log_dir"] = d.name
                seen_ids.add(item["item_id"])
                all_items.append(item)
    return all_items


def stratified_sample(items: list[dict], total: int,
                      exclude_ids: set[str]) -> list[dict]:
    """Stratified sample: ~25% high (>0.5), ~37.5% mid (0.2-0.5), ~37.5% low (<0.2).

    Excludes items already in exclude_ids. Redistributes quotas if a stratum
    is short.
    """
    available = [i for i in items if i["item_id"] not in exclude_ids]

    high = [i for i in available if i["total_score"] > 0.5]
    mid = [i for i in available if 0.2 <= i["total_score"] <= 0.5]
    low = [i for i in available if i["total_score"] < 0.2]

    # Target quotas: ~25% high, ~37.5% mid, ~37.5% low
    n_high = min(len(high), total // 4)
    n_mid = min(len(mid), (total * 3) // 8)
    n_low = min(len(low), (total * 3) // 8)

    # Redistribute shortfall to other strata
    allocated = n_high + n_mid + n_low
    remainder = total - allocated
    pools = [(high, n_high), (mid, n_mid), (low, n_low)]
    for pool, current in pools:
        if remainder <= 0:
            break
        extra = min(remainder, len(pool) - current)
        if extra > 0:
            if pool is high:
                n_high += extra
            elif pool is mid:
                n_mid += extra
            else:
                n_low += extra
            remainder -= extra

    sample = (
        random.sample(high, min(n_high, len(high)))
        + random.sample(mid, min(n_mid, len(mid)))
        + random.sample(low, min(n_low, len(low)))
    )
    random.shuffle(sample)
    return sample


def build_challenge_prompt(template: str, item: dict) -> str:
    """Fill the challenge prompt template with item data."""
    extracted_json = json.dumps(item["extracted"], indent=2)
    scoring_json = json.dumps(item["scoring"], indent=2)
    total_score = str(item["total_score"])

    prompt = template.replace("{{extracted}}", extracted_json)
    prompt = prompt.replace("{{scoring}}", scoring_json)
    prompt = prompt.replace("{{total_score}}", total_score)
    return prompt


def merge_with_existing(new_output: dict) -> dict:
    """Merge new challenge results with existing file, preserving reviewed
    items and unreviewed batch items.

    Reviewed items and unreviewed batch items survive nightly overwrites.
    If a preserved item gets re-challenged, the new challenge replaces it.
    """
    existing = load_json(OUTPUT_PATH)
    if not existing or not isinstance(existing, dict):
        return new_output

    new_ids = {i["item_id"] for i in new_output.get("items", [])}

    # Keep reviewed items + unreviewed batch items from previous runs
    kept = [
        i for i in existing.get("items", [])
        if i["item_id"] not in new_ids
        and (i.get("reviewed") or i.get("source") == "batch")
    ]

    new_output["items"] = new_output["items"] + kept
    new_output["reviewed_history_count"] = len(
        [i for i in kept if i.get("reviewed")]
    )
    return new_output


def challenge_item(item: dict, template: str, model: str, config: dict) -> dict:
    """Send one item to Aragorn for challenge and return the result."""
    prompt = build_challenge_prompt(template, item)
    start = time.time()
    response = call_ollama(prompt, model, config)
    elapsed = time.time() - start

    if not response:
        return {
            "item_id": item["item_id"],
            "status": "error",
            "error": "Ollama call failed",
            "llm_time_s": elapsed,
        }

    assessment = parse_json_response(response.get("response", ""))
    if not assessment:
        return {
            "item_id": item["item_id"],
            "status": "parse_error",
            "raw_response": response.get("response", "")[:500],
            "llm_time_s": elapsed,
        }

    # Determine disagreement
    adjusted = assessment.get("adjusted_score", item["total_score"])
    agrees = assessment.get("agree", True)
    delta = abs(item["total_score"] - adjusted)
    is_disagreement = not agrees or delta > DISAGREEMENT_DELTA

    return {
        "item_id": item["item_id"],
        "title": item["extracted"].get("title", "unknown"),
        "company": item["extracted"].get("company", "unknown"),
        "original_score": item["total_score"],
        "aragorn_adjusted_score": adjusted,
        "agree": agrees,
        "is_disagreement": is_disagreement,
        "delta": round(delta, 3),
        "challenges": assessment.get("challenges", []),
        "overall_assessment": assessment.get("overall_assessment", ""),
        "llm_time_s": round(elapsed, 1),
        "source": item.get("source", "nightly"),
        "run_log_dir": item.get("run_log_dir", ""),
        "status": "ok",
    }


def run_batch(args, config: dict, model_name: str, template: str):
    """Batch challenge: stratified sample across all historical runs."""
    # Check for in-progress scratch file (crash recovery)
    completed_ids: set[str] = set()
    scratch_results: list[dict] = []
    saved_size = None
    if BATCH_SCRATCH_PATH.exists():
        scratch = load_json(BATCH_SCRATCH_PATH)
        if isinstance(scratch, dict):
            scratch_results = scratch.get("results", [])
            saved_size = scratch.get("sample_size")
            completed_ids = {r["item_id"] for r in scratch_results}
            log.info(f"Resuming batch: {len(completed_ids)} items already done")

    # Load all items and determine exclusions
    log.info("Loading scored items from all run-logs...")
    all_items = load_all_scored_items()
    log.info(f"Found {len(all_items)} unique scored items across all runs")

    # Exclude items already challenged (in challenges file or scratch)
    existing = load_json(OUTPUT_PATH)
    existing_ids = set()
    if isinstance(existing, dict):
        existing_ids = {i["item_id"] for i in existing.get("items", [])}
    exclude_ids = existing_ids | completed_ids

    # A resumed batch keeps its own size unless a new one is asked for, and
    # only draws what is still missing from it.
    sample_size = args.sample_size
    if sample_size is None:
        sample_size = saved_size or DEFAULT_SAMPLE_SIZE
    remaining = max(0, sample_size - len(scratch_results))
    sample = stratified_sample(all_items, remaining, exclude_ids)
    log.info(f"Stratified sample: {len(sample)} items "
             f"(batch size {sample_size}, {len(scratch_results)} already done, "
             f"excluded {len(exclude_ids)} already challenged)")

    # Score distribution of sample
    high = sum(1 for i in sample if i["total_score"] > 0.5)
    mid = sum(1 for i in sample if 0.2 <= i["total_score"] <= 0.5)
    low = sum(1 for i in sample if i["total_score"] < 0.2)
    log.info(f"Sample distribution: {high} high (>0.5), {mid} mid (0.2-0.5), {low} low (<0.2)")

    # Saved results still have to reach the output file when nothing is left.
    if not sample and (args.dry_run or not scratch_results):
        log.info("No items to challenge after exclusions.")
        return

    if args.dry_run:
        print(f"Aragorn batch dry run: would challenge {len(sample)} items")
        for s in sample:
            print(f"  {s['item_id'][:12]} — {s['extracted'].get('title', '?')} "
                  f"@ {s['extracted'].get('company', '?')} "
                  f"(score: {s['total_score']:.3f}, run: {s.get('run_log_dir', '?')})")
        return

    if sample:
        log.info(f"Warming up {model_name}")
        warm_up_model(model_name, config, log)

    # Challenge each item with incremental saves
    results = list(scratch_results)  # start with any recovered results
    start_all = time.time()

    for i, item in enumerate(sample, 1):
        log.info(f"[{i}/{len(sample)}] Challenging {item['item_id'][:12]} "
                 f"({item['extracted'].get('title', '?')}) score={item['total_score']:.3f}")

        result = challenge_item(item, template, model_name, config)
        # Tag with batch metadata
        result["source"] = "batch"
        result["run_log_dir"] = item.get("run_log_dir", "")

        results.append(result)

        if result["status"] != "ok":
            log.warning(f"  Failed: {result.get('error', result.get('status'))}")
        elif result["is_disagreement"]:
            log.info(f"  DISAGREE: {result['original_score']} -> "
                     f"{result['aragorn_adjusted_score']} "
                     f"({result['overall_assessment'][:80]})")
        else:
            log.info(f"  Agree (delta={result['delta']})")

        # Incremental save for crash recovery
        save_json(BATCH_SCRATCH_PATH, {
            "started": datetime.now(timezone.utc).isoformat(),
            "sample_size": sample_size,
            "completed": len(results),
            "results": results,
        })

    total_time = time.time() - start_all

    if sample:
        cool_down_model(model_name, config, log)

    # Apply triage marking (keep all items, mark low-delta as triaged_out)
    ok_results = [r for r in results if r["status"] == "ok"]
    for r in ok_results:
        if r["delta"] < args.triage_delta:
            r["triaged_out"] = True

    disagreements = [r for r in ok_results if r["is_disagreement"]]
    reviewable = [r for r in ok_results
                  if r["is_disagreement"] and not r.get("triaged_out")]
    agreement_rate = (
        (len(ok_results) - len(disagreements)) / len(ok_results)
        if ok_results else 0
    )

    output = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "run_log_dir": "batch",
        "mode": "batch",
        "model": model_name,
        "sample_size": sample_size,
        "triage_delta": args.triage_delta,
        "items_challenged": len(results),
        "items_ok": len(ok_results),
        "items_errored": len(results) - len(ok_results),
        "disagreements": len(disagreements),
        "items_after_triage": len(reviewable),
        "agreement_rate": round(agreement_rate, 3),
        "total_time_s": round(total_time, 1),
        "items": results,
    }
    output = merge_with_existing(output)
    save_json(OUTPUT_PATH, output)

    # Clean up scratch file
    BATCH_SCRATCH_PATH.unlink(missing_ok=True)

    # Summary
    print(f"Aragorn batch: {len(results)} challenged, {len(disagreements)} disagreements, "
          f"{len(reviewable)} reviewable (triage delta={args.triage_delta}), "
          f"agreement {agreement_rate:.0%}, {total_time:.0f}s")


def main():
    parser = argparse.ArgumentParser(description="Aragorn adversarial challenge scorer")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"Minimum total_score to challenge (default: {DEFAULT_THRESHOLD})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be challenged without calling LLM")
    parser.add_argument("--batch", action="store_true",
                        help="Batch challenge: stratified sample across all historical runs")
    parser.add_argument("--sample-size", type=int,
                        help=f"Total items in a batch (default: {DEFAULT_SAMPLE_SIZE}, "
                             "or the size of the batch being resumed)")
    parser.add_argument("--triage-delta", type=float, default=DEFAULT_TRIAGE_DELTA,
                        help=f"Min |delta| to keep in review queue (default: {DEFAULT_TRIAGE_DELTA})")
    args = parser.parse_args()

    # Load config
    config = yaml.safe_load(open(CONFIG_PATH))
    model_name = resolve_model_name(FLEET_PATH, ARAGORN_MODEL_ID)
    template = CHALLENGE_PROMPT_PATH.read_text()

    # Dispatch to batch mode
    if args.batch:
        run_batch(args, config, model_name, template)
        return

    # Find latest run-log
    run_log_dir = find_latest_run_log()
    if not run_log_dir:
        log.error("No run-log found. Has the pipeline run?")
        sys.exit(1)
    log.info(f"Using run-log: {run_log_dir.name}")

    # Load and filter items
    all_items = load_scored_items(run_log_dir)
    candidates = [i for i in all_items if i["total_score"] > args.threshold]
    log.info(f"Found {len(candidates)} items above {args.threshold} threshold (of {len(all_items)} total)")

    if not candidates:
        log.info("No items to challenge.")
        result = {
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "run_log_dir": run_log_dir.name,
            "items_challenged": 0,
            "disagreements": 0,
            "agreement_rate": 1.0,
            "items": [],
        }
        result = merge_with_existing(result)
        save_json(OUTPUT_PATH, result)
        print("Aragorn: 0 items above threshold — nothing to challenge.")
        return

    if args.dry_run:
        print(f"Aragorn dry run: would challenge {len(candidates)} items from {run_log_dir.name}")
        for c in candidates:
            print(f"  {c['item_id'][:12]} — {c['extracted'].get('title', '?')} @ {c['extracted'].get('company', '?')} (score: {c['total_score']})")
        return

    # Warm up Aragorn
    log.info(f"Warming up {model_name}")
    warm_up_model(model_name, config, log)

    # Challenge each item
    results = []
    errors = 0
    start_all = time.time()

    for i, item in enumerate(candidates, 1):
        log.info(f"[{i}/{len(candidates)}] Challenging {item['item_id'][:12]} "
                 f"({item['extracted'].get('title', '?')}) score={item['total_score']}")
        result = challenge_item(item, template, model_name, config)
        results.append(result)

        if result["status"] != "ok":
            errors += 1
            log.warning(f"  Failed: {result.get('error', result.get('status'))}")
        elif result["is_disagreement"]:
            log.info(f"  DISAGREE: {result['original_score']} -> {result['aragorn_adjusted_score']} "
                     f"({result['overall_assessment'][:80]})")
        else:
            log.info(f"  Agree (delta={result['delta']})")

    total_time = time.time() - start_all

    # Cool down
    cool_down_model(model_name, config, log)

    # Compute summary
    ok_results = [r for r in results if r["status"] == "ok"]
    disagreements = [r for r in ok_results if r["is_disagreement"]]
    agreement_rate = (len(ok_results) - len(disagreements)) / len(ok_results) if ok_results else 0

    output = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "run_log_dir": run_log_dir.name,
        "model": model_name,
        "threshold": args.threshold,
        "items_challenged": len(candidates),
        "items_ok": len(ok_results),
        "items_errored": errors,
        "disagreements": len(disagreements),
        "agreement_rate": round(agreement_rate, 3),
        "total_time_s": round(total_time, 1),
        "items": results,
    }
    output = merge_with_existing(output)
    save_json(OUTPUT_PATH, output)

    # Kept to one line so a scheduler can quote it in a digest.
    disagree_ids = ", ".join(r["item_id"][:8] for r in disagreements[:5])
    suffix = f" (items: {disagree_ids})" if disagree_ids else ""
    print(f"Aragorn: {len(candidates)} challenged, {len(disagreements)} disagreements, "
          f"agreement {agreement_rate:.0%}, {total_time:.0f}s{suffix}")


if __name__ == "__main__":
    main()
