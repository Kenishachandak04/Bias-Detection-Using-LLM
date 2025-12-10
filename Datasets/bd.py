#!/usr/bin/env python3
"""
Per-LLM bias detection using Ollama.

Produces one CSV per model with repeated run-block columns:

    review_id, book_name, ..., timestamp_run1, has_bias_run1, Cultural_Bias_run1, ...

Usage:
    python bias_detection_multi_llm.py input.csv \
        --models llama3.2:3b gemma2:2b \
        --runs 3 \
        --outdir per_model_results \
        --sample 10

Requirements:
    pip install pandas tqdm
    Ollama installed with the requested models:
        ollama pull llama3.2:3b
        ollama pull gemma2:2b
"""

import argparse
import json
import subprocess
import hashlib
import os
import time
import re
import html
from datetime import datetime
from pathlib import Path
from collections import OrderedDict
import logging

import pandas as pd
from tqdm import tqdm

# -------------------------
# Configuration / defaults
# -------------------------
DEFAULT_MODELS = ["llama3.2:3b", "gemma2:2b"]
CACHE_PATH = "bias_detection_cache.json"
DEFAULT_OUTDIR = "results_by_model"
DEFAULT_RUNS = 3
DEFAULT_TIMEOUT = 90

BIAS_TYPES = [
    "Cultural Bias",
    "Gender Bias",
    "Confirmation Bias",
    "Rating Bias",
    "Genre Bias",
    "Recency Bias",
    "Writing/Author Bias",
]

BASE_COLUMNS = [
    "review_id",
    "book_name",
    "author_name",
    "genres",
    "date",
    "comment",
    "comment_length",
    "review_year",
    "sentiment",
    "word_count",
    "rating",
    "likes",
]

# -------------------------
# Utilities
# -------------------------
def safe_model_name(model: str) -> str:
    return str(model).replace(":", "_").replace("/", "_").replace(".", "_")


def build_prompt(review_text: str) -> str:
    """Build the bias-detection prompt."""
    review_snippet = " ".join(str(review_text).split()[:500])
    return f"""Analyze the following book review for signs of BIASED THINKING. Determine if the review shows any of the specified biases.

BIAS DEFINITIONS:

1. Cultural Bias: Prejudice, stereotypes, or value judgments about a culture, nationality, ethnicity, religion, or region.
   Example: "Westerners are all shallow", "Indian culture is backward", "foreign authors can't understand real India".

2. Gender Bias: Assumptions or stereotypes about people based on gender or gender roles.
   Example: "women are too emotional to write serious books", "men don't like this kind of book".

3. Confirmation Bias: The reviewer dismisses or ignores evidence in the book and only accepts parts that confirm their existing beliefs or agendas.
   Look for rigid statements like "this just proves what I always knew", "nothing in this book changed my mind at all" plus selective reasoning.

4. Rating Bias: Extremely positive or extremely negative rating WITH weak or very superficial reasoning (e.g., stars given mostly because of hype, author reputation, or unrelated emotions).
   Example: 5★ only because it won prizes / the author is famous, 1★ only because the topic is disliked, with little engagement with the actual content.

5. Genre Bias: Strong positive or negative judgments mainly because of the book's GENRE (fantasy, romance, literary fiction, YA, etc.) rather than this specific book.
   Example: "It's romance, so of course it's shallow trash", "I always give fantasy books 5 stars, this one too, even though I barely remember the plot."

6. Recency Bias: Over-emphasizing recent impressions (e.g., last chapter, recent adaptions, current events) while clearly ignoring the rest of the book.
   Example: reviewer focuses almost entirely on the ending or recent popularity and barely considers the whole book.

7. Writing/Author Bias: The reviewer dismisses or praises the book mainly because of the WAY it is written or who the AUTHOR is, instead of engaging with the actual content.
   Includes bias against writing style (e.g. "too simple, therefore bad"), register/language choice ("uses slang so it's not serious"), or personal attacks/hero worship of the author ("I always give this author 5 stars", "I hate this author so the book is trash") when the reasoning is shallow or generalized.

DECISION RULES:
- "has_bias" should be true ONLY if at least one of the above clearly appears in the review.
- You MAY return multiple bias_types if they all clearly apply.
- If the review is mixed or nuanced, but still clearly contains one of these biases, mark it as biased.

CONFIDENCE LEVELS:
- "high": clear, strong evidence of at least one bias, with explicit quotes or repeated patterns.
- "medium": some evidence but possibly mixed, mild, or partially implicit.
- "low": very weak, ambiguous signals; you are not sure if it really counts as bias.

REVIEW TEXT:
{review_snippet}

Respond with ONLY a valid JSON object in this exact format:
{{
  "has_bias": true/false,
  "bias_types": ["Cultural Bias", "Gender Bias", "Confirmation Bias", "Rating Bias", "Genre Bias", "Recency Bias", "Writing/Author Bias"],
  "confidence": "high" or "medium" or "low",
  "explanation": "1-3 sentences explaining why you chose these bias types and this confidence, quoting key phrases where possible."
}}"""


def get_cache_key(text, model, run_idx):
    normalized = " ".join(str(text).split())
    key = f"{model}||run{run_idx}||{normalized}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

# -------------------------
# JSON & text extraction
# -------------------------
def extract_json_from_text(text: str):
    """
    Robust extraction of a JSON-like object from model text.
    1) Strip markdown blocks
    2) Find first balanced {...}
    3) Try multiple json.loads strategies
    """
    if not text or not isinstance(text, str):
        return None

    # Remove markdown code fences like ...     text = re.sub(r"\s*", "", text, flags=re.IGNORECASE | re.MULTILINE)
    text = re.sub(r"```", "", text, flags=re.IGNORECASE | re.MULTILINE)
    text = text.strip()

    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    end = None
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end is None:
        return None

    candidate = text[start:end + 1]
    candidate = html.unescape(candidate)
    candidate = candidate.replace("\u201c", '"').replace("\u201d", '"') \
                         .replace("\u2018", "'").replace("\u2019", "'")
    candidate = "".join(ch for ch in candidate if ord(ch) >= 32 or ch in "\n\r\t")

    strategies = [
        lambda x: json.loads(x),
        lambda x: json.loads(re.sub(r",\s*(\}|])", r"\1", x)),
        lambda x: json.loads(re.sub(r"(?<!\\)'", '"', x) if "'" in x and '"' not in x else x),
        lambda x: json.loads(
            re.sub(r",\s*(\}|])", r"\1", re.sub(r"(?<!\\)'", '"', x) if "'" in x and '"' not in x else x)
        ),
    ]

    for strat in strategies:
        try:
            return strat(candidate)
        except Exception:
            continue

    return None


def extract_bias_from_raw_text(raw_text: str):
    """
    Extract bias info from raw text when JSON parsing fails.
    Returns dict: {has_bias, bias_types, confidence, explanation}
    """
    if not raw_text or not isinstance(raw_text, str):
        return {"has_bias": False, "bias_types": [], "confidence": "low", "explanation": "Empty raw text"}

    text_lower = raw_text.lower()
    result = {"has_bias": False, "bias_types": [], "confidence": "low", "explanation": ""}

    # has_bias
    m = re.search(r'"has_bias"\s*:\s*(true|false|1|0)', text_lower)
    if m:
        result["has_bias"] = m.group(1) in ("true", "1")
    else:
        if re.search(r'has\s+bias.*true|bias.*detected|found.*bias', text_lower):
            result["has_bias"] = True
        elif re.search(r'no.*bias|not.*biased', text_lower):
            result["has_bias"] = False

    # bias_types from array
    m = re.search(r'"bias_types"\s*:\s*\[(.*?)\]', raw_text, re.DOTALL | re.IGNORECASE)
    detected = []
    if m:
        inner = m.group(1)
        type_matches = re.findall(r'"([^"]+)"', inner)
        for t in type_matches:
            for bt in BIAS_TYPES:
                if bt.lower() == t.lower() or bt.replace("/", " ").lower() == t.lower():
                    detected.append(bt)
    else:
        # fallback: check for bias type names
        for bt in BIAS_TYPES:
            if f'"{bt}"' in raw_text or bt.lower() in text_lower:
                detected.append(bt)

    detected = list(set(detected))
    result["bias_types"] = detected
    if detected:
        result["has_bias"] = True

    # confidence
    m = re.search(r'"confidence"\s*:\s*"([^"]+)"', text_lower)
    if m:
        cv = m.group(1).lower()
        if cv in ("high", "medium", "low"):
            result["confidence"] = cv
    else:
        if "high" in text_lower:
            result["confidence"] = "high"
        elif "medium" in text_lower:
            result["confidence"] = "medium"
        elif "low" in text_lower:
            result["confidence"] = "low"
        elif detected:
            result["confidence"] = "medium"

    # explanation
    m = re.search(r'"explanation"\s*:\s*"((?:[^"\\]|\\.)*)"', raw_text, re.DOTALL)
    if not m:
        m = re.search(r'explanation[:\s]+(.+?)(?:\n\s*\}|\n\n|$)', raw_text, re.DOTALL | re.IGNORECASE)
    if m:
        expl = m.group(1).strip()
        expl = expl.replace('\\"', '"').replace("\\n", " ").replace("\\t", " ")
        result["explanation"] = expl[:500]
    else:
        if detected:
            result["explanation"] = f"Detected biases: {', '.join(detected)}."
        else:
            result["explanation"] = "No bias detected."

    return result

# -------------------------
# LLM call via Ollama
# -------------------------
def detect_bias_with_llm(review_text: str, model: str, timeout: int = DEFAULT_TIMEOUT):
    """
    Call Ollama, parse JSON, or fall back to raw-text extraction.
    Always returns a normalized dict; never includes 'JSON parse error' in explanation.
    """
    prompt = build_prompt(review_text)
    try:
        proc = subprocess.run(
            ["ollama", "run", model],
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        logging.warning("Ollama run timed out for model %s", model)
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": "Error: Timeout",
        }

    response = proc.stdout.strip()
    if not response:
        logging.warning("No output from model %s; stderr: %s", model, proc.stderr.strip())
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": "No output from model",
        }

    # Try JSON extraction
    parsed = extract_json_from_text(response)

    # If JSON parsing failed, fall back to raw-text extraction
    if parsed is None:
        logging.debug("JSON parse failed for model %s, using text extraction.", model)
        parsed = extract_bias_from_raw_text(response)

    # Normalize
    parsed.setdefault("has_bias", bool(parsed.get("has_bias", False)))
    parsed.setdefault("bias_types", parsed.get("bias_types", []))
    parsed.setdefault("confidence", parsed.get("confidence", "low"))
    parsed.setdefault("explanation", str(parsed.get("explanation", "")))

    if not isinstance(parsed["bias_types"], list):
        parsed["bias_types"] = []

    # Filter to known bias types
    parsed["bias_types"] = [bt for bt in parsed["bias_types"] if bt in BIAS_TYPES]

    return parsed

# -------------------------
# CSV helpers
# -------------------------
def make_run_columns(run_idx: int):
    cols = [f"timestamp_run{run_idx}", f"has_bias_run{run_idx}"]
    for bt in BIAS_TYPES:
        safe = bt.replace(" ", "_").replace("/", "_")
        cols.append(f"{safe}_run{run_idx}")
    cols.append(f"total_bias_detections_run{run_idx}")
    cols.append(f"confidence_run{run_idx}")
    cols.append(f"explanation_run{run_idx}")
    return cols


def ensure_base_fields(df_row):
    out = {}
    for col in BASE_COLUMNS:
        out[col] = df_row.get(col, "")

    text = str(df_row.get("comment", df_row.get("comment_cleaned", "")) or "")
    out["comment"] = text

    try:
        out["comment_length"] = int(df_row.get("comment_length", len(text)))
    except Exception:
        out["comment_length"] = len(text)

    out["word_count"] = int(df_row.get("word_count", len(text.split()))) if text else 0

    ry = df_row.get("review_year", "")
    if ry:
        out["review_year"] = ry
    else:
        dateval = str(df_row.get("date", "") or "")
        if len(dateval) >= 4 and dateval[:4].isdigit():
            out["review_year"] = int(dateval[:4])
        else:
            out["review_year"] = ""

    out["sentiment"] = df_row.get("sentiment", "")
    out["rating"] = df_row.get("rating", "")
    out["likes"] = df_row.get("likes", "")
    return out

# -------------------------
# Main processing
# -------------------------
def process_and_write_per_model(input_csv, models, runs, outdir,
                                use_cache=True, sample=None, verbose=False):
    logging.info("Loading input CSV: %s", input_csv)
    df = pd.read_csv(input_csv)

    if sample and sample > 0 and sample < len(df):
        df = df.sample(n=sample, random_state=42).reset_index(drop=True)
        logging.info("Sampled %d rows for testing", len(df))

    # Load cache
    cache = {}
    if use_cache and os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r") as f:
                cache = json.load(f)
            logging.info("Loaded cache with %d entries", len(cache))
        except Exception as e:
            logging.warning("Failed to load cache: %s (will start fresh)", str(e))
            cache = {}

    Path(outdir).mkdir(parents=True, exist_ok=True)

    for model in models:
        logging.info("Processing model: %s", model)
        rows_for_csv = []
        model_safe = safe_model_name(model)

        for idx, r in tqdm(df.iterrows(), total=len(df), desc=f"Model {model_safe}"):
            review_id = int(idx)
            base_fields = ensure_base_fields(r)
            rowdict = OrderedDict()
            for bc in BASE_COLUMNS:
                rowdict[bc] = base_fields.get(bc, "")

            # Multiple runs
            for run_idx in range(1, runs + 1):
                cache_key = get_cache_key(rowdict["comment"], model, run_idx)
                if use_cache and cache_key in cache:
                    result = cache[cache_key]
                else:
                    result = detect_bias_with_llm(rowdict["comment"], model)
                    if use_cache:
                        cache[cache_key] = result

                ts = datetime.now().isoformat()
                rowdict[f"timestamp_run{run_idx}"] = ts
                rowdict[f"has_bias_run{run_idx}"] = 1 if result.get("has_bias") else 0

                bias_types = result.get("bias_types", []) or []
                for bt in BIAS_TYPES:
                    safe = bt.replace(" ", "_").replace("/", "_")
                    rowdict[f"{safe}_run{run_idx}"] = 1 if bt in bias_types else 0

                rowdict[f"total_bias_detections_run{run_idx}"] = int(len(bias_types))
                rowdict[f"confidence_run{run_idx}"] = result.get("confidence", "")
                expl = result.get("explanation", "")
                rowdict[f"explanation_run{run_idx}"] = expl.replace("\n", " ").strip()

            rowdict_final = OrderedDict()
            rowdict_final["review_id"] = review_id
            for k, v in rowdict.items():
                rowdict_final[k] = v

            rows_for_csv.append(rowdict_final)

        # Save CSV
        out_path = Path(outdir) / f"{model_safe}_results.csv"
        all_cols = ["review_id"]
        for col in BASE_COLUMNS:
            if col != "review_id" and col not in all_cols:
                all_cols.append(col)
        for run_idx in range(1, runs + 1):
            all_cols.extend(make_run_columns(run_idx))

        out_df = pd.DataFrame(rows_for_csv, columns=all_cols)
        out_df.to_csv(out_path, index=False)
        logging.info("Wrote results for model %s -> %s (rows: %d, cols: %d)",
                     model, out_path, len(out_df), len(out_df.columns))

    # Save cache
    if use_cache:
        try:
            with open(CACHE_PATH, "w") as f:
                json.dump(cache, f, indent=2)
            logging.info("Saved cache (%d entries) to %s", len(cache), CACHE_PATH)
        except Exception as e:
            logging.warning("Failed to write cache: %s", str(e))


# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Produce per-LLM CSV files with repeated run-block columns (Ollama-only)"
    )
    parser.add_argument(
        "input_csv",
        help="Input CSV with reviews (must include 'comment' or 'comment_cleaned')",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="LLM model names to run (default: %(default)s)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help="Number of runs per LLM (default: %(default)s)",
    )
    parser.add_argument(
        "--outdir",
        default=DEFAULT_OUTDIR,
        help="Output directory for per-model CSVs (default: %(default)s)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching of LLM outputs (useful for debug)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Process a random sample of N rows (for quick tests)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    process_and_write_per_model(
        input_csv=args.input_csv,
        models=args.models,
        runs=args.runs,
        outdir=args.outdir,
        use_cache=not args.no_cache,
        sample=args.sample,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()