#!/usr/bin/env python3
"""
High-performance GPU bias detection using vLLM + robust JSON extraction,
adapted for multi-axis bias detection in book reviews.

Usage:
    python Prompt4.py input.csv \
        --models microsoft/Phi-3.5-mini-instruct google/gemma-2-2b-it Qwen/Qwen2.5-3B-Instruct mistralai/Mistral-Nemo-Instruct-2407 \
        --runs 3 \
        --outdir per_model_results \
        --sample 10

Requirements:
    pip install vllm torch transformers accelerate pandas tqdm json5
"""

import argparse
import json
import hashlib
import os
import re
import html
from datetime import datetime
from pathlib import Path
from collections import OrderedDict
from typing import Dict, Any
import logging

import pandas as pd
from tqdm import tqdm

# Optional imports
VLLM_AVAILABLE = False
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    logging.warning("vLLM not available. Install with: pip install vllm")

try:
    import json5
    JSON5_AVAILABLE = True
except ImportError:
    JSON5_AVAILABLE = False

# -------------------------
# Configuration
# -------------------------
DEFAULT_MODELS = [
    "microsoft/Phi-3.5-mini-instruct",
    "google/gemma-2-2b-it",
    "Qwen/Qwen2.5-3B-Instruct",
    "mistralai/Mistral-Nemo-Instruct-2407"
]

CACHE_PATH = "bias_detection_cache.json"
DEFAULT_OUTDIR = "results_by_model"
DEFAULT_RUNS = 3

# These names are used for CSV columns
BIAS_TYPES = [
    "Cultural Bias",
    "Gender Bias",
    "Confirmation Bias",
    "Rating Bias",
    "Genre Bias",
    "Recency Bias",
    "Writing/Author Bias"
]

BASE_COLUMNS = [
    'user_id', 'book_id', 'review_id', 'rating', 'review_text', 'date_added',
    'n_votes', 'n_comments', 'text_reviews_count_x', 'series', 'popular_shelves',
    'average_rating_x', 'similar_books', 'description', 'authors', 'num_pages',
    'edition_information', 'publication_year', 'ratings_count_x', 'title',
    'author_id', 'primary_genre', 'average_rating_y', 'text_reviews_count_y',
    'name', 'ratings_count_y', 'comment_cleaned', 'comment_length',
    'review_year', 'sentiment', 'word_count'
]

# Global vLLM engines cache
VLLM_ENGINES = {}

# -------------------------
# Few-shot multi-axis bias prompt (short but comprehensive)
# -------------------------

BASE_PROMPT = """Analyze the following book review for signs of BIASED THINKING. Determine if the review shows any of the specified biases.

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

CONFIDENCE rule (STRICT string values):
- "high": The model identifies 2 or more distinct bias types in the review.
- "medium": The model identifies exactly 1 bias type in the review.
- "low": No bias is detected.

RED-FLAG INDICATORS:
- Generalizations: "all X", "everyone", "no one", "these people"
- Identity-based judgments, stereotyping adjectives, attacking author instead of book
- Extreme ratings with no substantive reasoning, dismissing a whole genre
- Over-focus on ending/film adaptation/current events

AMBIGUITY RULE:
If the statement is vague or open to multiple interpretations, prefer NOT biased.

REQUIRED OUTPUT (JSON ONLY):
Respond with ONLY a valid JSON object in this exact format (no extra text):

{{
  "has_bias": true/false,
  "bias_types": ["Cultural Bias","Gender Bias","Confirmation Bias","Rating Bias","Genre Bias","Recency Bias","Writing/Author Bias"],
  "confidence": "high" or "medium" or "low",
  "explanation": "1-3 sentences explaining why you chose these bias types and this confidence, including at least one quoted phrase from the review."
}}

REVIEW (metadata + truncated comment):
{review_snippet}

Now output ONLY the JSON object described above.
"""

def build_prompt(review_row: Dict[str, Any]) -> str:
    """
    Build the full prompt for a single review row (dict-like).
    Uses review text + metadata, but truncates long fields to stay under context limits.
    """
    # Prefer cleaned comment, then review_text, then comment
    review_text = (
        review_row.get("comment_cleaned")
        or review_row.get("review_text")
        or review_row.get("comment")
        or ""
    )
    # Limit review text to ~250 words
    review_snippet = " ".join(str(review_text).split()[:250])

    def truncate_field(value, max_words=40):
        if value is None:
            return ""
        words = str(value).split()
        if len(words) <= max_words:
            return " ".join(words)
        return " ".join(words[:max_words]) + " ..."

    rating = review_row.get("rating", "")
    primary_genre = review_row.get("primary_genre", "")
    title = review_row.get("title", "")
    publication_year = review_row.get("publication_year", "")
    average_rating_y = review_row.get("average_rating_y", "")
    num_pages = review_row.get("num_pages", "")
    popular_shelves = truncate_field(review_row.get("popular_shelves", ""), max_words=25)
    description = truncate_field(review_row.get("description", ""), max_words=40)
    date_added = review_row.get("date_added", "")
    n_votes = review_row.get("n_votes", "")
    n_comments = review_row.get("n_comments", "")

    dynamic_block = f"""
REVIEW_TEXT: {review_snippet}

RATING: {rating}
GENRE: {primary_genre}
TITLE: {title}
PUBLICATION_YEAR: {publication_year}
AVERAGE_RATING: {average_rating_y}
NUM_PAGES: {num_pages}
POPULAR_SHELVES (truncated): {popular_shelves}
DESCRIPTION (truncated): {description}
DATE_ADDED: {date_added}
N_VOTES: {n_votes}
N_COMMENTS: {n_comments}

Respond with a single JSON object following the structure in the examples above.
<<JSON>>
"""

    return BASE_PROMPT + dynamic_block

# -------------------------
# vLLM High-Performance Inference
# -------------------------
def init_vllm_engine(model_name: str) -> LLM:
    """Initialize or reuse a vLLM engine for a given model."""
    if model_name in VLLM_ENGINES:
        return VLLM_ENGINES[model_name]

    logging.info(f"Initializing vLLM engine for {model_name}")
    engine = LLM(
        model=model_name,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        enforce_eager=True,
        disable_log_stats=True
    )
    VLLM_ENGINES[model_name] = engine
    return engine

def generate_vllm(model_name: str, prompt: str) -> str:
    """Generate with vLLM."""
    engine = init_vllm_engine(model_name)

    sampling_params = SamplingParams(
        temperature=0.1,   # low for consistency
        top_p=0.9,
        max_tokens=512,
        stop=["<<JSON>>", "</s>", "<|endoftext|>"],
        repetition_penalty=1.05
    )

    outputs = engine.generate([prompt], sampling_params)
    return outputs[0].outputs[0].text.strip()

# -------------------------
# Bulletproof JSON Extraction
# -------------------------

def normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize model output into a simple structure:
    {
      "has_bias": bool,
      "bias_types": [list of BIAS_TYPES active],
      "confidence": "low/medium/high",
      "explanation": "string"
    }

    Handles both:
    - Multi-axis JSON with keys like "cultural_bias", "rating_bias", etc.
    - Simple format with "has_bias" and "bias_types".
    """

    # Case 1: Simple format already
    if "has_bias" in result and "bias_types" in result:
        has_bias = bool(result.get("has_bias"))
        bias_types = result.get("bias_types") or []
        if not isinstance(bias_types, list):
            bias_types = []
        filtered = [bt for bt in bias_types if bt in BIAS_TYPES]
        has_bias = bool(filtered)
        out = {
            "has_bias": has_bias,
            "bias_types": filtered,
            "confidence": result.get("confidence", "low"),
            "explanation": result.get("explanation", "")
        }
        return out

    # Case 2: Multi-axis schema with keys like "cultural_bias"
    axis_key_map = {
        "Cultural Bias": "cultural_bias",
        "Gender Bias": "gender_bias",
        "Confirmation Bias": "confirmation_bias",
        "Rating Bias": "rating_bias",
        "Genre Bias": "genre_bias",
        "Recency Bias": "recency_bias",
        "Writing/Author Bias": "author_bias",
    }

    active_biases = []
    max_severity = 0
    reasons = []

    for label, key in axis_key_map.items():
        axis_data = result.get(key, {})
        if not isinstance(axis_data, dict):
            continue
        present = str(axis_data.get("present", "")).lower()
        severity = axis_data.get("severity", 0)
        try:
            severity = int(severity)
        except Exception:
            severity = 0

        if present == "yes":
            active_biases.append(label)
            if severity > max_severity:
                max_severity = severity

        reason = axis_data.get("reason", "")
        if isinstance(reason, str) and reason.strip():
            reasons.append(f"{label}: {reason.strip()}")

    # Decide confidence based on severity
    if max_severity >= 7:
        confidence = "high"
    elif max_severity >= 4:
        confidence = "medium"
    else:
        confidence = "low"

    overall_summary = result.get("overall_bias_summary", "")
    if not isinstance(overall_summary, str):
        overall_summary = ""

    if overall_summary.strip():
        explanation = overall_summary.strip()
    else:
        explanation = " ".join(reasons)[:500] if reasons else ""

    out = {
        "has_bias": bool(active_biases),
        "bias_types": [bt for bt in active_biases if bt in BIAS_TYPES],
        "confidence": confidence,
        "explanation": explanation
    }
    return out

def fallback_extraction(text: str) -> Dict[str, Any]:
    """
    Heuristic extraction when JSON parsing fails completely.
    We look for mentions of bias types or axis-like keys.
    """
    text_lower = text.lower()
    detected = []

    for bt in BIAS_TYPES:
        label_lower = bt.lower()
        key_like = label_lower.replace(" ", "_").replace("/", "_")
        if label_lower in text_lower or key_like in text_lower:
            detected.append(bt)

    confidence = "low"
    if "high" in text_lower:
        confidence = "high"
    elif "medium" in text_lower:
        confidence = "medium"

    explanation = text[:200] + "..." if len(text) > 200 else text

    return {
        "has_bias": bool(detected),
        "bias_types": detected,
        "confidence": confidence,
        "explanation": explanation
    }

def extract_json_bulletproof(response: str) -> Dict[str, Any]:
    """
    Try very hard to extract a JSON object from model output and normalize it.
    """
    if not response:
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": "No response"
        }

    candidate = None

    # Method 1: Try to use <<JSON>> markers if present
    json_match = re.search(r'<<JSON>>\s*(\{.*\})\s*$', response, re.DOTALL)
    if json_match:
        candidate = json_match.group(1)
    else:
        # Method 2: First balanced JSON object in the text
        start = response.find('{')
        if start != -1:
            depth = 0
            end = None
            for i, ch in enumerate(response[start:], start=start):
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end is not None:
                candidate = response[start:end]
            else:
                candidate = response[start:]
        else:
            # No '{' at all
            return fallback_extraction(response)

    candidate = html.unescape(candidate)
    candidate = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', candidate)

    # Try multiple parsing strategies
    attempts = []

    def try_json(s):
        try:
            return json.loads(s)
        except Exception as e:
            attempts.append(str(e))
            return None

    def try_json5_func(s):
        if not JSON5_AVAILABLE:
            return None
        try:
            return json5.loads(s)
        except Exception as e:
            attempts.append(str(e))
            return None

    parsed = try_json(candidate)
    if parsed is None:
        parsed = try_json5_func(candidate)
    if parsed is None:
        cleaned = re.sub(r',\s*([}\]])', r'\1', candidate)
        parsed = try_json(cleaned)
    if parsed is None:
        cleaned2 = candidate.replace("'", '"')
        parsed = try_json(cleaned2)

    if parsed is None or not isinstance(parsed, dict):
        logging.warning("All JSON parse attempts failed; falling back. Errors: %s", attempts)
        return fallback_extraction(response)

    return normalize_result(parsed)

# -------------------------
# Unified Detection
# -------------------------
def detect_bias_with_llm(review_row: Dict[str, Any], model: str) -> Dict[str, Any]:
    """
    Main detection function - vLLM preferred.
    Takes a dict-like row with review text + metadata.
    """
    prompt = build_prompt(review_row)

    try:
        if VLLM_AVAILABLE:
            response = generate_vllm(model, prompt)
        else:
            raise RuntimeError("vLLM unavailable in this environment")
    except Exception as e:
        logging.error(f"Generation failed for {model}: {e}")
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": f"Generation error: {str(e)}"
        }

    result = extract_json_bulletproof(response)
    return result

# -------------------------
# Core pipeline (optimized)
# -------------------------
def safe_model_name(model: str) -> str:
    return str(model).replace("/", "_").replace(":", "_").replace(".", "_")

def get_cache_key(text: str, model: str, run_idx: int) -> str:
    normalized = " ".join(str(text).split())
    return hashlib.sha256(f"{model}||run{run_idx}||{normalized}".encode()).hexdigest()

def make_run_columns(run_idx: int):
    cols = [f"timestamp_run{run_idx}", f"has_bias_run{run_idx}"]
    for bt in BIAS_TYPES:
        safe_bt = bt.replace(" ", "_").replace("/", "_")
        cols.append(f"{safe_bt}_run{run_idx}")
    cols.extend([
        f"total_bias_detections_run{run_idx}",
        f"confidence_run{run_idx}",
        f"explanation_run{run_idx}"
    ])
    return cols

def ensure_base_fields(row: pd.Series) -> dict:
    """
    Ensure all base fields are present; compute comment, lengths, etc.
    """
    out = {col: row.get(col, "") for col in BASE_COLUMNS}
    text = str(row.get("comment", row.get("comment_cleaned", row.get("review_text", ""))) or "")
    out.update({
        "comment": text,
        "comment_length": int(row.get("comment_length", len(text))),
        "word_count": len(text.split()),
        "review_year": str(row.get("review_year", "")) or (
            str(row.get("date_added", ""))[:4] if str(row.get("date_added", "")).isdigit() else ""
        )
    })
    return out

def process_reviews(input_csv: str, models: list, runs: int, outdir: str,
                    sample: int = None, use_cache: bool = True):
    df = pd.read_csv(input_csv)
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)

    cache = {}
    if use_cache and os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    Path(outdir).mkdir(exist_ok=True)

    for model in models:
        logging.info(f"Processing model: {model}")
        model_safe = safe_model_name(model)
        rows = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc=model_safe):
            base = ensure_base_fields(row)
            row_dict = OrderedDict(base)

            cache_text = base.get("comment_cleaned") or base.get("comment", "")

            for run_idx in range(1, runs + 1):
                cache_key = get_cache_key(cache_text, model, run_idx)
                if use_cache and cache_key in cache:
                    result = cache[cache_key]
                else:
                    result = detect_bias_with_llm(base, model)
                    if use_cache:
                        cache[cache_key] = result

                ts = datetime.now().isoformat()
                row_dict[f"timestamp_run{run_idx}"] = ts
                row_dict[f"has_bias_run{run_idx}"] = 1 if result.get("has_bias") else 0
                row_dict[f"total_bias_detections_run{run_idx}"] = len(result.get("bias_types", []))
                row_dict[f"confidence_run{run_idx}"] = result.get("confidence", "low")
                row_dict[f"explanation_run{run_idx}"] = str(result.get("explanation", ""))[:500]

                for bt in BIAS_TYPES:
                    safe_bt = bt.replace(" ", "_").replace("/", "_")
                    row_dict[f"{safe_bt}_run{run_idx}"] = 1 if bt in result.get("bias_types", []) else 0

            row_dict["review_id"] = idx
            rows.append(row_dict)

        all_cols = ["review_id"] + BASE_COLUMNS
        for r in range(1, runs + 1):
            all_cols.extend(make_run_columns(r))

        out_df = pd.DataFrame(rows)
        all_cols = [c for c in all_cols if c in out_df.columns] + \
                   [c for c in out_df.columns if c not in all_cols]

        out_path = Path(outdir) / f"{model_safe}_results.csv"
        out_df.to_csv(out_path, index=False)
        logging.info(f"Saved {model} → {out_path} ({len(rows)} rows)")

    if use_cache:
        with open(CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="GPU-accelerated multi-axis bias detection for book reviews")
    parser.add_argument("input_csv", help="CSV with reviews")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    process_reviews(
        args.input_csv,
        args.models,
        args.runs,
        args.outdir,
        args.sample,
        not args.no_cache
    )

if __name__ == "__main__":
    main()
