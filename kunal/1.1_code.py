#!/usr/bin/env python3
"""
Bias detection pipeline with mathematically-grounded confidence.

This script:
- Reads reviews from a CSV (expects columns described below).
- For each review, asks an LLM (vLLM if available) to return structured per-bias severity/polarity,
  OR uses a deterministic rule-based fallback if vLLM isn't installed or fails.
- Computes a numeric confidence in [-1, 1] using the exact algorithm you supplied.
- Saves per-run outputs (has_bias, bias_types, numeric confidence, explanation) to CSV.

IMPORTANT:
- The prompt used to query the model (the bias definitions + decision rules + numeric algorithm)
  is preserved exactly as before (per your request).
- This file has inline comments explaining how to add extra dataset columns to the output if desired.

Expected input CSV column names (per your message):
  book_name, genres, date, rating, likes, comment_cleaned, comment_length, review_year, sentiment, word_count

Usage:
    python bias_detection_numeric_confidence.py reviews.csv \
        --models auto \
        --runs 2 --outdir results --sample 50

Notes:
- If vLLM is installed and a model name is provided, the script will attempt to use it.
- If vLLM is not available or the model generation fails, a conservative rule-based fallback will produce structured output.
- The script enforces the JSON schema described in your specification and computes numeric confidence exactly.
"""

import argparse
import json
import logging
import os
import re
import html
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

import pandas as pd
from tqdm import tqdm

# Optional dependency: vLLM
VLLM_AVAILABLE = False
try:
    from vllm import LLM, SamplingParams  # type: ignore
    VLLM_AVAILABLE = True
except Exception:
    VLLM_AVAILABLE = False

# Optional dependency: json5 (tolerant parser)
JSON5_AVAILABLE = False
try:
    import json5  # type: ignore
    JSON5_AVAILABLE = True
except Exception:
    JSON5_AVAILABLE = False

# -------------------------
# Config / Constants
# -------------------------
# Bias internal keys (must match the prompt / expected JSON keys)
BIAS_KEYS = [
    "Cultural_Bias",
    "Gender_Bias",
    "Confirmation_Bias",
    "Rating_Bias",
    "Genre_Bias",
    "Recency_Bias",
    "Writing_Author_Bias"
]

# Human-readable labels used for "bias_types" in the final output
BIAS_LABELS_FOR_OUTPUT = [
    "Cultural Bias",
    "Gender Bias",
    "Confirmation Bias",
    "Rating Bias",
    "Genre Bias",
    "Recency Bias",
    "Writing/Author Bias"
]

CACHE_PATH = "bias_detection_cache_numeric.json"
DEFAULT_RUNS = 3
DEFAULT_OUTDIR = "results_by_model"
DEFAULT_MODELS = ["auto"]  # "auto" => fallback-only (no vLLM calls by default)
ALPHA = 0.5  # rating influence factor (per your spec)

# -------------------------
# Prompt builder (kept as requested; do NOT alter)
# -------------------------
def build_prompt(review_text: str, rating: Optional[float]) -> str:
    """
    Build the prompt that requests the model to output the structured JSON
    with per-bias severity, polarity, and evidence. This prompt follows your
    required definitions and computation instructions exactly.
    """
    rating_info = f'RATING: {rating}' if rating is not None else "RATING: unknown"
    snippet = " ".join(str(review_text).split()[:1200])
    # The prompt exactly matches the user's required definitions and computation instructions.
    prompt = f"""
Analyze the following book review for signs of BIASED THINKING. Use the exact BIAS DEFINITIONS and DECISION RULES provided.

BIAS DEFINITIONS:
- Cultural Bias: Prejudice, stereotypes, or value judgments about a culture, nationality, ethnicity, religion, or region.
  Example: "Westerners are all shallow".
- Gender Bias: Assumptions or stereotypes based on gender or gender roles.
  Example: "women are too emotional to write serious books".
- Confirmation Bias: The reviewer ignores contrary evidence and only accepts parts that confirm prior beliefs.
- Rating Bias: Very high/low rating supported by hype/author-fame/emotion rather than content-based reasoning.
- Genre Bias: Judging the book primarily because of its genre rather than its content.
- Recency Bias: Over-focus on the ending, a recent adaptation, or recent events, ignoring the rest.
- Writing/Author Bias: Focus mainly on the author's identity, reputation, or writing style rather than content.

DECISION RULES (follow them exactly):
- "has_bias" true ONLY if at least one bias severity > 0.
- For each bias, provide:
    - severity: integer 0..10 (0 = no sign, 10 = very strong/repeated)
    - polarity: -1 (bias attacks the book), 0 (neutral/ambiguous), +1 (bias favors/excuses the book)
    - evidence: short quoted snippet or paraphrase (or empty "")
- The JSON must include keys exactly (case sensitive):
  Cultural_Bias, Gender_Bias, Confirmation_Bias, Rating_Bias,
  Genre_Bias, Recency_Bias, Writing_Author_Bias,
  short_explanation, raw_confidence_hint

Compute a numeric confidence in [-1,1] yourself if you want and place it in raw_confidence_hint (optional).
BUT the pipeline code will compute final numeric confidence using the per-bias severity/polarity and the rating.

OUTPUT: Return ONLY a single JSON object (no commentary). Follow this example structure exactly:

{{
  "Cultural_Bias": {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "Gender_Bias":  {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "Confirmation_Bias": {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "Rating_Bias": {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "Genre_Bias": {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "Recency_Bias": {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "Writing_Author_Bias": {{ "severity": 0, "polarity": 0, "evidence": "" }},
  "short_explanation": "One or two sentences summarizing why these severities/polarities were chosen.",
  "raw_confidence_hint": 0.0
}}

Now analyze the REVIEW below.

{rating_info}
REVIEW: {snippet}
"""
    return prompt

# -------------------------
# vLLM utilities
# -------------------------
VLLM_ENGINES: Dict[str, Any] = {}

def init_vllm_engine(model_name: str):
    """Initialize and cache a vLLM engine instance. Minimal parameters used to improve compatibility."""
    if model_name in VLLM_ENGINES:
        return VLLM_ENGINES[model_name]
    logging.info(f"Initializing vLLM engine: {model_name}")
    engine = LLM(model=model_name, trust_remote_code=True)
    VLLM_ENGINES[model_name] = engine
    return engine

def generate_with_vllm(model_name: str, prompt: str, max_tokens: int = 1024) -> str:
    """Generate text using vLLM. Caller should handle exceptions if model fails."""
    engine = init_vllm_engine(model_name)
    sampling = SamplingParams(temperature=0.0, top_p=0.95, max_tokens=max_tokens)
    outputs = engine.generate([prompt], sampling)
    # Try to robustly extract the text content from the outputs structure
    try:
        text = outputs[0].outputs[0].text
    except Exception:
        text = str(outputs)
    return text

# -------------------------
# JSON extraction & normalization
# -------------------------
def find_first_json_block(text: str) -> Optional[str]:
    """Find and return first balanced JSON object substring in `text` (or None)."""
    if not text:
        return None
    start = text.find('{')
    if start == -1:
        return None
    depth = 0
    end = None
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = idx
                break
    if end is None:
        return None
    return text[start:end+1]

def parse_json_flexible(candidate: str) -> Optional[Dict[str, Any]]:
    """
    Try multiple parsing strategies: json, json5 (if available), then tolerant fixes (single quotes/trailing commas).
    Returns a dict or None.
    """
    if not candidate:
        return None
    candidate = html.unescape(candidate)
    candidate = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', candidate)
    parsers = []
    parsers.append(lambda x: json.loads(x))
    if JSON5_AVAILABLE:
        parsers.append(lambda x: json5.loads(x))
    # Tolerant parser: convert single quotes to double and remove trailing commas
    def tolerant_parse(x):
        t = re.sub(r":\s*'([^']*)'", r': "\1"', x)
        t = re.sub(r",\s*([}\]])", r"\1", t)
        return json.loads(t)
    parsers.append(tolerant_parse)
    for p in parsers:
        try:
            return p(candidate)
        except Exception:
            continue
    return None

def normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure the parsed model result (or fallback heuristic) contains the expected keys,
    with typed `severity` (int 0..10), `polarity` (-1/0/1) and `evidence` (str).
    Also ensures a `short_explanation` and optional `raw_confidence_hint`.
    Finally, computes `has_bias` boolean (True if any severity > 0).
    """
    out: Dict[str, Any] = {}
    for k in BIAS_KEYS:
        entry = {"severity": 0, "polarity": 0, "evidence": ""}
        raw = result.get(k) if isinstance(result, dict) else None
        if isinstance(raw, dict):
            # severity may be numeric or string number; coerce safely
            try:
                sev = int(float(raw.get("severity", 0)))
            except Exception:
                sev = 0
            try:
                pol = int(float(raw.get("polarity", 0)))
            except Exception:
                pol = 0
            ev = str(raw.get("evidence", "") or "")
            # clamp values
            sev = max(0, min(10, sev))
            pol = 1 if pol > 0 else (-1 if pol < 0 else 0)
            entry = {"severity": sev, "polarity": pol, "evidence": ev}
        out[k] = entry
    out["short_explanation"] = str(result.get("short_explanation", "")) if isinstance(result, dict) else ""
    raw_hint = result.get("raw_confidence_hint") if isinstance(result, dict) else None
    try:
        out["raw_confidence_hint"] = float(raw_hint) if raw_hint is not None else None
    except Exception:
        out["raw_confidence_hint"] = None
    out["has_bias"] = any(out[k]["severity"] > 0 for k in BIAS_KEYS)
    return out

# -------------------------
# Numeric confidence computation (exact algorithm)
# -------------------------
def compute_numeric_confidence(normalized_result: Dict[str, Any], rating_value: Optional[float]) -> float:
    """
    Implements exact algorithm from your spec:
      - s_rating: derived from rating ( >3.5 => +1, <2.5 => -1, otherwise 0 )
      - For each bias: p_i (polarity), v_i (severity 0..10 => s_i in [0,1])
      - w_i = 1 + alpha * s_rating
      - R = sum(p_i * s_i * w_i)
      - raw_score = R / sum(w_i), clamped to [-1,1]
      - Special case: if all v_i==0 => confidence=0
    """
    # s_rating
    if rating_value is None:
        s_rating = 0
    else:
        try:
            r = float(rating_value)
            if r > 3.5:
                s_rating = 1
            elif r < 2.5:
                s_rating = -1
            else:
                s_rating = 0
        except Exception:
            s_rating = 0

    alpha = ALPHA
    R = 0.0
    denom = 0.0
    for k in BIAS_KEYS:
        v_i = normalized_result[k]["severity"]
        p_i = normalized_result[k]["polarity"]
        s_i = float(v_i) / 10.0
        w_i = 1.0 + alpha * s_rating
        R += p_i * s_i * w_i
        denom += w_i
    raw_score = R / denom if denom != 0 else 0.0
    # clamp
    raw_score = max(-1.0, min(1.0, raw_score))
    # special-case: if every severity == 0, return 0 and ensure has_bias False
    if all(normalized_result[k]["severity"] == 0 for k in BIAS_KEYS):
        raw_score = 0.0
    return raw_score

# -------------------------
# Deterministic rule-based fallback extractor
# (used when vLLM is unavailable or fails)
# -------------------------
def rule_based_extraction(review_text: str) -> Dict[str, Any]:
    """
    Conservative heuristic to detect obvious bias signals.
    This is intentionally simple: it looks for key phrases and assigns moderate severities.
    The heuristic returns the same per-bias dict shape expected from the model.
    """
    text = str(review_text or "").lower()
    res: Dict[str, Any] = {}

    def contains_any(phrases: List[str]) -> bool:
        return any(p in text for p in phrases)

    # Cultural bias detection heuristics
    cult_phrases = ["indian culture", "westerners", "foreign authors", "can't understand", "backward", "third world"]
    cult_sev = 6 if contains_any(cult_phrases) else 0
    cult_pol = -1 if cult_sev > 0 else 0
    res["Cultural_Bias"] = {"severity": cult_sev, "polarity": cult_pol, "evidence": ""}

    # Gender bias heuristics
    gender_phrases = ["women are", "men are", "too emotional", "not fit to", "women can't", "men can't", "women shouldn't"]
    gen_sev = 6 if contains_any(gender_phrases) else 0
    gen_pol = -1 if gen_sev > 0 else 0
    res["Gender_Bias"] = {"severity": gen_sev, "polarity": gen_pol, "evidence": ""}

    # Confirmation bias heuristics
    conf_phrases = ["proves what i knew", "nothing in this book changed", "i always knew", "didn't change my mind", "without finishing"]
    conf_sev = 7 if contains_any(conf_phrases) or re.search(r"\bgive(?:s|d)? it \d+ stars without finishing\b", text) else 0
    conf_pol = -1 if conf_sev > 0 else 0
    res["Confirmation_Bias"] = {"severity": conf_sev, "polarity": conf_pol, "evidence": ""}

    # Rating bias heuristics (extreme rating or fame-based reason)
    rating_sev = 0
    rating_pol = 0
    if re.search(r"\b5\s?\*|\bfive star|\b1\s?\*|\bone star\b", text):
        rating_sev = 6
        if re.search(r"always give.*5|worth|masterpiece|brilliant", text):
            rating_pol = 1
        else:
            # if context shows negativity, assume -1, else -1 by default for extreme unexplained rating
            rating_pol = -1
    if "because the author is famous" in text or "won the prize" in text or "won a prize" in text:
        rating_sev = max(rating_sev, 6)
        rating_pol = 1 if "great" in text or "deserved" in text else rating_pol or -1
    res["Rating_Bias"] = {"severity": rating_sev, "polarity": rating_pol, "evidence": ""}

    # Genre bias heuristics
    genre_sev = 7 if re.search(r"\bit's (romance|ya|young-adult|fantasy|sci-?fi) (so|therefore) (?:trash|shallow|predictable)", text) else 0
    genre_pol = -1 if genre_sev > 0 else 0
    res["Genre_Bias"] = {"severity": genre_sev, "polarity": genre_pol, "evidence": ""}

    # Recency bias heuristics
    recency_sev = 6 if re.search(r"(ending|last chapter|film adaptation|adaptation|recent hype|recently released|just watched the show)", text) else 0
    recency_pol = -1 if recency_sev > 0 and "bad" in text else (1 if recency_sev > 0 and "great" in text else 0)
    res["Recency_Bias"] = {"severity": recency_sev, "polarity": recency_pol, "evidence": ""}

    # Writing/Author bias heuristics
    wa_sev = 6 if re.search(r"(hate the author|love the author|author is terrible|author is brilliant|writing style is|uses slang)", text) else 0
    wa_pol = -1 if wa_sev > 0 and re.search(r"(hate|terrible|trash|not serious)", text) else (1 if wa_sev > 0 and re.search(r"(love|brilliant|masterful|genius)", text) else 0)
    res["Writing_Author_Bias"] = {"severity": wa_sev, "polarity": wa_pol, "evidence": ""}

    active = [k for k in BIAS_KEYS if res[k]["severity"] > 0]
    res["short_explanation"] = "Detected biases: " + ", ".join(active) + "." if active else "No clear bias indicators found by heuristic."
    res["raw_confidence_hint"] = None
    return res

# -------------------------
# Orchestration: model parse or fallback
# -------------------------
def extract_structured_from_model_output(model_output: str) -> Optional[Dict[str, Any]]:
    """Try to extract the first JSON block and parse it with tolerant parsers."""
    candidate = find_first_json_block(model_output)
    if candidate is None:
        return None
    parsed = parse_json_flexible(candidate)
    return parsed

def detect_bias_for_review(review_text: str, rating: Optional[float], model: str = "auto") -> Dict[str, Any]:
    """
    Primary detection function:
    - If model != "auto" and vLLM is available, attempt to use it.
    - If generation/parsing fails or model == "auto", use the deterministic fallback.
    - Returns a normalized dict with per-bias severity/polarity/evidence and short_explanation.
    """
    # Attempt model-based extraction if requested and available
    if model != "auto" and VLLM_AVAILABLE:
        try:
            prompt = build_prompt(review_text, rating)
            model_output = generate_with_vllm(model, prompt, max_tokens=1024)
            parsed = extract_structured_from_model_output(model_output)
            if parsed:
                normalized = normalize_result(parsed)
                # Accept model output if it contains any non-zero severity OR an explanation
                if any(normalized[k]["severity"] > 0 for k in BIAS_KEYS) or normalized.get("short_explanation"):
                    return normalized
        except Exception as e:
            logging.warning(f"vLLM generation/parsing failed for model {model}: {e}")

    # Always fall back to rule-based extraction (conservative)
    heuristic = rule_based_extraction(review_text)
    normalized = normalize_result(heuristic)
    return normalized

# -------------------------
# CSV processing pipeline
# -------------------------
def safe_model_name(model: str) -> str:
    return model.replace("/", "_").replace(":", "_").replace(".", "_")

def make_run_columns(run_idx: int):
    """Return list of column names created for a single run."""
    cols = [f"timestamp_run{run_idx}", f"has_bias_run{run_idx}"]
    for bt in BIAS_KEYS:
        safe_bt = bt
        cols.append(f"{safe_bt}_run{run_idx}")
    cols.extend([f"total_bias_detections_run{run_idx}", f"confidence_run{run_idx}", f"explanation_run{run_idx}"])
    return cols

def process_reviews(
    input_csv: str,
    # default columns from your dataset:
    comment_col: str,
    rating_col: Optional[str],
    models: List[str],
    runs: int,
    outdir: str,
    sample: Optional[int],
    use_cache: bool
):
    """
    Read input CSV, iterate reviews, detect biases with given models and runs,
    and write per-model CSV outputs to `outdir`.
    """
    df = pd.read_csv(input_csv)

    # Allow sampling for quick tests
    if sample is not None:
        df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)

    # Ensure required columns exist
    required_cols = [comment_col]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Required column '{c}' not found in input CSV. Available columns: {list(df.columns)}")

    if rating_col is not None and rating_col not in df.columns:
        logging.warning(f"Rating column '{rating_col}' not found in CSV; ratings will be treated as unknown.")
        rating_col = None

    # Load cache if desired
    cache = {}
    if use_cache and os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r") as fh:
                cache = json.load(fh)
        except Exception:
            cache = {}

    Path(outdir).mkdir(parents=True, exist_ok=True)

    for model in models:
        model_safe = safe_model_name(model)
        logging.info(f"Processing model: {model} (runs={runs})")
        rows = []

        # Iterate reviews
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=model_safe):
            # Collect base fields from your dataset to include in output. These were the columns you listed.
            # If you want to add additional dataset columns to the output later, include them here (see comment below).
            base_row = {
                "review_id": int(idx),
                "book_name": row.get("book_name", ""),
                "genres": row.get("genres", ""),
                "date": row.get("date", ""),
                "rating": None,
                "likes": row.get("likes", ""),
                "comment_cleaned": row.get("comment_cleaned", ""),
                "comment_length": row.get("comment_length", ""),
                "review_year": row.get("review_year", ""),
                "sentiment": row.get("sentiment", ""),
                "word_count": row.get("word_count", "")
            }

            # If rating column is present, coerce to float (else None)
            if rating_col:
                try:
                    base_row["rating"] = float(row.get(rating_col))
                except Exception:
                    base_row["rating"] = None

            # NOTE: If you want to add extra columns from the input CSV into the output CSV:
            #  - add the key:value pair to the `base_row` dict above, e.g. "publisher": row.get("publisher", "")
            #  - also ensure the column name is included when constructing `all_cols` later (the code already
            #    collects base_row keys so it will appear automatically). Keep names unique.
            #
            # This is the recommended, minimal change required to include more dataset columns.

            row_dict = dict(base_row)  # start building output row dict

            # Run detection multiple times (for robustness / averaging)
            for run_idx in range(1, runs + 1):
                cache_key = hashlib.sha256(f"{model}||run{run_idx}||{str(base_row.get('comment_cleaned',''))}".encode()).hexdigest()
                if use_cache and cache_key in cache:
                    normalized = cache[cache_key]
                else:
                    normalized = detect_bias_for_review(str(base_row.get("comment_cleaned", "")), base_row.get("rating"), model=model)
                    # Persist normalized structure into cache (best-effort)
                    if use_cache:
                        try:
                            cache[cache_key] = normalized
                        except Exception:
                            pass

                numeric_conf = compute_numeric_confidence(normalized, base_row.get("rating"))
                has_bias_flag = bool(normalized.get("has_bias", False))

                # Compose explanation: normalized short_explanation plus computation note
                explanation = normalized.get("short_explanation", "") or ""
                explanation_comp = f"{explanation} (computed from per-bias severities normalized and weighted by rating sentiment)."

                # Populate run-specific columns
                ts = datetime.utcnow().isoformat() + "Z"
                row_dict[f"timestamp_run{run_idx}"] = ts
                row_dict[f"has_bias_run{run_idx}"] = 1 if has_bias_flag else 0
                total_detections = sum(1 for k in BIAS_KEYS if normalized[k]["severity"] > 0)
                row_dict[f"total_bias_detections_run{run_idx}"] = total_detections
                row_dict[f"confidence_run{run_idx}"] = numeric_conf
                row_dict[f"explanation_run{run_idx}"] = explanation_comp[:500]

                # Per-bias 0/1 columns for this run
                for k in BIAS_KEYS:
                    colname = f"{k}_run{run_idx}"
                    row_dict[colname] = 1 if normalized[k]["severity"] > 0 else 0

            rows.append(row_dict)

        # Build DataFrame columns: start with base_row keys, then run-specific columns and per-bias columns
        if len(rows) == 0:
            logging.warning(f"No rows to write for model {model}; skipping.")
            continue

        # Collect base columns from the first row (ensures added input columns are preserved)
        base_cols = [c for c in rows[0].keys() if not re.match(r".*_run\d+$", c)]
        all_cols = []
        # Ensure a stable ordering: review_id, book_name, genres, date, rating, likes, comment_cleaned, comment_length, review_year, sentiment, word_count
        preferred_order = ["review_id", "book_name", "genres", "date", "rating", "likes", "comment_cleaned", "comment_length", "review_year", "sentiment", "word_count"]
        for c in preferred_order:
            if c in base_cols and c not in all_cols:
                all_cols.append(c)
        # Add any other base cols (in case user added extra columns to base_row)
        for c in base_cols:
            if c not in all_cols:
                all_cols.append(c)

        # Add run-specific columns and per-bias columns
        for r in range(1, runs + 1):
            for c in make_run_columns(r):
                if c not in all_cols:
                    all_cols.append(c)
            for k in BIAS_KEYS:
                colk = f"{k}_run{r}"
                if colk not in all_cols:
                    all_cols.append(colk)

        out_df = pd.DataFrame(rows, columns=all_cols)
        out_path = Path(outdir) / f"{model_safe}_results.csv"
        out_df.to_csv(out_path, index=False)
        logging.info(f"Wrote results to {out_path} ({len(rows)} rows)")

    # Save cache back to disk
    if use_cache:
        try:
            with open(CACHE_PATH, "w") as fh:
                json.dump(cache, fh, indent=2)
        except Exception:
            logging.warning("Failed to write cache file.")

# -------------------------
# CLI entrypoint
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="Bias detection with numeric confidence [-1,1].")
    parser.add_argument("input_csv", help="CSV file containing reviews (must include at least the comment column).")
    # Set defaults to your provided dataset column names:
    parser.add_argument("--comment-col", default="comment_cleaned", help="Column name with cleaned review text (default: comment_cleaned)")
    parser.add_argument("--rating-col", default="rating", help="Column name for rating (default: rating). Optional.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model names to use (use 'auto' for fallback-only). If vLLM installed, provide model string(s).")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Number of runs per review per model")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory")
    parser.add_argument("--sample", type=int, default=None, help="Sample N reviews for quick testing")
    parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")

    use_cache = not args.no_cache
    process_reviews(
        args.input_csv,
        comment_col=args.comment_col,
        rating_col=args.rating_col if args.rating_col else None,
        models=args.models,
        runs=args.runs,
        outdir=args.outdir,
        sample=args.sample,
        use_cache=use_cache
    )

if __name__ == "__main__":
    main()
