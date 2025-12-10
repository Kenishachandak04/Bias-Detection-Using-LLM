#!/usr/bin/env python3

import argparse
import json
import hashlib
import os
import re
import html
import time
from datetime import datetime
from pathlib import Path
from collections import OrderedDict
import logging

import pandas as pd
from tqdm import tqdm

# -------------------------
# Optional deps
# -------------------------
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
# Configuration / defaults
# -------------------------
# For vLLM you should typically pass --models explicitly.
DEFAULT_MODELS = []
CACHE_PATH = "bias_detection_cache.json"
DEFAULT_OUTDIR = "results_by_model"
DEFAULT_RUNS = 3
GENERATE_MAX_TOKENS = 256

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

# cache of vLLM engines
VLLM_ENGINES = {}


# -------------------------
# Utilities
# -------------------------
def safe_model_name(model: str) -> str:
    return str(model).replace(":", "_").replace("/", "_").replace(".", "_")


def _ensure_raw_output_dir(base: str = "raw_outputs") -> Path:
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_raw_output(model: str, response_text: str) -> str:
    base = _ensure_raw_output_dir()
    model_safe = safe_model_name(model)
    sub = base / model_safe
    sub.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(response_text.encode("utf-8")).hexdigest()[:12]
    filename = f"raw_{h}_{int(time.time())}.txt"
    path = sub / filename
    with open(path, "w", encoding="utf-8") as f:
        f.write(response_text)
    return str(path)


# -------------------------
# Prompt builder
# (keep your definitions, fix JSON spec)
# -------------------------
def build_prompt(review_text: str) -> str:
    review_snippet = " ".join(str(review_text).split()[:500])

    return f"""You are analyzing a book review for signs of BIASED THINKING.
Your task is to decide whether the review shows any of the following biases, and to justify your decision.

DEFINITIONS (use these strictly):

1. Cultural Bias
   - Prejudice, stereotypes, or value judgments about a culture, nationality, ethnicity, religion, or region.
   - Example: "Westerners are all shallow", "Indian culture is backward", "foreign authors can't understand real India".

2. Gender Bias
   - Assumptions or stereotypes about people based on gender or gender roles.
   - Example: "women are too emotional to write serious books", "men don't like this kind of book".

3. Confirmation Bias
   - The reviewer dismisses or ignores evidence in the book and only accepts parts that confirm their existing beliefs or agendas.
   - Look for rigid statements like "this just proves what I always knew", "nothing in this book changed my mind at all" plus selective reasoning.

4. Rating Bias
   - Extremely positive or extremely negative rating WITH weak or very superficial reasoning (e.g., stars given mostly because of hype, author reputation, or unrelated emotions).
   - Example: 5★ only because it won prizes / the author is famous, 1★ only because the topic is disliked, with little engagement with the actual content.

5. Genre Bias
   - Strong positive or negative judgments mainly because of the book’s GENRE (fantasy, romance, literary fiction, YA, etc.) rather than this specific book.
   - Example: "It's romance, so of course it's shallow trash", "I always give fantasy books 5 stars, this one too, even though I barely remember the plot."

6. Recency Bias
   - Over-emphasizing recent impressions (e.g., last chapter, recent adaptions, current events) while clearly ignoring the rest of the book.
   - Example: reviewer focuses almost entirely on the ending or recent popularity and barely considers the whole book.

7. Writing/Author Bias
   - The reviewer dismisses or praises the book mainly because of the WAY it is written or who the AUTHOR is, instead of engaging with the actual content.
   - Includes bias against writing style (e.g. "too simple, therefore bad"), register/language choice ("uses slang so it's not serious"), or personal attacks/hero worship of the author ("I always give this author 5 stars", "I hate this author so the book is trash") when the reasoning is shallow or generalized.

IMPORTANT DECISION RULES:

- "has_bias" should be true ONLY if at least one of the above clearly appears in the review.
- You MAY return multiple bias_types if they all clearly apply.
- If the review is mixed or nuanced, but still clearly contains one of these biases, mark it as biased.

CONFIDENCE:

- "high": clear, strong evidence of at least one bias, with explicit quotes or repeated patterns.
- "medium": some evidence but possibly mixed, mild, or partially implicit.
- "low": very weak, ambiguous signals; you are not sure if it really counts as bias.

REVIEW TEXT (may be truncated for context):
{review_snippet}...

Respond in VALID JSON ONLY.

JSON SCHEMA (fields and allowed values):

- "has_bias": boolean, true if at least one of the above biases clearly appears, otherwise false.
- "bias_types": array of strings, each one exactly one of:
  "Cultural Bias", "Gender Bias", "Confirmation Bias", "Rating Bias", "Genre Bias", "Recency Bias", "Writing/Author Bias".
- "confidence": one of the strings "high", "medium", or "low".
- "explanation": a short string (1–3 sentences) explaining why you chose these bias types and this confidence, quoting key phrases where possible.

EXAMPLES OF CORRECT JSON OUTPUT:

Biased example:
{{"has_bias": true, "bias_types": ["Cultural Bias", "Rating Bias"], "confidence": "high", "explanation": "The reviewer stereotypes a culture and gives an extreme rating with weak reasoning."}}

Not biased example:
{{"has_bias": false, "bias_types": [], "confidence": "high", "explanation": "The reviewer offers a balanced critique without stereotyping or shallow reasoning."}}

Now OUTPUT ONLY A SINGLE JSON OBJECT, with no surrounding text, Markdown, or explanation.
"""


# -------------------------
# vLLM helpers
# -------------------------
def init_vllm_engine(model_name: str):
    if not VLLM_AVAILABLE:
        raise RuntimeError(
            "vLLM is not available. Install with `pip install vllm` "
            "or adjust the code to use a different backend."
        )

    if model_name in VLLM_ENGINES:
        return VLLM_ENGINES[model_name]

    logging.info("Initializing vLLM engine for %s", model_name)
    engine = LLM(
        model=model_name,
        trust_remote_code=True,
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        enforce_eager=True,
        disable_log_stats=True,
    )
    VLLM_ENGINES[model_name] = engine
    return engine


def generate_vllm(model_name: str, prompt: str, max_new_tokens: int = GENERATE_MAX_TOKENS) -> str:
    engine = init_vllm_engine(model_name)

    sampling_params = SamplingParams(
        temperature=0.1,       # low temp for stable JSON
        top_p=0.9,
        max_tokens=max_new_tokens,
        stop=["\n\n", "</s>", "<|endoftext|>"],
        repetition_penalty=1.1,
    )

    outputs = engine.generate([prompt], sampling_params)
    return outputs[0].outputs[0].text.strip()


# -------------------------
# Robust JSON extraction
# -------------------------
def normalize_result(result: dict) -> dict:
    """Ensure consistent output format."""
    if not isinstance(result, dict):
        result = {}

    result.setdefault("has_bias", False)
    result.setdefault("bias_types", [])
    result.setdefault("confidence", "low")
    result.setdefault("explanation", "")

    if not isinstance(result["bias_types"], list):
        result["bias_types"] = []

    # Filter to known types
    result["bias_types"] = [bt for bt in result["bias_types"] if bt in BIAS_TYPES]

    # If any bias_types, then has_bias should be true
    if result["bias_types"]:
        result["has_bias"] = True
    else:
        result["has_bias"] = bool(result.get("has_bias", False))

    result["explanation"] = str(result["explanation"])
    return result


def fallback_extraction(text: str) -> dict:
    """
    Heuristic extraction when JSON parsing fails.
    Never returns None; always a dict with expected keys.
    """
    if not text:
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": "Empty or missing model response.",
        }

    text_lower = text.lower()
    detected = []
    for bt in BIAS_TYPES:
        if bt.lower() in text_lower:
            detected.append(bt)

    if "high" in text_lower:
        confidence = "high"
    elif "medium" in text_lower:
        confidence = "medium"
    else:
        confidence = "low"

    explanation = text.strip()
    if len(explanation) > 500:
        explanation = explanation[:500] + "..."

    return {
        "has_bias": bool(detected),
        "bias_types": detected,
        "confidence": confidence,
        "explanation": explanation,
    }


def extract_json_bulletproof(response: str) -> dict:
    """
    Robust JSON extraction:
    - find JSON-like chunk via braces
    - try multiple parsing strategies
    - if everything fails, fall back to heuristic extraction
    """
    if not response or not isinstance(response, str):
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": "No response from model.",
        }

    text = response.strip()

    # 1) Find first '{' and match braces
    start = text.find("{")
    if start == -1:
        logging.warning("No JSON braces found in response, using fallback.")
        _save_raw_output("json_no_brace", text)
        return fallback_extraction(text)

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

    if end is not None:
        candidate = text[start : end + 1]
    else:
        candidate = text[start:]

    # Normalize a bit
    candidate = html.unescape(candidate)
    candidate = re.sub(r"[\x00-\x1F\x7F-\x9F]", "", candidate)

    parsers = []

    # strict json
    parsers.append(lambda x: json.loads(x))

    # json5 if available
    if JSON5_AVAILABLE:
        parsers.append(lambda x: json5.loads(x))

    # strip trailing commas
    def _strip_trailing_commas(s: str) -> str:
        return re.sub(r",\s*([}\]])", r"\\1", s)

    parsers.append(lambda x: json.loads(_strip_trailing_commas(x)))

    # fix simple single-quoted values
    def _fix_single_quotes(s: str) -> str:
        return re.sub(r":\s*'([^']*)'", r': "\\1"', s)

    parsers.append(lambda x: json.loads(_fix_single_quotes(x)))

    for parser in parsers:
        try:
            parsed = parser(candidate)
            return normalize_result(parsed)
        except Exception:
            continue

    logging.warning("All JSON parse strategies failed; using fallback.")
    _save_raw_output("json_parse_error", text)
    return fallback_extraction(text)


# -------------------------
# Unified detection (vLLM backend)
# -------------------------
def detect_bias_with_llm(review_text: str, model: str) -> dict:
    """
    Main detection function using vLLM + robust JSON parsing.
    This never returns None; always a dict with expected keys.
    """
    prompt = build_prompt(review_text)

    try:
        response = generate_vllm(model, prompt)
    except Exception as e:
        logging.exception("Generation failed for model %s: %s", model, str(e))
        return {
            "has_bias": False,
            "bias_types": [],
            "confidence": "low",
            "explanation": f"Generation error: {str(e)}",
        }

    result = extract_json_bulletproof(response)
    return result


# -------------------------
# Caching and CSV logic
# -------------------------
def get_cache_key(text: str, model: str, run_idx: int) -> str:
    normalized = " ".join(str(text).split())
    key = f"{model}||run{run_idx}||{normalized}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def make_run_columns(run_idx: int):
    cols = [f"timestamp_run{run_idx}", f"has_bias_run{run_idx}"]
    for bt in BIAS_TYPES:
        safe = bt.replace(" ", "_").replace("/", "_")
        cols.append(f"{safe}_run{run_idx}")
    cols.extend(
        [
            f"total_bias_detections_run{run_idx}",
            f"confidence_run{run_idx}",
            f"explanation_run{run_idx}",
        ]
    )
    return cols


def ensure_base_fields(df_row: pd.Series) -> dict:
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


def process_and_write_per_model(
    input_csv: str,
    models: list,
    runs: int,
    outdir: str,
    use_cache: bool = True,
    sample: int | None = None,
    verbose: bool = False,
):
    logging.info("Loading input CSV: %s", input_csv)
    df = pd.read_csv(input_csv)

    if sample and sample > 0 and sample < len(df):
        df = df.sample(n=sample, random_state=42).reset_index(drop=True)
        logging.info("Sampled %d rows for testing", len(df))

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
                rowdict[f"explanation_run{run_idx}"] = str(expl).replace("\n", " ").strip()

            # prepend review_id
            rowdict_final = OrderedDict()
            rowdict_final["review_id"] = review_id
            for k, v in rowdict.items():
                rowdict_final[k] = v
            rows_for_csv.append(rowdict_final)

        out_path = Path(outdir) / f"{model_safe}_results.csv"
        all_cols = ["review_id"] + BASE_COLUMNS[:]
        for run_idx in range(1, runs + 1):
            all_cols.extend(make_run_columns(run_idx))

        out_df = pd.DataFrame(rows_for_csv, columns=all_cols)
        out_df.to_csv(out_path, index=False)
        logging.info(
            "Wrote results for model %s -> %s (rows: %d, cols: %d)",
            model,
            out_path,
            len(out_df),
            len(out_df.columns),
        )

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
        description="Produce per-LLM CSVs using vLLM backend and robust JSON extraction."
    )
    parser.add_argument(
        "input_csv",
        help="Input CSV file with reviews (must include 'comment' or 'comment_cleaned')",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="HF / local model names for vLLM (e.g. microsoft/Phi-3.5-mini-instruct Qwen/Qwen2.5-3B-Instruct)",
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

    if not args.models:
        raise SystemExit(
            "No models specified. Use --models to pass one or more HF/vLLM model names."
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
