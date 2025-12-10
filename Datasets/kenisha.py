#!/usr/bin/env python3
"""
Per-LLM bias detection (Hugging Face local model + Ollama fallback).
Produces one CSV per model with repeated run-block columns.

Usage:
    python bias_detection_per_llm_hf.py input.csv \
        --models /path/to/mistral-7b-instruct-v0.2 \
        --runs 3 \
        --outdir per_model_results \
        --sample 10

Requirements:
    pip install torch transformers accelerate safetensors tqdm pandas json5   # json5 optional but recommended
    If GPU available, install appropriate torch build for CUDA.
"""
import argparse
import json
import subprocess
import hashlib
import os
import sys
import time
import re
import html
import pathlib
from datetime import datetime
from pathlib import Path
from collections import OrderedDict
from collections import Counter
import logging

import pandas as pd
from tqdm import tqdm

# Try optional HF imports
HF_AVAILABLE = True
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:
    HF_AVAILABLE = False

# Try optional json5
try:
    import json5
    JSON5_AVAILABLE = True
except Exception:
    JSON5_AVAILABLE = False

# -------------------------
# Configuration / defaults
# -------------------------
DEFAULT_MODELS = ["llama3.2:3b", "gemma2:2b"]
CACHE_PATH = "bias_detection_cache.json"
DEFAULT_OUTDIR = "results_by_model"
DEFAULT_RUNS = 3
DEFAULT_TIMEOUT = 90
GENERATE_MAX_TOKENS = 256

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
    "likes"
]

HF_MODEL_CACHE = {}
HF_TOKENIZER_CACHE = {}

# -------------------------
# Utilities
# -------------------------
def safe_model_name(model):
    return str(model).replace(":", "_").replace("/", "_").replace(".", "_")

def is_local_hf_model(model_identifier):
    """Return True if the model identifier is a local directory path."""
    return os.path.isdir(str(model_identifier))

# -------------------------
# Prompt builder (original prompt + markers)
# -------------------------
def build_prompt(review_text):
    # This is your original prompt text (unchanged) with added strict JSON wrapper instruction and markers.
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
{" ".join(review_text.split()[:500])}...

Respond in VALID JSON ONLY, with this exact structure:

{{
  "has_bias": true/false,
  "bias_types": ["Cultural Bias", "Gender Bias", "Confirmation Bias", "Rating Bias", "Genre Bias", "Recency Bias", "Writing/Author Bias"],
  "confidence": "high" or "medium" or "low",
  "explanation": "1-3 sentences explaining why you chose these bias types and this confidence, quoting key phrases where possible."
}}

IMPORTANT: YOU MUST OUTPUT ONLY JSON and NOTHING ELSE. Wrap the JSON EXACTLY between these markers (on their own lines):

<<JSON_START>>
{{ ...json... }}
<<JSON_END>>
"""

# -------------------------
# HF helpers
# -------------------------
def load_hf_model_and_tokenizer(model_path):
    model_path = str(model_path)
    if model_path in HF_MODEL_CACHE and model_path in HF_TOKENIZER_CACHE:
        return HF_MODEL_CACHE[model_path], HF_TOKENIZER_CACHE[model_path]
    if not HF_AVAILABLE:
        raise RuntimeError("transformers/torch not available. Install with `pip install torch transformers accelerate safetensors`")
    logging.info("Loading HF tokenizer and model from %s (this may take a while)", model_path)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=False,
            low_cpu_mem_usage=True
        )
        model.eval()
    except Exception as e:
        logging.exception("Failed to load HF model/tokenizer from %s: %s", model_path, str(e))
        raise
    HF_MODEL_CACHE[model_path] = model
    HF_TOKENIZER_CACHE[model_path] = tokenizer
    return model, tokenizer

def generate_from_hf_model(model_path, prompt, max_new_tokens=GENERATE_MAX_TOKENS):
    """
    Generate text using a locally loaded HF model.
    Return ONLY the newly generated text (not the input/prompt).
    """
    model, tokenizer = load_hf_model_and_tokenizer(model_path)

    # Tokenize the prompt and move to model's device
    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # deterministic; change to True if you want sampling
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_scores=False,
        )

    # outputs.sequences contains the full token sequence (prompt + generated)
    full_seq = outputs.sequences[0]

    # Number of input tokens
    input_ids = inputs.get("input_ids")
    if input_ids is None:
        input_len = 0
    else:
        input_len = input_ids.shape[-1]

    # Slice to keep only the generated tokens
    if len(full_seq) <= input_len:
        # nothing generated
        generated_text = ""
    else:
        gen_ids = full_seq[input_len:]
        # decode only newly-generated tokens
        generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    return generated_text

# -------------------------
# Robust JSON extraction & raw saver
# -------------------------
def _ensure_raw_output_dir(base="raw_outputs"):
    p = pathlib.Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _save_raw_output(model, response_text):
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

def extract_json_from_text(text):
    """
    Robust extraction of a JSON-like object from model text.
    1) Look for <<JSON_START>> ... <<JSON_END>>
    2) Else find first balanced {...}
    3) Try json.loads, then json5, then sanitization attempts
    Returns parsed dict or None.
    """
    if not text or not isinstance(text, str):
        return None

    # markers
    m = re.search(r"<<JSON_START>>(.*?)<<JSON_END>>", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1).strip()
    else:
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
        candidate = text[start:end+1] if end is not None else text[start:]

    # Normalize & sanitize
    candidate = html.unescape(candidate)
    candidate = candidate.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")

    try:
        return json.loads(candidate)
    except Exception as e:
        logging.debug("strict json.loads failed: %s", str(e))

    if JSON5_AVAILABLE:
        try:
            return json5.loads(candidate)
        except Exception as e:
            logging.debug("json5.loads failed: %s", str(e))

    # fallback sanitization
    cand2 = re.sub(r",\s*(\}|])", r"\1", candidate)
    if "'" in cand2 and '"' not in cand2:
        cand2 = re.sub(r"(?<!\\)'", '"', cand2)

    try:
        return json.loads(cand2)
    except Exception as e:
        logging.debug("sanitized json.loads failed: %s", str(e))

    return None

# -------------------------
# Unified detect function
# -------------------------
def detect_bias_with_llm(review_text, model, timeout=DEFAULT_TIMEOUT):
    prompt = build_prompt(review_text)

    if is_local_hf_model(model):
        try:
            gen = generate_from_hf_model(model, prompt)
        except Exception as e:
            logging.exception("HF generation failed for model %s: %s", model, str(e))
            return {"has_bias": False, "bias_types": [], "confidence": "low", "explanation": f"HF generation error: {str(e)}"}
        response = gen.strip()
    else:
        try:
            proc = subprocess.run(
                ["ollama", "run", model],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout
            )
        except subprocess.TimeoutExpired:
            logging.warning("ollama run timed out for model %s", model)
            return {"has_bias": False, "bias_types": [], "confidence": "low", "explanation": "Error: Timeout"}
        response = proc.stdout.strip()

    parsed = extract_json_from_text(response)
    if parsed is None:
        raw_path = _save_raw_output(model, response)
        logging.warning("JSON parse failed for model %s. Raw saved to %s. Raw head: %.200s", model, raw_path, response[:200].replace("\n"," "))
        return {"has_bias": False, "bias_types": [], "confidence": "low",
                "explanation": f"JSON parse error: raw saved to {raw_path}"}

    parsed.setdefault("has_bias", bool(parsed.get("has_bias", False)))
    parsed.setdefault("bias_types", parsed.get("bias_types", []))
    parsed.setdefault("confidence", parsed.get("confidence", "low"))
    parsed.setdefault("explanation", str(parsed.get("explanation", "")))
    if not isinstance(parsed["bias_types"], list):
        parsed["bias_types"] = []
    parsed["bias_types"] = [bt for bt in parsed["bias_types"] if bt in BIAS_TYPES]
    return parsed

# -------------------------
# Caching and CSV logic
# -------------------------
def get_cache_key(text, model, run_idx):
    normalized = " ".join(str(text).split())
    key = f"{model}||run{run_idx}||{normalized}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

def make_run_columns(run_idx):
    cols = []
    cols.append(f"timestamp_run{run_idx}")
    cols.append(f"has_bias_run{run_idx}")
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

def process_and_write_per_model(input_csv, models, runs, outdir, use_cache=True, sample=None, verbose=False):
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
                rowdict[f"explanation_run{run_idx}"] = expl.replace("\n", " ").strip()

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
        logging.info("Wrote results for model %s -> %s (rows: %d, cols: %d)", model, out_path, len(out_df), len(out_df.columns))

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
    parser = argparse.ArgumentParser(description="Produce per-LLM CSV files with repeated run-block columns")
    parser.add_argument("input_csv", help="Input CSV file with reviews (must include 'comment' or 'comment_cleaned')")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="LLM model names to run (default: %(default)s). For local HF use the folder path.")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Number of runs per LLM (default: %(default)s)")
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory for per-model CSVs (default: %(default)s)")
    parser.add_argument("--no-cache", action="store_true", help="Disable caching of LLM outputs (useful for debug)")
    parser.add_argument("--sample", type=int, default=None, help="Process a random sample of N rows (for quick tests)")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")

    process_and_write_per_model(
        input_csv=args.input_csv,
        models=args.models,
        runs=args.runs,
        outdir=args.outdir,
        use_cache=not args.no_cache,
        sample=args.sample,
        verbose=args.verbose
    )

if __name__ == "__main__":
    main()
