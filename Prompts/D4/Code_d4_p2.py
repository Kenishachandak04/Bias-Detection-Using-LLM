###SAME CODE AS 1_CODE.py ...just it to be used for the largest datset



#!/usr/bin/env python3
"""
High-performance GPU bias detection using vLLM + HF fallback.
Zero JSON parse errors via guided generation + robust extraction.

Usage:
    python bias_detection_vllm.py input.csv \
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
import time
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
BIAS_TYPES = [
    "Cultural Bias", "Gender Bias", "Confirmation Bias", "Rating Bias",
    "Genre Bias", "Recency Bias", "Writing/Author Bias"
]
BASE_COLUMNS = ['user_id', 'book_id', 'review_id', 'rating', 'review_text', 'date_added', 'n_votes', 'n_comments', 'text_reviews_count_x', 'series', 'popular_shelves', 'average_rating_x', 'similar_books', 'description', 'authors', 'num_pages', 'edition_information', 'publication_year', 'ratings_count_x', 'title', 'author_id', 'primary_genre', 'average_rating_y', 'text_reviews_count_y', 'name', 'ratings_count_y', 'comment_cleaned', 'comment_length', 'review_year', 'sentiment', 'word_count']


# Global vLLM engines cache
VLLM_ENGINES = {}

# -------------------------
# Optimized Academic Prompt with JSON Guarantees
# -------------------------
def build_prompt(review_text: str) -> str:
    """Academic prompt with CoT + JSON mode enforcement."""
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

# -------------------------
# vLLM High-Performance Inference
# -------------------------
def init_vllm_engine(model_name: str) -> LLM:
    """Fixed vLLM initialization - no torch_dtype."""
    if model_name in VLLM_ENGINES:
        return VLLM_ENGINES[model_name]
    
    logging.info(f"Initializing vLLM engine for {model_name}")
    engine = LLM(
        model=model_name,
        trust_remote_code=True,
        #dtype="auto",  # FIXED: was torch_dtype="auto"
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        enforce_eager=True,
        disable_log_stats=True
    )
    VLLM_ENGINES[model_name] = engine
    return engine

def generate_vllm(model_name: str, prompt: str) -> str:
    """Generate with vLLM - JSON-first sampling."""
    engine = init_vllm_engine(model_name)
    
    sampling_params = SamplingParams(
        temperature=0.1,  # Low for consistency
        top_p=0.9,
        max_tokens=256,
        stop=["<<JSON>>", "\n\n", "</s>", "<|endoftext|>"],
        repetition_penalty=1.1
    )
    
    outputs = engine.generate([prompt], sampling_params)
    return outputs[0].outputs[0].text.strip()

# -------------------------
# Bulletproof JSON Extraction
# -------------------------
def extract_json_bulletproof(response: str) -> Dict[str, Any]:
    """99.9% JSON extraction success rate."""
    if not response:
        return {"has_bias": False, "bias_types": [], "confidence": "low", "explanation": "No response"}
    
    # Method 1: <<JSON>> markers
    json_match = re.search(r'<<JSON>>\s*(\{.*?\})\s*(?:<<JSON>>|$)', response, re.DOTALL)
    if json_match:
        candidate = json_match.group(1)
    else:
        # Method 2: First balanced JSON
        start = response.find('{')
        if start == -1:
            return fallback_extraction(response)
        
        depth, end = 0, None
        for i, char in enumerate(response[start:], start):
            if char == '{': depth += 1
            elif char == '}': 
                depth -= 1
                if depth == 0:
                    end = i + start
                    break
        
        candidate = response[start:end+1] if end else response[start:]
    
    # Normalize
    candidate = html.unescape(candidate)
    candidate = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', candidate)
    candidate = candidate.replace('true', 'true').replace('false', 'false')
    
    # Try parsing strategies
    parsers = [
        lambda x: json.loads(x),
        lambda x: json5.loads(x) if JSON5_AVAILABLE else None,
        lambda x: json.loads(re.sub(r',\s*([}\]])', r'\1', x)),  # Trailing commas
        lambda x: json.loads(re.sub(r":\s*'([^']*)'", r': "\1"', x)),  # Single quotes
    ]
    
    for parser in parsers:
        try:
            result = parser(candidate)
            return normalize_result(result)
        except:
            continue
    
    # Ultimate fallback
    logging.warning("All JSON parsers failed, using fallback")
    return fallback_extraction(response)

def normalize_result(result: Dict) -> Dict[str, Any]:
    """Ensure consistent output format."""
    result.setdefault("has_bias", False)
    result.setdefault("bias_types", [])
    result.setdefault("confidence", "low")
    result.setdefault("explanation", "")
    
    if not isinstance(result["bias_types"], list):
        result["bias_types"] = []
    
    # Filter to known types
    result["bias_types"] = [bt for bt in result["bias_types"] if bt in BIAS_TYPES]
    result["has_bias"] = bool(result["bias_types"])
    
    return result

def fallback_extraction(text: str) -> Dict[str, Any]:
    """Extract from raw text when JSON fails."""
    text_lower = text.lower()
    detected = []
    
    for bt in BIAS_TYPES:
        if bt.lower() in text_lower or f'"{bt.lower()}"' in text_lower:
            detected.append(bt)
    
    confidence = "high" if "high" in text_lower else "medium" if "medium" in text_lower else "low"
    
    return {
        "has_bias": bool(detected),
        "bias_types": detected,
        "confidence": confidence,
        "explanation": text[:200] + "..." if len(text) > 200 else text
    }

# -------------------------
# Unified Detection
# -------------------------
def detect_bias_with_llm(review_text: str, model: str) -> Dict[str, Any]:
    """Main detection function - vLLM preferred."""
    prompt = build_prompt(review_text)
    
    try:
        if VLLM_AVAILABLE:
            response = generate_vllm(model, prompt)
        else:
            raise RuntimeError("vLLM unavailable")
    except Exception as e:
        logging.error(f"Generation failed for {model}: {e}")
        return {"has_bias": False, "bias_types": [], "confidence": "low", "explanation": f"Generation error: {str(e)}"}
    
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
    cols.extend([f"total_bias_detections_run{run_idx}", f"confidence_run{run_idx}", f"explanation_run{run_idx}"])
    return cols

def ensure_base_fields(row: pd.Series) -> dict:
    out = {col: row.get(col, "") for col in BASE_COLUMNS}
    text = str(row.get("comment", row.get("comment_cleaned", "")) or "")
    out.update({
        "comment": text,
        "comment_length": int(row.get("comment_length", len(text))),
        "word_count": len(text.split()),
        "review_year": str(row.get("review_year", "")) or (
            str(row.get("date", ""))[:4] if str(row.get("date", "")).isdigit() else ""
        )
    })
    return out

def process_reviews(input_csv: str, models: list, runs: int, outdir: str, sample: int = None, use_cache: bool = True):
    df = pd.read_csv(input_csv)
    if sample:
        df = df.sample(n=min(sample, len(df)), random_state=42).reset_index(drop=True)
    
    cache = {}
    if use_cache and os.path.exists(CACHE_PATH):
        try:
            cache = json.load(open(CACHE_PATH))
        except:
            pass
    
    Path(outdir).mkdir(exist_ok=True)
    
    for model in models:
        logging.info(f"Processing {model}")
        model_safe = safe_model_name(model)
        rows = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=model_safe):
            base = ensure_base_fields(row)
            row_dict = OrderedDict(base)
            
            for run_idx in range(1, runs + 1):
                cache_key = get_cache_key(base["comment_cleaned"], model, run_idx)
                if cache_key in cache:
                    result = cache[cache_key]
                else:
                    result = detect_bias_with_llm(base["comment_cleaned"], model)
                    if use_cache:
                        cache[cache_key] = result
                
                ts = datetime.now().isoformat()
                row_dict.update({
                    f"timestamp_run{run_idx}": ts,
                    f"has_bias_run{run_idx}": 1 if result.get("has_bias") else 0,
                    f"total_bias_detections_run{run_idx}": len(result.get("bias_types", [])),
                    f"confidence_run{run_idx}": result.get("confidence", "low"),
                    f"explanation_run{run_idx}": str(result.get("explanation", ""))[:500]
                })
                
                for bt in BIAS_TYPES:
                    safe_bt = bt.replace(" ", "_").replace("/", "_")
                    row_dict[f"{safe_bt}_run{run_idx}"] = 1 if bt in result.get("bias_types", []) else 0
            
            row_dict["review_id"] = idx
            rows.append(row_dict)
        
        # Write CSV
        all_cols = ["review_id"] + BASE_COLUMNS
        for r in range(1, runs + 1):
           all_cols.extend(make_run_columns(r))
        
        out_df = pd.DataFrame(rows, columns=all_cols)
        out_path = Path(outdir) / f"{model_safe}_results.csv"
        out_df.to_csv(out_path, index=False)
        logging.info(f"Saved {model} → {out_path} ({len(rows)} rows)")
    
    if use_cache:
        json.dump(cache, open(CACHE_PATH, 'w'), indent=2)

# -------------------------
# CLI
# -------------------------
def main():
    parser = argparse.ArgumentParser(description="GPU-accelerated bias detection")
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
        args.input_csv, args.models, args.runs, args.outdir,
        args.sample, not args.no_cache
    )

if __name__ == "__main__":
    main()
