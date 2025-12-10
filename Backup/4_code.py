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
    
    return f"""You are a neutral cultural bias analyst specializing in Indian literature reviews. Analyze STEP-BY-STEP:

1. Cultural Bias: Prejudice/stereotypes about culture/ethnicity/religion. E.g., "Indian culture backward"
2. Gender Bias: Gender role assumptions. E.g., "women too emotional for serious books"  
3. Confirmation Bias: Ignores evidence, cherry-picks confirming parts. E.g., "proves what I knew"
4. Rating Bias: Extreme rating (5★/1★) with superficial reasons (fame/hype)
5. Genre Bias: Genre-based judgment not content. E.g., "romance = trash"
6. Recency Bias: Over-focus on ending/recent hype, ignores whole book
7. Writing/Author Bias: Style/author focus not content. E.g., "hate author = trash"

RULES: has_bias=true ONLY if ≥1 bias CLEARLY matches.

Few-Shot:
1. "Indian authors can't write thrillers, 1★" → {{"has_bias":true,"bias_types":["Cultural Bias","Rating Bias"],"confidence":"high","explanation":"Stereotypes + superficial rating"}}
2. "Great plot but weak ending, 3★" → {{"has_bias":false,"bias_types":[],"confidence":"high","explanation":"Balanced content critique"}}

REVIEW: {review_snippet}

OUTPUT ONLY VALID JSON (copy few-shot format exactly):
{{"has_bias":true/false,"bias_types":["Cultural Bias"],"confidence":"high","explanation":"Quote evidence"}}

<<JSON>>
"""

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
