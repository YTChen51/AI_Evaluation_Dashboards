"""
Provider-neutral dashboard evaluation through the OpenAI Python client.

The same script evaluates dashboards with any model reachable through an
OpenAI-compatible Chat Completions endpoint:

  * Claude (Anthropic's OpenAI-compatibility endpoint)
        python Dashboard_llm_evaluation.py --profile claude-opus-5-5 --runs 5
  * OpenAI GPT-4o
        python Dashboard_llm_evaluation.py --profile gpt-4o-2024-11-20 --runs 5
  * A local model served by vLLM, Ollama, llama.cpp, LM Studio, ...
        python Dashboard_llm_evaluation.py --profile local --model qwen2.5-vl-72b \
            --base-url http://localhost:8000/v1

Every model receives identical inputs: the system prompt and user instructions of
the original GPT-4o study (Dashbaord_openai_api_evaluation.py), the 45 criteria in
criteria.json, the tiled screenshots produced by prepare_inputs.py, and the
extracted HTML JSON for every page. Pages are sent in order; each page's
screenshot tiles are followed by that page's HTML extraction. All pages of a
dashboard go into a single request (no per-page scoring or averaging).

The model must return JSON matching EVALUATION_SCHEMA (one score 1-10 and one
justification per criterion, plus a flag for whether the criterion could be
judged from the static inputs). Responses that fail validation are retried.

Outputs, per run:
    results/2_model_evaluations/<model>/run_<k>/<dashboard>.json     parsed scores + request metadata
    results/2_model_evaluations/<model>/run_<k>/<dashboard>.md       human-readable report
    results/2_model_evaluations/<model>/run_<k>/<dashboard>.raw.txt  raw model text
"""

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import sys
import time

from openai import OpenAI, APIConnectionError, APIError, APIStatusError, RateLimitError

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Model profiles. Only sampling options that a provider accepts are sent:
# Claude Opus 5.5 rejects temperature < 1 and ignores seed, so neither is sent.
# ---------------------------------------------------------------------------
PROFILES = {
    "claude-opus-5-5": {
        "model": "claude-opus-5-5",
        "base_url": "https://api.anthropic.com/v1/",
        "api_key_env": "ANTHROPIC_API_KEY",
        "temperature": None,
        "seed": None,
        "max_tokens": 64000,
        "image_detail": None,
    },
    "gpt-4o-2024-11-20": {
        "model": "gpt-4o-2024-11-20",
        "base_url": None,  # OpenAI default
        "api_key_env": "OPENAI_API_KEY",
        "temperature": 0,
        "seed": 123,
        "max_tokens": 16384,
        "image_detail": "high",
    },
    "local": {
        "model": None,  # set with --model
        "base_url": "http://localhost:8000/v1",
        "api_key_env": "LOCAL_API_KEY",  # most local servers accept any value
        "temperature": 0,
        "seed": 123,
        "max_tokens": 16384,
        "image_detail": None,
    },
}

DASHBOARDS = [
    "dashboard_1_Foodsystem",
    "dashboard_2_Fortification",
    "dashboard_3_FAO_consumption",
    "dashboard_4_state_malnutrition",
    "dashboard_5_hungermap",
    "dashboard_6_landscape",
    "dashboard_7_target_tracking",
]

# ---------------------------------------------------------------------------
# Prompt text. SYSTEM_TEMPLATE and USER_INSTRUCTIONS reproduce the original
# GPT-4o study verbatim; INPUT_NOTE and OUTPUT_NOTE are the only additions.
# ---------------------------------------------------------------------------
SYSTEM_TEMPLATE = """
You are an expert evaluator of nutrition and health dashboards.
Based on the definition, knowledge graph, and detailed criteria, evaluate the dashboard screenshot and html extraction data we provide to you.

These criteria of evaluating dashboards are hierarchical, guided by a 4 E - principle:

1. Evidence:
   A logical path, context, underlying concepts, or results that form a graph should rest on solid evidence and facts.
   A graph should be created with a well-thought-out description to establish credibility.
   Are data timely, representative, reliable, and relevant?

2. Efficiency:
   A graph should help explain results/concepts by taking advantage of visual perception.
   This calls for a deeper understanding of human perception and related cognitive load.
   Are visuals intuitive and easily absorbed?

3. Emphasis:
   A graph should be created with cognizance of the intended audience, prompting viewers to notice the unexpected,
   motivating questions and clarifying statements, and respecting the audience.
   Are visuals clearly communicating their purpose, impact, or future actions?

4. Ethics:
   A graph should promote accuracy, precision, reliability, integrity, and inclusiveness
   but remain balanced (neither excess nor deficiency).
   Are visuals created with awareness of invoked empathy and inclusiveness?

The 4-E principle also supports a knowledge graph:
 - The data and documentation in the dashboard support the Evidence.
 - Data produces the visualization.
 - The visualization in the dashboard improves Efficiency.
 - The visualization and its narratives in the dashboard highlight Emphasis.
 - Proper documentation, accurate data, and visualization (together with supported links, videos, etc.) ensure Ethics.

Below is the **detailed set of criteria** generated under the 4-E principle (and a knowledge graph):
{formatted_criteria}
""".strip()

USER_INSTRUCTIONS = (
    "Below you will find a series of dashboard screenshots (Please be aware that the screenshot is just a snapshot of page, "
    "which could be just showing part of the entire data when select a filter), each followed by its corresponding HTML "
    "extraction data for a dashboard. Please read and comprehend all as a whole as a dashboard. Please apply the above "
    "criteria in your evaluation. Evaluate the dashboard based on the following detailed set of criteria guided by 4-E "
    "principles. For each criterion in the detailed set of criteria, provide:1. A score from 1 to 10 (Scores 1-4 → Needs "
    "significant improvement (poor usability, unclear insights, or major issues);Scores 5-6 → Acceptable but with noticeable "
    "limitations (functional but not optimal).;Scores 7-8 → Good to very good (effective but can be further improved);"
    "Scores 9-10 → Excellent to industry-leading (best practices in dashboard quality)), each score should be ojective based "
    "on the content and a justification is needed. 2. A comprehensive, solide and justification for the above score, and you "
    "have to try to refer to the deails in certain screenshot or html file to provide evidence to support your justification. "
    "Maintain a professional tone and avoid overly positive or flattering language. Focus on being objective and critical and "
    "point out both strengths and weaknesses, and ensure the analysis includes any potential flaws, gaps, or issues. Make sure "
    "to evaluate by and provide score for all the 45 criteria"
)

INPUT_NOTE = (
    "Input format note: long pages were captured as full-page screenshots and split top-to-bottom into sequential tiles. "
    "Each page is introduced by a header line giving its page number and URL, followed by its screenshot tiles in order "
    "and then its HTML extraction data."
)

OUTPUT_NOTE = (
    "Return your evaluation as JSON matching the provided schema, with exactly one entry for each of the 45 criteria "
    "(criterion_id 1 to 45, in order). For each criterion, also set assessable_from_inputs to false if the static "
    "screenshots and HTML extraction do not contain enough information to judge that criterion directly (for example, "
    "behaviour that only appears when interacting with the live site, or search-engine ranking), and true otherwise. "
    "A score is still required for every criterion."
)

EVALUATION_SCHEMA = {
    "type": "object",
    "properties": {
        "evaluations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion_id": {"type": "integer"},
                    "criterion_name": {"type": "string"},
                    "score": {"type": "integer", "enum": list(range(1, 11))},
                    "assessable_from_inputs": {"type": "boolean"},
                    "justification": {"type": "string"},
                },
                "required": ["criterion_id", "criterion_name", "score", "assessable_from_inputs", "justification"],
                "additionalProperties": False,
            },
        },
        "overall_summary": {"type": "string"},
    },
    "required": ["evaluations", "overall_summary"],
    "additionalProperties": False,
}


def strict_ids_schema(n_criteria=45):
    """EVALUATION_SCHEMA with one array position per criterion and criterion_id fixed to its position.

    Same JSON shape, so parsing and the prompt are unchanged; a grammar-constrained server (llama.cpp) then cannot
    skip or repeat a criterion. OpenAI/Anthropic strict mode does not accept prefixItems, so use only for local servers.
    """
    item = EVALUATION_SCHEMA["properties"]["evaluations"]["items"]
    positions = []
    for i in range(1, n_criteria + 1):
        pos = json.loads(json.dumps(item))
        pos["properties"]["criterion_id"] = {"type": "integer", "const": i}
        positions.append(pos)
    schema = json.loads(json.dumps(EVALUATION_SCHEMA))
    schema["properties"]["evaluations"] = {"type": "array", "prefixItems": positions,
                                           "minItems": n_criteria, "maxItems": n_criteria}
    return schema


def load_criteria(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["criteria"], data["items"]


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_user_content(dashboard, data_dir, tiles_dir, image_detail, compact_html):
    """Instructions first, then each page: header, screenshot tiles, HTML extraction."""
    manifest_path = os.path.join(tiles_dir, dashboard, "manifest.json")
    if not os.path.exists(manifest_path):
        sys.exit(f"Missing {manifest_path}. Run prepare_inputs.py first.")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    content = [{"type": "text", "text": USER_INSTRUCTIONS + "\n\n" + INPUT_NOTE}]
    input_hash = hashlib.sha256()
    n_images = 0
    for page in manifest["pages"]:
        html_data = None
        if page.get("html"):
            with open(os.path.join(data_dir, dashboard, page["html"]), encoding="utf-8") as f:
                html_data = json.load(f)
        url = (html_data or {}).get("url", "unknown URL")
        content.append({"type": "text", "text": f"=== Page {page['page']}: {url} ({len(page['tiles'])} screenshot tile(s)) ==="})
        for tile in page["tiles"]:
            image_url = {"url": f"data:image/jpeg;base64,{encode_image(os.path.join(tiles_dir, dashboard, tile['file']))}"}
            if image_detail:
                image_url["detail"] = image_detail
            content.append({"type": "image_url", "image_url": image_url})
            input_hash.update(tile["sha256"].encode())
            n_images += 1
        if html_data is not None:
            data_str = (json.dumps(html_data, separators=(",", ":"), ensure_ascii=False) if compact_html
                        else json.dumps(html_data, indent=2))
            content.append({"type": "text", "text": f"Contents of html_section_{page['page']}.json:\n{data_str}"})
            input_hash.update(data_str.encode())
    content.append({"type": "text", "text": OUTPUT_NOTE})
    return content, n_images, input_hash.hexdigest()


def validate(result, n_criteria=45):
    evals = result.get("evaluations", [])
    ids = [e.get("criterion_id") for e in evals]
    if sorted(ids) != list(range(1, n_criteria + 1)):
        missing = sorted(set(range(1, n_criteria + 1)) - set(ids))
        return f"expected criterion_id 1-{n_criteria} exactly once; missing={missing}, got {len(ids)} entries"
    for e in evals:
        if not isinstance(e.get("score"), int) or not 1 <= e["score"] <= 10:
            return f"criterion {e.get('criterion_id')}: invalid score {e.get('score')!r}"
    return None


def call_model(client, profile, system_content, user_content, structured, seed=None, schema=EVALUATION_SCHEMA):
    kwargs = {
        "model": profile["model"],
        "max_tokens": profile["max_tokens"],
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if profile.get("temperature") is not None:
        kwargs["temperature"] = profile["temperature"]
    if profile.get("top_p") is not None:
        kwargs["top_p"] = profile["top_p"]
    extra = {k: profile[k] for k in ("top_k", "min_p") if profile.get(k) is not None}  # llama.cpp / vLLM extensions
    if extra:
        kwargs["extra_body"] = extra
    if seed is not None:
        kwargs["seed"] = seed
    if structured:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "dashboard_evaluation", "strict": True, "schema": schema},
        }

    # Streaming avoids HTTP timeouts on long generations.
    text, finish_reason, usage, served_model, request_id = [], None, None, None, None
    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        served_model = served_model or chunk.model
        request_id = request_id or chunk.id
        if chunk.usage:
            usage = chunk.usage.model_dump()
        for choice in chunk.choices:
            if choice.delta and choice.delta.content:
                text.append(choice.delta.content)
            if choice.finish_reason:
                finish_reason = choice.finish_reason
    return "".join(text), finish_reason, usage, served_model, request_id


def extract_json(text):
    """Parse the model reply; tolerate a Markdown code fence from servers without schema enforcement."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(text)


def to_markdown(dashboard, result, items, meta):
    lines = [f"# {dashboard} — {meta['model']} (run {meta['run']})", ""]
    by_id = {e["criterion_id"]: e for e in result["evaluations"]}
    current = None
    for item in items:
        header = f"{item['principle']}: {item['indicator']}"
        if header != current:
            lines += ["", f"## {header}", ""]
            current = header
        e = by_id[item["id"]]
        flag = "" if e["assessable_from_inputs"] else " — *not directly assessable from static inputs*"
        lines.append(f"**{item['id']}. {item['sub_indicator']} (Score: {e['score']})**{flag}  ")
        lines.append(e["justification"])
        lines.append("")
    lines += ["## Overall summary", "", result.get("overall_summary", "")]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--model", help="override the profile's model name (required for --profile local)")
    parser.add_argument("--base-url", help="override the profile's base URL")
    parser.add_argument("--api-key-env", help="environment variable holding the API key")
    parser.add_argument("--runs", type=int, default=5, help="independent repeated runs per dashboard")
    parser.add_argument("--start-run", type=int, default=1)
    parser.add_argument("--dashboards", nargs="*", default=DASHBOARDS)
    parser.add_argument("--criteria", default=os.path.join(HERE, "criteria.json"))
    parser.add_argument("--data-dir", default=os.path.join(HERE, "..", "results", "1_scraped_dashboards"))
    parser.add_argument("--tiles-dir", default=os.path.join(HERE, "..", "results", "1_tiles"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "2_model_evaluations"))
    parser.add_argument("--no-structured", action="store_true",
                        help="do not send response_format (for local servers without JSON-schema support)")
    parser.add_argument("--indent-html", action="store_true",
                        help="pretty-print HTML JSON as in the original script (more tokens, same content)")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--seed-per-run", action="store_true",
                        help="run k uses seed + k - 1, and a retry after a failed validation moves to a new seed; "
                             "only matters when temperature > 0 (temperature 0 is greedy decoding, so the seed is unused)")
    parser.add_argument("--max-tokens", type=int, help="override the profile's max_tokens")
    parser.add_argument("--seed", type=int, help="override the profile's (base) seed")
    parser.add_argument("--strict-ids", action="store_true",
                        help="constrain criterion_id to 1..45 in order via prefixItems (local grammar-constrained servers)")
    parser.add_argument("--temperature", type=float, help="override the profile's temperature")
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int, help="sent in extra_body (local servers)")
    parser.add_argument("--min-p", type=float, help="sent in extra_body (local servers)")
    parser.add_argument("--label", help="results folder and meta model label (default: model name)")
    parser.add_argument("--overwrite", action="store_true", help="re-run outputs that already exist")
    parser.add_argument("--dry-run", action="store_true", help="build requests and report sizes without calling the API")
    args = parser.parse_args()

    profile = dict(PROFILES[args.profile])
    if args.model:
        profile["model"] = args.model
    if args.base_url:
        profile["base_url"] = args.base_url
    if args.api_key_env:
        profile["api_key_env"] = args.api_key_env
    if args.max_tokens:
        profile["max_tokens"] = args.max_tokens
    for k in ("temperature", "top_p", "top_k", "min_p", "seed"):
        if getattr(args, k) is not None:
            profile[k] = getattr(args, k)
    if not profile["model"]:
        sys.exit("--model is required for this profile")

    criteria, items = load_criteria(args.criteria)
    schema = strict_ids_schema(len(criteria)) if args.strict_ids else EVALUATION_SCHEMA
    formatted = "\n".join(f"{i}. {c}" for i, c in enumerate(criteria, start=1))
    system_content = SYSTEM_TEMPLATE.format(formatted_criteria=formatted)

    client = None
    if not args.dry_run:
        api_key = os.environ.get(profile["api_key_env"]) or ("not-needed" if args.profile == "local" else None)
        if not api_key:
            sys.exit(f"Set {profile['api_key_env']} first.")
        client = OpenAI(api_key=api_key, base_url=profile["base_url"], timeout=1800, max_retries=3)

    label = args.label or profile["model"]
    model_dir = os.path.join(args.out_dir, label.replace("/", "_"))
    for run in range(args.start_run, args.start_run + args.runs):
        run_dir = os.path.join(model_dir, f"run_{run}")
        os.makedirs(run_dir, exist_ok=True)
        for dashboard in args.dashboards:
            out_json = os.path.join(run_dir, f"{dashboard}.json")
            if os.path.exists(out_json) and not args.overwrite:
                print(f"[run {run}] {dashboard}: exists, skipping")
                continue
            user_content, n_images, input_sha = build_user_content(
                dashboard, args.data_dir, args.tiles_dir, profile["image_detail"], not args.indent_html)
            n_chars = len(system_content) + sum(len(c.get("text", "")) for c in user_content)
            if args.dry_run:
                print(f"[dry run] {dashboard}: {n_images} images, ~{n_chars / 4 / 1000:.0f}k text tokens, input {input_sha[:12]}")
                continue

            for attempt in range(1, args.max_attempts + 1):
                started = time.time()
                seed = profile.get("seed")
                if seed is not None and args.seed_per_run:
                    seed += (run - 1) + 1000 * (attempt - 1)
                try:
                    text, finish, usage, served, req_id = call_model(
                        client, profile, system_content, user_content, not args.no_structured, seed, schema)
                except RateLimitError:
                    print(f"[run {run}] {dashboard}: rate limited, waiting 60 s")
                    time.sleep(60)
                    continue
                except (APIStatusError, APIConnectionError) as e:
                    print(f"[run {run}] {dashboard}: API error on attempt {attempt}: {e}")
                    if isinstance(e, APIStatusError) and 400 <= e.status_code < 500 and e.status_code not in (408, 409):
                        raise  # request problem (e.g. context length); retrying will not help
                    time.sleep(10 * attempt)
                    continue
                except APIError as e:  # error sent mid-stream, e.g. llama.cpp "failed to process mtmd chunk" under load
                    print(f"[run {run}] {dashboard}: stream error on attempt {attempt}: {e}")
                    time.sleep(30 * attempt)
                    continue
                with open(os.path.join(run_dir, f"{dashboard}.raw.txt"), "w", encoding="utf-8") as f:
                    f.write(text)
                if finish != "stop":
                    print(f"[run {run}] {dashboard}: finish_reason={finish} on attempt {attempt}; retrying")
                    continue
                try:
                    result = extract_json(text)
                except json.JSONDecodeError as e:
                    print(f"[run {run}] {dashboard}: invalid JSON on attempt {attempt}: {e}")
                    continue
                problem = validate(result, len(criteria))
                if problem:
                    print(f"[run {run}] {dashboard}: {problem} (attempt {attempt})")
                    continue

                meta = {
                    "model": label, "served_model": served, "request_id": req_id,
                    "base_url": profile["base_url"], "run": run, "attempt": attempt,
                    "temperature": profile.get("temperature"), "top_p": profile.get("top_p"), "top_k": profile.get("top_k"),
                    "min_p": profile.get("min_p"), "seed": seed, "max_tokens": profile["max_tokens"],
                    "structured_output": not args.no_structured, "strict_ids": args.strict_ids, "n_images": n_images,
                    "input_sha256": input_sha, "usage": usage, "finish_reason": finish,
                    "seconds": round(time.time() - started, 1),
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                }
                with open(out_json, "w", encoding="utf-8") as f:
                    json.dump({"meta": meta, **result}, f, indent=2, ensure_ascii=False)
                with open(os.path.join(run_dir, f"{dashboard}.md"), "w", encoding="utf-8") as f:
                    f.write(to_markdown(dashboard, result, items, meta))
                mean = sum(e["score"] for e in result["evaluations"]) / len(result["evaluations"])
                print(f"[run {run}] {dashboard}: mean {mean:.2f}  ({meta['seconds']} s, usage {usage})")
                break
            else:
                print(f"[run {run}] {dashboard}: FAILED after {args.max_attempts} attempts")


if __name__ == "__main__":
    main()
