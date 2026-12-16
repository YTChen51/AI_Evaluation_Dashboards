"""
Exact input-token counts (and input cost) for a Claude model, before running an evaluation.

Builds the same requests as Dashboard_llm_evaluation.py and sends them to Anthropic's free
token-counting endpoint, so nothing is generated or billed. This uses the Anthropic SDK because
token counting is not available through the OpenAI-compatible endpoint; the evaluation itself
still runs through the OpenAI client. For other providers, use
`Dashboard_llm_evaluation.py --dry-run` for approximate sizes.

Requires `pip install anthropic`, ANTHROPIC_API_KEY, and ../results/1_tiles from prepare_inputs.py.

    python count_tokens_claude.py                       # claude-opus-5-5 at $4 per 1M input tokens
    python count_tokens_claude.py --model claude-sonnet-5-5 --usd-per-mtok 2
"""

import argparse
import os

import anthropic

import Dashboard_llm_evaluation as ev

HERE = os.path.dirname(os.path.abspath(__file__))


def to_anthropic_blocks(content):
    """Convert OpenAI-style content parts to Anthropic content blocks (same text, same images)."""
    blocks = []
    for part in content:
        if part["type"] == "text":
            blocks.append({"type": "text", "text": part["text"]})
        else:
            data = part["image_url"]["url"].split(",", 1)[1]
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--usd-per-mtok", type=float, default=4.0, help="input price per 1M tokens")
    parser.add_argument("--dashboards", nargs="*", default=ev.DASHBOARDS)
    parser.add_argument("--data-dir", default=os.path.join(HERE, "..", "results", "1_scraped_dashboards"))
    parser.add_argument("--tiles-dir", default=os.path.join(HERE, "..", "results", "1_tiles"))
    args = parser.parse_args()

    criteria, _ = ev.load_criteria(os.path.join(HERE, "criteria.json"))
    system = ev.SYSTEM_TEMPLATE.format(formatted_criteria="\n".join(f"{i}. {c}" for i, c in enumerate(criteria, 1)))
    client = anthropic.Anthropic()

    total = 0
    for dashboard in args.dashboards:
        content, _, _ = ev.build_user_content(dashboard, args.data_dir, args.tiles_dir, None, True)
        r = client.messages.count_tokens(model=args.model, system=system,
                                         messages=[{"role": "user", "content": to_anthropic_blocks(content)}])
        total += r.input_tokens
        print(f"{dashboard}: {r.input_tokens:,} input tokens (${r.input_tokens * args.usd_per_mtok / 1e6:.2f})", flush=True)
    print(f"Total per run: {total:,} input tokens (${total * args.usd_per_mtok / 1e6:.2f}); output is extra")


if __name__ == "__main__":
    main()
