"""Run a small open LLM on a folder of scripts and save its findings as JSON.

Usage, from inside your llm/ folder, on a GPU (in Colab: Runtime > Change runtime type > T4 GPU):
    python run_llm.py ../scripts ../findings/llm/own.json
    python run_llm.py ../scripts ../findings/llm/own.json --model Qwen/Qwen2.5-Coder-1.5B-Instruct

It writes two files:
    own.json      the findings, in the same shape as labels.json, with reason in place of note
    own_raw.json  the model, the prompt version, and for each script the model's exact
                  reply and anything wrong with it. Week 4's failure analysis needs these.

You shouldn't need to change this file. Improve the prompt in prompt.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import prompt

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"

TYPES = {
    "future_info", "zero_costs", "tiny_eval_set", "best_of_many",
    "test_used_for_selection", "preprocessing_before_split",
    "target_leakage", "group_leakage", "same_bar_trading",
}


def load_model(name, four_bit=False):
    """Download the model (the first time only) and load it onto the GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    if not torch.cuda.is_available():
        print("No GPU found, so this will be slow. In Colab: Runtime > Change runtime type > T4 GPU.")
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    elif four_bit:  # for 7B models; needs: pip install bitsandbytes
        from transformers import BitsAndBytesConfig
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quantization,
                                                     device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda")
    model.eval()
    # Sampling is off (do_sample=False below), so the model's sampling settings are unused.
    # Clearing them stops transformers from warning about them on every script.
    for setting in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, setting, None)
    return tokenizer, model


def ask(tokenizer, model, messages, max_new_tokens):
    """The model's reply to one list of chat messages.

    Sampling is off, so the same messages always get the same reply.
    """
    import torch

    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = output[0][inputs["input_ids"].shape[1]:]  # drop the prompt, keep the reply
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def find_json(reply):
    """The first JSON object in the reply that has a "flaws" key, or None.

    Models often wrap their JSON in ```json fences or add a sentence around it, so
    this looks for the JSON anywhere in the reply instead of parsing the whole reply.
    """
    decoder = json.JSONDecoder()
    for start, char in enumerate(reply):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(reply, start)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "flaws" in data:
            return data
    return None


def read_reply(reply, n_lines):
    """Turn the model's reply into findings. Return (findings, problems).

    Findings have the same shape as run_checks.py's: one per type, lines sorted.
    Problems are the things wrong with the reply, written as short sentences.
    A finding with an unknown type is kept, so compare.py and score.py count it as a
    false alarm. A line number that doesn't exist in the script is dropped.
    """
    data = find_json(reply)
    if data is None or not isinstance(data["flaws"], list):
        return [], ['no valid JSON with a "flaws" list']
    problems, merged = [], {}
    for flaw in data["flaws"]:
        if not isinstance(flaw, dict) or not isinstance(flaw.get("type"), str):
            problems.append(f"flaw without a type: {flaw!r}")
            continue
        type_id = flaw["type"].strip()
        if type_id not in TYPES:
            problems.append(f"unknown type '{type_id}'")
        lines = flaw.get("lines", [])
        if not isinstance(lines, list):
            lines = [lines]
        good_lines = []
        for line in lines:
            if isinstance(line, str) and line.strip().isdigit():
                line = int(line)  # "5" means line 5
            if isinstance(line, int) and not isinstance(line, bool) and 1 <= line <= n_lines:
                good_lines.append(line)
            else:
                problems.append(f"line {line!r} doesn't exist (the script has {n_lines} lines)")
        reason = str(flaw.get("reason", ""))
        if type_id in merged:  # two findings of the same type: merge them
            m = merged[type_id]
            m["lines"] = sorted(set(m["lines"]) | set(good_lines))
            m["reason"] += "; " + reason
        else:
            merged[type_id] = {"type": type_id, "lines": sorted(set(good_lines)), "reason": reason}
    return list(merged.values()), problems


def run_folder(tokenizer, model, folder, out_path, model_name, max_new_tokens=512):
    """Run the LLM on every script in folder, and save the findings and the raw replies."""
    scripts = sorted(Path(folder).glob("*.py"))
    if not scripts:
        sys.exit(f"No .py files found in {folder}")
    results, raw = {}, {}
    started = time.time()
    for path in scripts:
        source = path.read_text(encoding="utf-8")
        reply = ask(tokenizer, model, prompt.build_messages(source), max_new_tokens)
        findings, problems = read_reply(reply, len(source.splitlines()))
        results[path.name] = {"flaws": findings}
        raw[path.name] = {"reply": reply, "problems": problems}
        found = ", ".join(f["type"] for f in findings) or "nothing"
        print(f"{path.name:<16} {found}" + (f"   [{'; '.join(problems)}]" if problems else ""))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    raw_path = out.with_name(out.stem + "_raw.json")
    raw_path.write_text(json.dumps({"model": model_name, "prompt_version": prompt.PROMPT_VERSION,
                                    "scripts": raw}, indent=2) + "\n", encoding="utf-8")

    all_problems = [p for r in raw.values() for p in r["problems"]]
    flagged = sum(1 for r in results.values() if r["flaws"])
    print()
    print(f"{len(results)} scripts checked, {flagged} flagged, in {time.time() - started:.0f} seconds. "
          f"Prompt {prompt.PROMPT_VERSION}, model {model_name}.")
    print(f"Problems: {sum(p.startswith('no valid JSON') for p in all_problems)} replies without valid JSON, "
          f"{sum(p.startswith('unknown type') for p in all_problems)} unknown types, "
          f"{sum(p.startswith('line') for p in all_problems)} line numbers that don't exist, "
          f"{sum(p.startswith('flaw without') for p in all_problems)} flaws without a type.")
    print(f"Saved to {out} and {raw_path}")


def main():
    parser = argparse.ArgumentParser(description="Run a small open LLM on a folder of scripts.")
    parser.add_argument("folder", help="the folder of scripts, such as ../scripts")
    parser.add_argument("out", help="where to save the findings, such as ../findings/llm/own.json")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default: {DEFAULT_MODEL}")
    parser.add_argument("--4bit", dest="four_bit", action="store_true",
                        help="load the model in 4-bit, for 7B models (run pip install bitsandbytes first)")
    parser.add_argument("--max-new-tokens", type=int, default=512,
                        help="the longest reply allowed, in tokens (default: 512)")
    args = parser.parse_args()

    print(f"Loading {args.model} ...")
    tokenizer, model = load_model(args.model, args.four_bit)
    run_folder(tokenizer, model, args.folder, args.out, args.model, args.max_new_tokens)


if __name__ == "__main__":
    main()
