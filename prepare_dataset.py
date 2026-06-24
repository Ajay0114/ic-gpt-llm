# prepare_dataset.py
from datasets import load_dataset
import os
import re
from tqdm import tqdm

OUT_DIR = "data"
OUT_FILE = os.path.join(OUT_DIR, "train.txt")
os.makedirs(OUT_DIR, exist_ok=True)

def clean(s):
    s = s.replace("\n", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s

def gather_dolly(limit=12000):
    # Dolly 15k instruction-response pairs
    ds = load_dataset("databricks/dolly_v2", split="train[:%d]" % limit) if False else None
    # databricks/dolly-15k in older examples; some hubs vary. As a fallback use databricks/dolly-15k if available.
    try:
        ds = load_dataset("databricks/dolly-15k", split=f"train[:{limit}]")
    except Exception:
        try:
            ds = load_dataset("databricks/dolly-15k", split="train")
        except Exception:
            ds = None
    out = []
    if ds is not None:
        for ex in tqdm(ds, desc="dolly", leave=False):
            inst = ex.get("instruction") or ex.get("prompt") or ex.get("input") or ex.get("text") or ""
            resp = ex.get("output") or ex.get("response") or ex.get("completion") or ""
            if inst and resp:
                out.append((clean(inst), clean(resp)))
    return out

def gather_squad(limit=5000):
    # Use SQuAD v1 (question -> answer)
    try:
        ds = load_dataset("squad", split=f"train[:{limit}]")
    except Exception:
        ds = load_dataset("squad", split="train")
    out = []
    for ex in tqdm(ds, desc="squad", leave=False):
        q = clean(ex["question"])
        answers = ex["answers"]["text"]
        if len(answers) > 0:
            a = clean(answers[0])
            out.append((q, a))
            if len(out) >= limit: break
    return out

def gather_wikitext_summaries(limit=5000):
    # Use WikiText to create (instruction: "Summarize") pairs
    try:
        ds = load_dataset("wikitext", "wikitext-103-v1", split="train[:1%]")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-103-v1", split="train")
    out = []
    for i, ex in enumerate(tqdm(ds, desc="wikitext", leave=False)):
        txt = clean(ex.get("text",""))
        if len(txt) < 200: continue
        snippet = txt[:800]
        out.append(("Summarize the following text: " + snippet, "SUMMARY: "))
        if len(out) >= limit: break
    return out

def write_all(pairs, path):
    with open(path, "w", encoding="utf-8") as f:
        for instr, resp in pairs:
            f.write("<BOS> <INST> " + instr + " <SEP> <RESPONSE> " + resp + " <EOS>\n")

def main():
    print("Preparing dataset...")
    pairs = []
    # Dolly (if available)
    try:
        dolly = gather_dolly(limit=8000)
        print("Dolly:", len(dolly))
        pairs += dolly
    except Exception as e:
        print("Dolly load failed:", e)

    # SQuAD QAs
    try:
        squad = gather_squad(limit=5000)
        print("SQuAD:", len(squad))
        pairs += squad
    except Exception as e:
        print("SQuAD load failed:", e)

    # WikiText summaries small slice
    try:
        wiki = gather_wikitext_summaries(limit=5000)
        print("WikiText:", len(wiki))
        pairs += wiki
    except Exception as e:
        print("Wiki load failed:", e)

    # fallback: if pairs empty, create small toy examples
    if len(pairs) == 0:
        print("No external datasets available — creating fallback examples.")
        pairs = [
            ("Say hello and offer help", "Hi — how can I assist you today?"),
            ("What is cloud computing?", "Cloud computing means running software and storing data on remote servers over the internet instead of your local computer."),
            ("Explain Kubernetes in simple words", "Kubernetes is a system that helps run many copies of your app across many machines and keeps them healthy automatically."),
        ] * 100

    # write
    write_all(pairs, OUT_FILE)
    print("Total samples written:", len(pairs))
    print("Saved:", OUT_FILE)

if __name__ == "__main__":
    main()
