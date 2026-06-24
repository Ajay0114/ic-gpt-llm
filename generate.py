import torch
from tokenizers import Tokenizer
from model import GPT
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="model_final.pt")
parser.add_argument("--max_len", type=int, default=150)
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top_k", type=int, default=40)
parser.add_argument("--top_p", type=float, default=0.9)
args = parser.parse_args()

@torch.no_grad()
def generate(model, tok, prompt):
    model.eval()
    ids = tok.encode(prompt).ids
    ids = torch.tensor([ids]).cuda()

    for _ in range(args.max_len):
        logits, _ = model(ids)
        logits = logits[:, -1, :] / args.temperature

        top_k = torch.topk(logits, args.top_k)
        logits_filtered = torch.full_like(logits, float("-inf"))
        logits_filtered.scatter_(1, top_k.indices, top_k.values)

        probs = torch.softmax(logits_filtered, dim=-1)
        next_id = torch.multinomial(probs, 1)

        ids = torch.cat([ids, next_id], dim=1)

    return tok.decode(ids[0].tolist())

def main():
    tok = Tokenizer.from_file("out/tokenizer.json")
    vocab = tok.get_vocab_size()

    model = GPT(vocab).cuda()
    model.load_state_dict(torch.load(args.model))
    model.eval()

    while True:
        prompt = input("\nEnter prompt (or type 'exit'): ")
        if prompt.lower() == "exit":
            break

        print("\n=== MODEL OUTPUT ===\n")
        print(generate(model, tok, prompt))

if __name__ == "__main__":
    main()
