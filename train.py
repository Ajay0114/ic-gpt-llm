import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from model import GPT
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--max_steps", type=int, default=5000)
parser.add_argument("--block_size", type=int, default=256)
parser.add_argument("--save_every", type=int, default=500)
args = parser.parse_args()

class TextDataset(Dataset):
    def __init__(self, ids, block):
        self.ids = ids
        self.block = block

    def __len__(self):
        return len(self.ids) - self.block - 1

    def __getitem__(self, idx):
        x = torch.tensor(self.ids[idx:idx+args.block_size])
        y = torch.tensor(self.ids[idx+1:idx+1+args.block_size])
        return x, y

def main():
    print("Loading tokenizer...")
    tok = Tokenizer.from_file("out/tokenizer.json")
    vocab = tok.get_vocab_size()
    print("Vocab size:", vocab)

    print("Encoding dataset to ids...")
    with open("data/train.txt", "r") as f:
        text = f.read()
    ids = tok.encode(text).ids

    ds = TextDataset(ids, args.block_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    model = GPT(vocab).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    step = 0
    print("Training started...")

    for epoch in range(9999):
        for x, y in tqdm(dl):
            x, y = x.cuda(), y.cuda()

            logits, loss = model(x, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 50 == 0:
                print(f"Step {step} Loss {loss.item():.4f}")

            if step % args.save_every == 0 and step > 0:
                torch.save(model.state_dict(), f"checkpoint_{step}.pt")
                print(f"Saved checkpoint_{step}.pt")

            if step >= args.max_steps:
                torch.save(model.state_dict(), "model_final.pt")
                print("Training complete. Saved model_final.pt")
                return
            step += 1

if __name__ == "__main__":
    main()
