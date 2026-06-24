# train_tokenizer.py
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, normalizers
from tokenizers.processors import TemplateProcessing
import os

os.makedirs("out", exist_ok=True)
train_files = ["data/train.txt"]

tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
tokenizer.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()])
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
trainer = trainers.BpeTrainer(vocab_size=16000, special_tokens=["<PAD>","<UNK>","<BOS>","<EOS>","<INST>","<SEP>","<RESPONSE>","<SEP2>"])

tokenizer.train(files=train_files, trainer=trainer)

# Make simple single-sequence postprocessing (no pair template)
tokenizer.post_processor = TemplateProcessing(single="$A", special_tokens=[])
tokenizer.save("out/tokenizer.json")
print("Saved out/tokenizer.json")
print("Vocab size:", tokenizer.get_vocab_size())
