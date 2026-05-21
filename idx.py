import json
from transformers import AutoTokenizer
import json
import pandas as pd
import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH  = os.path.join(BASE_DIR, "input/")

with open(f'{INPUT_PATH}/Vocabulary.json', 'r', encoding='utf-8') as f:
    vocab = json.load(f)

token_id_to_vocab_idx = {v: i for i, v in enumerate(vocab.values())}

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

df = pd.read_csv(f'{INPUT_PATH}/captions.txt')

idx = {}
for i, row in df.iterrows():
    token_ids = tokenizer.encode(row['caption'])
    vocab_indices = tuple(token_id_to_vocab_idx[tid] for tid in token_ids if tid in token_id_to_vocab_idx)
    idx[f"idx{i}"] = vocab_indices


with open('idx.json', 'w', encoding='utf-8') as f:
    json.dump({k: list(v) for k, v in idx.items()}, f, ensure_ascii=False, indent=4)
    