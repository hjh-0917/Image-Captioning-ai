import pandas as pd
from transformers import AutoTokenizer
import json
import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH  = os.path.join(BASE_DIR, "input/")

df = pd.read_csv(f'{INPUT_PATH}/captions.txt')  # Flickr8k captions.txt
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

dict = {}
redict = {}

for caption in df['caption']:  
    tokens = tokenizer.tokenize(caption)
    token_ids = tokenizer.encode(caption)
    
    dict["CLS"] = token_ids[0]
    redict[token_ids[0]] = "CLS"
    
    for i, token in enumerate(tokens):
        dict[token] = token_ids[i+1]
        redict[token_ids[i+1]] = token
    
    dict["SEP"] = token_ids[-1]
    redict[token_ids[-1]] = "SEP"

with open('Vocabulary.json', 'w', encoding='utf-8') as f:
    json.dump(dict, f, ensure_ascii=False, indent=4)
with open('revocabulary.json', 'w', encoding='utf-8') as f:
    json.dump(redict, f, ensure_ascii=False, indent=4)


    
