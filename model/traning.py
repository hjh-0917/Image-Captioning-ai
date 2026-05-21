import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import time
import os
import torchvision.transforms as transforms
import json
import pandas as pd
import matplotlib.pyplot as plt




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device currently in use: {device}")


BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH  = os.path.join(BASE_DIR, "input/")
WORKING_PATH = os.path.join(BASE_DIR, "working/")
IMAGE_FOLDER = os.path.join(BASE_DIR, "input/Images/")
CHECKPOINT_META = os.path.join(WORKING_PATH, "checkpoint_meta.json")

os.makedirs(WORKING_PATH, exist_ok=True)

with open(os.path.join(INPUT_PATH, 'Vocabulary.json'), 'r', encoding='utf-8') as f:
    vocab = json.load(f)
with open(os.path.join(INPUT_PATH, 'idx.json'), 'r', encoding='utf-8') as f:
    idx = json.load(f)

idx_to_token = list(vocab.keys())
word_count = len(idx_to_token)
print(f"word_count: {word_count}")
print(f"Hoping for a lucky guess loss: {torch.log(torch.tensor(word_count)).item():.4f}")



def save_checkpoint(epoch, loss_history):
    torch.save(model1.state_dict(), os.path.join(WORKING_PATH, "latest.pth"))
    meta = {"last_epoch": epoch, "loss_count": len(loss_history)}
    with open(CHECKPOINT_META, 'w') as f:
        json.dump(meta, f)
    print(f"save checkpoint: epoch {epoch}")


def load_checkpoint():
    if os.path.exists(CHECKPOINT_META):
        with open(CHECKPOINT_META, 'r') as f:
            meta = json.load(f)
        start_epoch = meta["last_epoch"] + 1
        weight_path = os.path.join(WORKING_PATH, "latest.pth")
        if os.path.exists(weight_path):
            state_dict = torch.load(weight_path, map_location=device)
            model1.load_state_dict(state_dict)
            print(f"Loading previous session: epoch {meta['last_epoch']}")
        return start_epoch
    else:
        print("new start")
        return 0


def make_cnn_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
        nn.MaxPool2d(2, 2)
    )


class algorithem1(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn_model = nn.Sequential(
            make_cnn_block(3,   64),
            make_cnn_block(64,  128),
            make_cnn_block(128, 256),
            make_cnn_block(256, 512),
            make_cnn_block(512, 512),
            nn.AdaptiveAvgPool2d((14, 14))
        )
        self.image_to_features = nn.Linear(512, 768)
        self.word_embedding = nn.Embedding(word_count, 768)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=768, nhead=8),
            num_layers=4
        )
        self.llm_model = nn.Sequential(nn.Linear(768, word_count))

    def forward(self, img_feat, previous_embedding_ids):
        word_feat = self.word_embedding(previous_embedding_ids)
        tgt_len = word_feat.size(0)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(device)
        output = self.decoder(tgt=word_feat, memory=img_feat, tgt_mask=tgt_mask)
        return self.llm_model(output)


model1 = algorithem1().to(device)
start_epoch = load_checkpoint()
optimizer = optim.Adam(model1.parameters(), lr=0.0001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
CrossEntropyLoss = nn.CrossEntropyLoss()

transform = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.ToTensor()
])

df = pd.read_csv(os.path.join(INPUT_PATH, 'captions.txt'))
loss_history = []
start = time.time()

for epoch in range(start_epoch, 100):
    epoch_loss = []
    df = df.sample(frac=1)

    for i, row in df.iterrows():
        img_path = os.path.join(IMAGE_FOLDER, row['image'])
        try:
            img = Image.open(img_path).convert("RGB")
            img = transform(img).unsqueeze(0).to(device)

            img_feat = model1.cnn_model(img)
            img_feat = img_feat.flatten(2).permute(2, 0, 1)
            img_feat = model1.image_to_features(img_feat)

            optimizer.zero_grad()

            caption = idx[f"idx{i}"]
            input_tensor = torch.tensor(caption[:-1], dtype=torch.long).unsqueeze(1).to(device)
            label_tensor = torch.tensor(caption[1:],  dtype=torch.long).to(device)

            output1 = model1(img_feat, input_tensor)
            output1 = output1.squeeze(1)
            loss = CrossEntropyLoss(output1, label_tensor)

            loss_history.append(loss.item())
            epoch_loss.append(loss.item())

            if i % 10 == 0:
                end = time.time()
                print(f"epoch : {epoch} | loss:{loss.item():.4f} | {i} image | time : {end - start:.2f}")

            loss.backward()
            optimizer.step()
        except Exception as e:
            print(f"error: {e}")
            continue

    avg_loss = sum(epoch_loss) / len(epoch_loss)
    print(f"epoch {epoch} average loss: {avg_loss:.4f}")

    epoch_dir = os.path.join(WORKING_PATH, f"{epoch}epoch/")
    os.makedirs(epoch_dir, exist_ok=True)
    torch.save(model1.state_dict(), os.path.join(epoch_dir, f"p{epoch}.pth"))

    plt.figure(figsize=(10, 5))
    plt.plot(epoch_loss)
    plt.ylim(0, 12)
    plt.title(f'Loss History - Epoch {epoch} | avg: {avg_loss:.4f}')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.savefig(os.path.join(epoch_dir, f"loss_graph_epoch_{epoch}.png"))
    plt.close()

    save_checkpoint(epoch, loss_history)
    scheduler.step()