import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
import matplotlib.pyplot as plt
from modules.train import Trainer
from modules.dataset import prepare_df

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
CSV_PATH = "unified_moderation_dataset.csv"
DATASET_TRAIN_SIZE = 20
BATCH_SIZE, MAX_LEN, EPOCHS, LR, SEED = 16, 256, 5, 2e-5, 42

df_train, df_test = prepare_df(CSV_PATH, train_size=DATASET_TRAIN_SIZE)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.enc = tokenizer(texts.tolist(), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
        self.labels = torch.tensor(labels.values, dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.enc.items()}, self.labels[idx]

train_loader = DataLoader(TextDataset(df_train["text"], df_train["moderate"]), batch_size=BATCH_SIZE)
test_loader = DataLoader(TextDataset(df_test["text"], df_test["moderate"]), batch_size=BATCH_SIZE)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
optimizer = AdamW(model.parameters(), lr=LR)
scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=EPOCHS * len(train_loader))

history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
Trainer.train(model, train_loader, test_loader, optimizer, scheduler, EPOCHS, history)

plt.plot(history["loss"], label="Treino")
plt.plot(history["val_loss"], label="Validação")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("resultados.png", dpi=150)
plt.show()
