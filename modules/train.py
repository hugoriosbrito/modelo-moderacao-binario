import torch
from tqdm.auto import tqdm

class Trainer:
    @staticmethod
    def train(model, train_loader, test_loader, optimizer, scheduler, epochs, history):
        for epoch in range(epochs):
            model.train()
            tot_loss, correct, total = 0.0, 0, 0
            for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                out = model(**inputs, labels=labels)
                optimizer.zero_grad()
                out.loss.backward()
                optimizer.step()
                scheduler.step()
                tot_loss += out.loss.item() * len(labels)
                correct += (out.logits.argmax(-1) == labels).sum().item()
                total += len(labels)
            history["loss"].append(tot_loss / total)
            history["acc"].append(correct / total)

            model.eval()
            v_loss, v_corr, v_tot = 0.0, 0, 0
            with torch.no_grad():
                for inputs, labels in test_loader:
                    out = model(**inputs, labels=labels)
                    v_loss += out.loss.item() * len(labels)
                    v_corr += (out.logits.argmax(-1) == labels).sum().item()
                    v_tot += len(labels)
            history["val_loss"].append(v_loss / v_tot)
            history["val_acc"].append(v_corr / v_tot)
            print(f"Epoch {epoch+1}: loss={history['loss'][-1]:.4f} acc={history['acc'][-1]:.4f} | val_loss={history['val_loss'][-1]:.4f} val_acc={history['val_acc'][-1]:.4f}")
