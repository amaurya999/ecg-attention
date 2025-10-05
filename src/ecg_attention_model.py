import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# 1. Dataset (Mock Example)
# ----------------------------
num_samples = 5000
seq_len = 250
num_classes = 5

X = np.random.randn(num_samples, seq_len).astype(np.float32)
y = np.random.randint(0, num_classes, num_samples).astype(np.long)

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]).unsqueeze(0), torch.tensor(self.y[idx])

train_loader = DataLoader(ECGDataset(X[:4000], y[:4000]), batch_size=64, shuffle=True)
val_loader = DataLoader(ECGDataset(X[4000:], y[4000:]), batch_size=64)

# ----------------------------
# 2. Attention Layer
# ----------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        weights = torch.tanh(self.attn(x))
        weights = torch.softmax(weights, dim=1)
        out = (x * weights).sum(dim=1)
        return out, weights

# ----------------------------
# 3. Model
# ----------------------------
class ECGClassifier(nn.Module):
    def __init__(self):
        super(ECGClassifier, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(64, 128, batch_first=True, bidirectional=True)
        self.attn = Attention(256)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        attn_out, weights = self.attn(lstm_out)
        out = self.fc(attn_out)
        return out, weights

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ECGClassifier().to(device)

# ----------------------------
# 4. Training
# ----------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(3):
    model.train()
    total_loss = 0
    for signals, labels in train_loader:
        signals, labels = signals.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs, _ = model(signals)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# ----------------------------
# 5. Evaluation
# ----------------------------
model.eval()
correct, total = 0, 0
for signals, labels in val_loader:
    signals, labels = signals.to(device), labels.to(device)
    outputs, _ = model(signals)
    preds = outputs.argmax(dim=1)
    correct += (preds == labels).sum().item()
    total += labels.size(0)
print(f"Validation Accuracy: {correct/total:.4f}")

# ----------------------------
# 6. Attention Visualization
# ----------------------------
signals, labels = next(iter(val_loader))
signals = signals.to(device)
_, weights = model(signals)
weights = weights[0].detach().cpu().numpy().flatten()
plt.plot(signals[0].cpu().numpy().flatten(), label="ECG Signal")
plt.plot(weights*np.max(signals[0].cpu().numpy()), label="Attention", alpha=0.7)
plt.legend()
plt.show()
