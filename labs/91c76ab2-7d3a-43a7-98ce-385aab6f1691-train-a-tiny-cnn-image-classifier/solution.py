import torch
import torch.nn as nn
import torch.optim as optim


class TinyCNN(nn.Module):
    """Small CNN: Conv2d -> ReLU -> pool -> (optional extras) -> Linear."""

    def __init__(self, img_size=8, n_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )
        pooled_size = img_size // 2
        self.classifier = nn.Linear(8 * pooled_size * pooled_size, n_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Вытягиваем карты признаков в плоский вектор (N, features)
        return self.classifier(x)


def build_model(img_size=8, n_classes=2):
    """Return an instance of your TinyCNN (or equivalent nn.Module)."""
    torch.manual_seed(0)
    return TinyCNN(img_size=img_size, n_classes=n_classes)


def train_model(model, train_x, train_y, epochs=15, lr=0.01, batch_size=32, seed=0):
    """Train model on train_x/train_y and return the trained model.

    Args:
        model: nn.Module from build_model
        train_x: FloatTensor (N, 1, H, W)
        train_y: LongTensor (N,)
        epochs: number of full passes over the data
        lr: optimizer learning rate
        batch_size: mini-batch size
        seed: RNG seed for shuffling / init determinism

    Returns:
        Trained model (same instance is fine).
    """
    torch.manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    n_samples = train_x.size(0)
    model.train()

    with torch.enable_grad():
        for _ in range(epochs):
            # Перемешиваем индексы на каждой эпохе детерминированно
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start:start + batch_size]
                batch_x = train_x[idx]
                batch_y = train_y[idx].long()

                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

    model.eval()
    return model
