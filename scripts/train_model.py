import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.io import read_image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt


#=============== paths ===============


IMAGE_DIR = "data/images"
TRAIN_CSV = "dataset/train.csv"
TEST_CSV = "dataset/test.csv"

OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


#====== load csv dataset ==========

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

classes = sorted(train_df["label"].unique())
class_to_idx = {c: i for i, c in enumerate(classes)}

train_df["label"] = train_df["label"].map(class_to_idx)
test_df["label"] = test_df["label"].map(class_to_idx)

print("Classes:", classes)


# ========= dataset class ==============


class LandUseDataset(Dataset):

    def __init__(self, df):

        self.df = df

        self.transform = transforms.Compose([
            transforms.Resize((128,128)),
            transforms.Normalize(
                mean=[0.5,0.5,0.5],
                std=[0.5,0.5,0.5]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        img_path = os.path.join(IMAGE_DIR, row["image"])

        image = read_image(img_path).float() / 255.0

        image = self.transform(image)

        label = row["label"]

        return image, label



# ========== data loaders =============


train_dataset = LandUseDataset(train_df)
test_dataset = LandUseDataset(test_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32
)


#========= CNN model ================


class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(3,16,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(

            nn.Linear(64*16*16,128),
            nn.ReLU(),
            nn.Linear(128,len(classes))
        )


    def forward(self,x):

        x = self.conv(x)

        x = x.view(x.size(0),-1)

        x = self.fc(x)

        return x


# =========== device =============

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

model = CNN().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

#=============training loop ==================

EPOCHS = 5

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} Loss: {running_loss:.4f}")


#================ evaluation ==================

model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        preds = torch.argmax(outputs,1).cpu().numpy()

        y_pred.extend(preds)
        y_true.extend(labels.numpy())


#================== metrics ==============

acc = accuracy_score(y_true,y_pred)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted"
)

print("\nAccuracy:", acc)
print("F1 Score:", f1)


# ========= confusion martix ==================

cm = confusion_matrix(y_true,y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=classes,
    yticklabels=classes
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

plt.close()


#=============== save model ===============

torch.save(
    model.state_dict(),
    os.path.join(
        MODEL_DIR,
        "landuse_cnn.pth"
    )
)
