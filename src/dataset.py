import os
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

LABEL_MAP = {"happy": 0, "angry": 1, "surprise": 2}
MOOD_NAMES = ["happy", "grumpy", "surprised"]

train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

eval_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def collect(split_dir):
    items = []
    for folder, label in LABEL_MAP.items():
        folder_path = os.path.join(split_dir, folder)
        for file in sorted(os.listdir(folder_path)):
            items.append((os.path.join(folder_path, file), label))
    return items


class MoodDataset(Dataset):
    def __init__(self, items, transform=None):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        file_path, label = self.items[index]
        image = Image.open(file_path).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_loaders(data_root, batch_size=64, val_size=0.15, seed=42, num_workers=2):
    train_items = collect(os.path.join(data_root, "train"))
    test_items = collect(os.path.join(data_root, "test"))

    labels = [label for _, label in train_items]
    train_part, val_part = train_test_split(
        train_items, test_size=val_size, stratify=labels, random_state=seed
    )

    train_ds = MoodDataset(train_part, transform=train_tf)
    val_ds = MoodDataset(val_part, transform=eval_tf)
    test_ds = MoodDataset(test_items, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader