import json, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.v2 as T
import re

MAX_LEN = 60
PAD, BOS, EOS, UNK = 0, 1, 2, 3

def tokenize(text):
    return re.findall(r"[a-z0-9']+|[.,!?;:]", text.lower())

class DescribeIt(Dataset):
    def __init__(self, root, split="train", train_aug=None):
        self.split = split
        self.root = root
        self.ids = json.load(open(f"{root}/splits/{split}_ids.json"))
        caps = json.load(open(f"{root}/splits/captions.json"))[split]
        self.caps = [caps[str(i)] for i in self.ids]
        self.stoi = json.load(open(f"{root}/splits/vocab.json"))["stoi"]
        self.labels = np.load(f"{root}/splits/objpos_{split}.npy")
        self.images = None                       # opened lazily (safe with workers)
        aug = (split == "train") if train_aug is None else train_aug
        # no horizontal flips: they would break the left/right labels
        self.aug = T.Compose([
            T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            T.ColorJitter(0.2, 0.2, 0.2),
        ]) if aug else None
        self.norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.ids)

    def encode(self, text):
        toks = [self.stoi.get(t, UNK) for t in tokenize(text)][:MAX_LEN - 2]
        ids = [BOS] + toks + [EOS]
        n = len(ids)
        return torch.tensor(ids + [PAD] * (MAX_LEN - n)), n

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(f"{self.root}/splits/images_{self.split}.npy", mmap_mode="r")
        img = torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1)   # uint8 CHW
        if self.aug:
            img = self.aug(img)
        img = self.norm(img.float() / 255.0)
        cap, n = self.encode(self.caps[i])
        obj = torch.from_numpy(self.labels[i]).float()                       # (80, 3)
        return img, cap, n, obj, self.ids[i]

def make_loader(root, split="train", batch_size=64, num_workers=2, seed=42):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(DescribeIt(root, split), batch_size=batch_size,
                      shuffle=(split == "train"), num_workers=num_workers,
                      drop_last=(split == "train"), generator=g, pin_memory=True)
