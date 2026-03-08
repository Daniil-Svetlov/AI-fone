import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision import models
from glob import glob
from PIL import Image
from tqdm import tqdm
import cv2
import albumentations as A

class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, filenames, transforms=None):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.filenames = filenames
        self.transforms = transforms

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = os.path.join(self.images_dir, fname)
        mask_path = os.path.join(self.masks_dir, fname)
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]
        mask = (mask > 127).astype('float32')
        image = image.transpose(2, 0, 1) / 255.0
        image = torch.from_numpy(image).float()
        image = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        return image, mask

class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super(DiceBCELoss, self).__init__()
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        dice_loss = 1 - (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)
        return bce_loss + dice_loss * 2.0

def build_model(num_classes=1):
    model = models.segmentation.deeplabv3_resnet101(weights='DEFAULT')
    model.classifier[-1] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model

def train_one_epoch(model, loader, optimizer, scaler, criterion, device):
    model.train()
    total_loss = 0
    for images, masks in tqdm(loader, desc="Train"):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            outputs = model(images)['out']
            loss = criterion(outputs, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou = 0
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Val"):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)['out']
            loss = criterion(outputs, masks)
            total_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            intersection = (preds * masks).sum()
            union = (preds + masks).clamp(0, 1).sum()
            iou = (intersection + 1e-7) / (union + 1e-7)
            total_iou += iou.item() * images.size(0)
    return total_loss / len(loader.dataset), total_iou / len(loader.dataset)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "infer"], default="train")
    parser.add_argument("--data_root", default="./dataset")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint", default="best_model.pth")
    parser.add_argument("--image", type=str)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    

    if args.mode == "train":
        img_dir = os.path.join(args.data_root, "images")
        mask_dir = os.path.join(args.data_root, "masks")
        fnames = [os.path.basename(x) for x in glob(os.path.join(img_dir, "*")) if x.lower().endswith(('.png', '.jpg', '.jpeg'))]
        random.shuffle(fnames)
        split = int(len(fnames) * 0.85)
        
        train_tf = A.Compose([
            A.Resize(512, 512),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.GridDistortion(p=0.2)
        ])
        val_tf = A.Compose([A.Resize(512, 512)])

        train_ds = SegmentationDataset(img_dir, mask_dir, fnames[:split], train_tf)
        val_ds = SegmentationDataset(img_dir, mask_dir, fnames[split:], val_tf)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

        model = build_model().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        scaler = torch.cuda.amp.GradScaler()
        criterion = DiceBCELoss()
        
        best_iou = 0
        for epoch in range(args.epochs):
            print(f"Epoch {epoch+1}/{args.epochs}")
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device)
            val_loss, val_iou = validate(model, val_loader, criterion, device)
            scheduler.step()
            
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save({"state": model.state_dict(), "iou": best_iou}, args.checkpoint)
                print(f"New best IoU: {best_iou:.4f} - Saved.")
            
            print(f"Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")

    else:
        model = build_model().to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["state"])
        model.eval()
        
        raw_img = Image.open(args.image).convert("RGB")
        w, h = raw_img.size
        img_input = raw_img.resize((512, 512))
        img_input = np.array(img_input).transpose(2, 0, 1) / 255.0
        img_input = torch.from_numpy(img_input).float().unsqueeze(0).to(device)
        img_input = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_input)
        
        with torch.no_grad():
            out = model(img_input)['out']
            prob = torch.sigmoid(out).squeeze().cpu().numpy()
        
        mask = (cv2.resize(prob, (w, h)) > 0.5).astype(np.uint8) * 255
        cv2.imwrite("output_mask.png", mask)
        
        img_cv = cv2.cvtColor(np.array(raw_img), cv2.COLOR_RGB2BGR)
        res = cv2.bitwise_and(img_cv, img_cv, mask=mask)
        cv2.imwrite("output_foreground.png", res)

if __name__ == "__main__":
    main()