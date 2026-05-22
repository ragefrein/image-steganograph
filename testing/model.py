
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import pywt
import os
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torchvision.models as models
MSG_LEN = 32
class Encoder(nn.Module):
    def __init__(self, msg_len_ecc=MSG_LEN*3):
        super().__init__()
        in_ch = 6 + msg_len_ecc
        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 6, 1)
        )
    def forward(self, LH, HL, msg):
        x = torch.cat([LH, HL], dim=1)
        B, C, H, W = x.shape
        msg = msg.view(B, msg.size(1), 1, 1).expand(B, -1, H, W)
        x = torch.cat([x, msg], dim=1)
        x = self.conv1(x)
        out = self.net(x)
        delta_LH = torch.tanh(out[:, :3])
        delta_HL = torch.tanh(out[:, 3:])
        return delta_LH, delta_HL 

class Decoder(nn.Module):
    def __init__(self, msg_len):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(6, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(64, msg_len)

    def forward(self, LH, HL):
        x = torch.cat([LH, HL], dim=1)
        x = self.net(x)
        x = x.view(x.size(0), -1)
        return torch.sigmoid(self.fc(x))

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights='DEFAULT').features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg.to(DEVICE)
    def forward(self, x, y):
        return F.mse_loss(self.vgg(x), self.vgg(y)) 

class ImageDataset(Dataset):
    def __init__(self, folder):
        self.paths = []
        for f in os.listdir(folder):
            path = os.path.join(folder, f)
            if os.path.isfile(path) and f.lower().endswith(('.png', '.jpg', '.jpeg')):
                self.paths.append(path)
        self.transform = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor()
        ])
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)
def ecc_encode(msg):
    return msg.repeat_interleave(3, dim=1)

def ecc_decode(msg):
    msg = msg.view(msg.size(0), -1, 3)
    return (msg.mean(dim=2) > 0.5).float()

def psnr(x, y):
    mse = torch.mean((x - y) ** 2)
    return 10 * torch.log10(1 / mse)

def bit_accuracy(pred, gt):
    return (pred.round() == gt).float().mean()

def match_size(src, target):
    return F.interpolate(src, size=target.shape[2:], mode='bilinear', align_corners=False)

def dwt_batch(x):
    """Haar Wavelet Transform murni menggunakan operasi tensor PyTorch"""
    x_00 = x[:, :, 0::2, 0::2]
    x_01 = x[:, :, 0::2, 1::2]
    x_10 = x[:, :, 1::2, 0::2]
    x_11 = x[:, :, 1::2, 1::2]
    
    LL = (x_00 + x_01 + x_10 + x_11) / 2.0
    HL = (x_00 - x_01 + x_10 - x_11) / 2.0
    LH = (x_00 + x_01 - x_10 - x_11) / 2.0
    HH = (x_00 - x_01 - x_10 + x_11) / 2.0
    
    return LL, LH, HL, HH

def idwt_batch(LL, LH, HL, HH):
    """Inverse Haar Wavelet Transform murni menggunakan operasi tensor PyTorch"""
    B, C, H, W = LL.shape
    out = torch.zeros(B, C, H * 2, W * 2, device=LL.device)
    
    out[:, :, 0::2, 0::2] = (LL + HL + LH + HH) / 2.0
    out[:, :, 0::2, 1::2] = (LL - HL + LH - HH) / 2.0
    out[:, :, 1::2, 0::2] = (LL + HL - LH - HH) / 2.0
    out[:, :, 1::2, 1::2] = (LL - HL - LH + HH) / 2.0
    
    return out