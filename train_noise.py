import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import scipy.stats as st
from utils import cal_output, Normalize, OPT_PATH
from torchvision import models
from dataset import ImageNetFolder
from losses import LogitLoss
from tqdm import *

def _TI_kernel():
    def gkern(kernlen=15, nsig=3):
        x = np.linspace(-nsig, nsig, kernlen)  # 生成[-nsig, nsig]均匀分布的数列,间隔相等
        kern1d = st.norm.pdf(x)  # 正态分布中取值
        kernel_raw = np.outer(kern1d, kern1d)  # 两向量外积
        kernel = kernel_raw / kernel_raw.sum()
        return kernel
    channels=3
    kernel_size=5
    kernel = gkern(kernel_size, 3).astype(np.float32)
    gaussian_kernel = np.stack([kernel, kernel, kernel])
    gaussian_kernel = np.expand_dims(gaussian_kernel, 1)
    gaussian_kernel = torch.from_numpy(gaussian_kernel)
    return gaussian_kernel

model = nn.Sequential(Normalize(), getattr(models, 'vgg19_bn')(weights='DEFAULT')).eval()
# model = nn.Sequential(Normalize(), getattr(models, 'resnet50')(weights='IMAGENET1K_V2')).eval()
for param in model[1].parameters():
    param.requires_grad = False
model.cuda()
# loss = nn.CrossEntropyLoss()
loss = LogitLoss()
local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(0.2, 1))
local_transform_large = torchvision.transforms.RandomResizedCrop(224, scale=(0.85, 0.95))
random_crop = transforms.RandomCrop(112, padding=48, padding_mode='constant', fill=0)
rotation_transform = torchvision.transforms.RandomRotation(5, expand=True)
color_jitter = transforms.ColorJitter(0.1, 0.1, 0.1, 0.1)
jitter_transform = transforms.RandomApply([color_jitter], p=0.2)
flip_transform = transforms.RandomHorizontalFlip(p=0.2)

gaussian_kernel = _TI_kernel().cuda()

# label = torch.Tensor([7]).long().cuda()
labels = torch.Tensor([972]).long().cuda()

# noise = torch.empty(1, 3, 224, 224).uniform_(-0.5, 0.5) + torch.Tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
# noise = torch.normal(mean=0.5, std=0.5, size=(1, 3, 224, 224))
# noise = torch.ones(1, 3, 224, 224) * 0.5
noise = torch.empty(1, 3, 224, 224).uniform_(0, 1)
# noise = torch.from_numpy(np.load('/root/autodl-tmp/tmp/output/noise_2000.npy'))
# noise = torch.from_numpy(np.load('/root/su/tmp/output/noise.npy'))
np.save(os.path.join(OPT_PATH, 'noise_ori'), noise.detach().cpu().numpy())

noise = noise.cuda()
noise.requires_grad_()
opt = optim.Adam([noise], lr=0.1)
kl = nn.KLDivLoss(reduction='batchmean')

mn = 999999999
mx = 0
stall = 0
prev_logit = None
prev_noise = None
# fake_labels = torch.empty(noise.shape[0]).uniform_(0, 1000).long().cuda()
# while (fake_labels == labels).sum() > 0:
#     fake_labels = (fake_labels != labels) * fake_labels + (fake_labels == labels) * torch.empty(fake_labels.shape).uniform_(0, 1000).long()
for step in tqdm(range(2000)):
    # noise_crop = random_crop(noise)
    noise_crop = local_transform(noise)
    # noise_crop = jitter_transform(noise_crop)
    # noise_crop = noise_crop + torch.empty_like(noise_crop).uniform_(-10./255, 10./255)  # add noise
    noise_crop = flip_transform(noise_crop)

    logits = model(noise_crop)
    # l = logit[0][label] * 1.0
    loss = 0
    # loss += logits.gather(1, labels.unsqueeze(1)).squeeze(1).mean() * 1.0
    loss -= logits.gather(1, labels.unsqueeze(1)).squeeze(1).mean()

    sfm = F.softmax(logits, dim=1)
    if (step + 1) % 200 == 0:
        print('pred: {}, conf: {}, step: {}'.format(logits[0].argmax(dim=0), sfm[0].max(dim=0)[0], step+1))
        np.save(os.path.join(OPT_PATH, 'noise_{}'.format(step+1)), noise.detach().cpu().numpy())

    # np.save(os.path.join(OPT_PATH, 'noise_{}'.format(step+1)), noise.detach().cpu().numpy())

    # if target_label is None:
    #     target_label = np.random.randint(0, 1000)
    #     while target_label == label:
    #         target_label = np.random.randint(0, 1000)

    # fake_confs = F.softmax(logits).gather(1, fake_labels.unsqueeze(1).long()).squeeze(1)
    # change = (fake_confs > 0.6).long()
    # fake_labels = (1. - change) * fake_labels + change * torch.empty(fake_labels.shape).uniform_(0, 1000).long().cuda()
    # while (fake_labels == labels).sum() > 0:
    #     fake_labels = (fake_labels != labels) * fake_labels + (fake_labels == labels) * torch.empty(fake_labels.shape).uniform_(0, 1000).long()

    # loss -= logits.gather(1, fake_labels.unsqueeze(1).long()).squeeze(1).mean() * 1.0

    # if fake_confs[0] > 0.6:
    #     print('pred: {}, conf: {}, step: {}, f_lable: {}'.format(logits[0].argmax(dim=0), fake_confs[0], step+1, fake_labels[0]))

    # if conf > 0.6:
    #     print('pred: {}, conf: {}, step: {}, tlable: {}'.format(logit.argmax(dim=1).data, conf, step+1, target_label))
    #     np.save(os.path.join(OPT_PATH, 'noise_{}'.format(step+1)), noise.detach().cpu().numpy())
    #     target_label = np.random.randint(0, 1000)
    #     while target_label == label:
    #         target_label = np.random.randint(0, 1000)
    # l -= logit[0][target_label] * 1.0

    # if prev_logit is None:
    #     prev_logit = logit.data
    # else:
    #     l += torch.nn.functional.cosine_similarity(logit, prev_logit).mean() * 1.0

    # if prev_noise is None:
    #     prev_noise = noise
    # else:
    #     l += torch.nn.functional.cosine_similarity(noise.view(1, -1), prev_noise.view(1, -1)).mean() * 10
    
    # l = logit[0][label] + logit.max(dim=1).values * 0.1
    # if prev_logit is None:
    #     prev_logit = logit.data
    # else:
    #     l -= kl(F.log_softmax(logit, dim=1), F.softmax(prev_logit, dim=1)) * 0.001
    #     l -= kl(F.log_softmax(prev_logit, dim=1), F.softmax(logit, dim=1)) * 0.001
    #     prev_logit = logit.data
    
    # update noise
    opt.zero_grad()
    loss.backward()
    opt.step()

    # noise.data = rotation_transform(noise.data)

    # noise.data = jitter_transform(noise.data)

    # c = np.random.rand(1)
    # if c <= 0.01:
    #     # noise.data = local_transform_large(noise.data)  # random crop
    #     noise.data = F.conv2d(noise, gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
        
    # noise.data = flip_transform(noise.data)

    # noise.data = noise.data + torch.empty_like(noise).uniform_(-20./255, 20./255)  # add noise

    noise.data = noise.data.clamp(0, 1)

    # if (step + 1) % 5 == 0:
    #     mn = l.sum()
    #     print(mn.data)
    #     print('pred: {}, conf: {}, step: {}, tlable: {}'.format(logit.argmax(dim=1).data, F.softmax(logit).max(), step+1, target_label))
    #     np.save(os.path.join(OPT_PATH, 'noise_{}'.format(step+1)), noise.detach().cpu().numpy())
    # else:
    #     stall += 1
    
    # if stall > 10:
    #     noise.data = noise.data + torch.empty_like(noise).uniform_(-10./255, 10./255)  # add noise
    #     c = np.random.rand(1)
    #     if c <= 0.1:
    #         noise.data = local_transform(noise.data)  # random crop
    # np.save(os.path.join(OPT_PATH, 'noise_{}'.format(step + 1)), noise.detach().cpu().numpy())
    
np.save(os.path.join(OPT_PATH, 'noise_last'), noise.detach().cpu().numpy())