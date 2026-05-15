import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import torchvision.transforms as transforms
import torch.nn.functional as F
from torch.utils import model_zoo
from torchvision import models
from PIL import Image
from utils import cal_output, NIPS_DATA, OPT_PATH, cal_1d_entropy, cal_contrast, Normalize
from torchvision.models import resnet50, densenet121, inception_v3, vgg16_bn, vgg19_bn, resnet152, mobilenet_v3_large
from dataset import ImageNetFolder
import argparse
import timm
import pretrainedmodels
from importlib import import_module
import ssl
ssl._create_default_https_context = ssl._create_unverified_context


trans = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/ff5182599937c1ec.png'
img = Image.open(img_path).convert('RGB')
img = trans(img)

norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
dataset = ImageNetFolder()
models = []

# normal models
# model = resnet50(pretrained=True).eval().cuda()
# models.append(model)
# model = densenet121(pretrained=True).eval().cuda()
# model = inception_v3(pretrained=True, transform_input=True).eval().cuda()
# model = vgg16_bn(pretrained=True).eval().cuda()
# model = resnet152(pretrained=True).eval().cuda()
# models.append(model)
# model = vgg19_bn(pretrained=True).eval().cuda()
# model = mobilenet_v3_large(pretrained=True).eval().cuda()
# model = timm.create_model('pnasnet5large',pretrained=True).eval().cuda()  # PNASNet
# model =  pretrainedmodels.__dict__['senet154'](num_classes=1000, pretrained='imagenet').eval().cuda()  # SENet

# robust models
################################ adv_inception_v3 ################################
# https://github.com/huggingface/pytorch-image-models/blob/d8e69206be253892b2956341fea09fdebfaae4e3/timm/models/inception_v3.py
# model = timm.create_model('adv_inception_v3', pretrained=True).eval().cuda()
# models.append(model)
################################ ens_adv_inception_resnet_v2 ################################
# https://github.com/huggingface/pytorch-image-models/blob/d8e69206be253892b2956341fea09fdebfaae4e3/timm/models/inception_resnet_v2.py
# model = timm.create_model('ens_adv_inception_resnet_v2', pretrained=True).eval().cuda()
# model = timm.create_model('ens_adv_inception_resnet_v2', pretrained=False)
# model.load_state_dict(torch.load('/root/models/ckpts/ens_adv_inception_resnet_v2.bin'))
# model = model.eval().cuda()
# models.append(model)

################################ Fast_AT ################################
# https://github.com/locuslab/fast_adversarial/tree/master/ImageNet
# model = resnet50(pretrained=False)
# checkpoint = torch.load("/root/models/ckpts/imagenet_model_weights_4px.pth.tar", map_location='cpu')
# model.load_state_dict({k[7:]: v for k, v in checkpoint['state_dict'].items()})
# model = model.eval().cuda()
# models.append(model)
################################ DeepAugment_AugMix ################################
# https://github.com/hendrycks/imagenet-r
# model = resnet50(pretrained=False)
# checkpoint = torch.load("/root/models/ckpts/deepaugment_and_augmix.pth.tar", map_location='cpu')
# model.load_state_dict({k[7:]: v for k, v in checkpoint['state_dict'].items()})
# model = model.eval().cuda()
# print(type(model))
# models.append(model)
################################ resnet50_trained_on_SIN ################################
# https://github.com/rgeirhos/texture-vs-shape
resnet50_trained_on_SIN = 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/6f41d2e86fc60566f78de64ecff35cc61eb6436f/resnet50_train_60_epochs-c8e5653e.pth.tar'
model = resnet50(pretrained=False)
model = torch.nn.DataParallel(model).eval()
checkpoint = model_zoo.load_url(resnet50_trained_on_SIN)
model.load_state_dict(checkpoint["state_dict"])
model = model.module
print(type(model))
model = nn.Sequential(Normalize(), model).eval()
models.append(model)
################################ resnet50_trained_on_SIN_and_IN ################################
# https://github.com/rgeirhos/texture-vs-shape
# resnet50_trained_on_SIN_and_IN = 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar'
# model = resnet50(pretrained=False)
# model = torch.nn.DataParallel(model).eval()
# checkpoint = model_zoo.load_url(resnet50_trained_on_SIN_and_IN)
# model.load_state_dict(checkpoint["state_dict"])
# models.append(model)

################################ HGD ################################
# https://github.com/lfz/Guided-Denoise?tab=readme-ov-file
# modelpath = '/root/Guided-Denoise-master/Exps/sample'
# sys.path.append(modelpath)
# m = import_module('model')
# config, model = m.get_model()
# checkpoint = torch.load('/root/models/ckpts/adv_inception_v3_rename.ckpt')
# if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
#     model.load_state_dict(checkpoint['state_dict'])
# else:
#     model.load_state_dict(checkpoint)
# model = model.eval().cuda()

for model in models:
    # x = norm(img).unsqueeze(0).cuda()
    output = model(img.unsqueeze(0).cuda())
    print(output.argmax(dim=1))