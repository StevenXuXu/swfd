import os
import csv
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.utils import model_zoo
import torchvision
from torchvision import models
import torchvision.datasets as datasets
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
import scipy.stats as st
import time
from PIL import Image
import glob
import matplotlib.pyplot as plt
import json
import seaborn as sns
import matplotlib.patches as mpatches
import pickle as pkl
import argparse
import timm
import pretrainedmodels
import random
from utils import OPT_PATH, NIPS_DATA, MEAN, STD, Normalize, load_ground_truth
from dataset import NIPSDataset, ImageNetFolder, NIPSDataset_with_focus
from losses import LogitLoss
import attacks


adv_path = '/home/ubuntu/su/tmp/perts/Focus_aux-251'

white_model = nn.Sequential(Normalize(), getattr(models, 'resnet18')(pretrained=True)).eval().cuda()
attack_dataset = NIPSDataset_with_focus(model_name='resnet50')
dataloader = torch.utils.data.DataLoader(attack_dataset, batch_size=16, num_workers=4, shuffle=False, pin_memory=True)

# FGSM
# adversor = getattr(attacks, 'DTMI')(white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#             target=True, DI=False, TI=False, MI=False)

# DTMI
# adversor = getattr(attacks, 'DTMI')(white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#             target=True, DI=True, TI=True, MI=True)

# SU
# scale = (0.1, 0.0)
# adversor = getattr(attacks, 'DTMI_Local_FeatureSimilarityLoss')('resnet18', 3, 0.001, scale, white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#     target=True, DI=True, TI=True, MI=True)

########################## ours ################################
# scale = (0.2, 0.1)
# adversor = getattr(attacks, 'DTMI_Focus_Mask')('resnet18', 3, 0.001, scale, white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#     target=True, DI=True, TI=True, MI=True)

# scale = (0.2, 0.1)
# adversor = getattr(attacks, 'DTMI_Focus_ActivationVarianceLoss_test')('resnet18', 3, 0.001, scale, white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#     target=True, DI=True, TI=True, MI=True, ori=True, aux=True, var_cof=1.0)

# scale = (0.2, 0.1)
# adversor = getattr(attacks, 'DTMI_Focus_ActivationVarianceMeanLoss_test')('densenet121', 4, 0.001, scale, white_model, eval_models=white_model, loss_fn='CE', eval_steps=[], steps=500, \
#     target=True, DI=True, TI=True, MI=True, ori=True, aux=True, var_cof=0, mean_cof=0, squ_cof=0.001)

# scale = (0.2, 0.1)
# adversor = getattr(attacks, 'DTMI_Focus_WCD_small')('vgg16_bn', 3, 0.001, scale, white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#     target=True, DI=True, TI=True, MI=True, drop_prop=0.7, small_part=True, rnd_p=0.7)

# scale = (0.2, 0.1)
# adversor = getattr(attacks, 'DTMI_Focus_WCD_gauss_pro')('resnet18', 4, 0.001, scale, white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
#     target=True, DI=True, TI=True, MI=True, drop_prop=0.7, small_part=True, rnd_p=0.7, gauss_std=1.3, epsilon=16./255.)

# DTMI_Focus
scale = (0.2, 0.1)
adversor = getattr(attacks, 'DTMI_Focus')('resnet18', 4, 0.001, scale, white_model, eval_models=white_model, loss_fn='Logit', eval_steps=[], steps=500, \
    target=True, DI=True, TI=True, MI=True)

###########################################################################
# for idx, img_idx in tqdm(enumerate(range(50))):
#     re, perturbations, norm = adversor.perturb(attack_dataset[img_idx][0].unsqueeze(0).cuda(), torch.Tensor(attack_dataset[0][2]).long().cuda(), torch.Tensor([7]).long().cuda())

#     adv_img = (perturbations[0] + attack_dataset[img_idx][0].cuda()).detach().clone().cpu().numpy()
#     # adv_img = (perturbations[0]).detach().clone().cpu().numpy()  # pert only
#     np.save(os.path.join(adv_path, '{}'.format(idx)), adv_img)

# for idx, img_idx in enumerate(range(50)):
#     re, perturbations, norm = adversor.perturb(attack_dataset[img_idx][0].unsqueeze(0).cuda(), attack_dataset[img_idx][1].unsqueeze(0).cuda(), torch.Tensor(attack_dataset[0][2]).long().cuda(), torch.Tensor([7]).long().cuda())

#     adv_img = (perturbations[0] + attack_dataset[img_idx][0].cuda()).detach().clone().cpu().numpy()
#     # adv_img = (perturbations[0]).detach().clone().cpu().numpy()  # pert only
#     np.save(os.path.join(adv_path, '{}'.format(idx)), adv_img)

cnt = 0
for inputs, focus, ori_labels, target_labels in tqdm(dataloader):
    if isinstance(inputs, list):
        for ind in range(len(inputs)):
            inputs[ind] = inputs[ind].cuda()
    else:
        inputs = inputs.cuda()
    ori_labels = ori_labels.cuda()
    target_labels = target_labels.cuda()

    batch_size = inputs.shape[0]

    # re, perturbations, norm = adversor.perturb(inputs, ori_labels, torch.Tensor([251] * batch_size).long().cuda())
    re, perturbations, norm, _ = adversor.perturb(inputs, focus, ori_labels, torch.Tensor([251] * batch_size).long().cuda())  # ours

    for i in range(batch_size):
        adv_img = (perturbations[i] + inputs[i].cuda()).detach().clone().cpu().numpy()
        # adv_img = (perturbations[0]).detach().clone().cpu().numpy()  # pert only
        np.save(os.path.join(adv_path, '{}'.format(cnt)), adv_img)
        cnt += 1
    if cnt >= 16:
        break