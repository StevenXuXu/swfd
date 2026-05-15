import os
import math
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import torchvision.transforms as transforms
import torch.nn.functional as F
from torchvision import models
from PIL import Image
from utils import cal_output, NIPS_DATA, OPT_PATH, cal_1d_entropy, cal_contrast, Normalize
from torchvision.models import resnet50, resnet18, densenet121, inception_v3, vgg16_bn, resnet152, mobilenet_v3_large
from dataset import ImageNetFolder
import argparse
import timm
import pretrainedmodels
import random


# model = resnet18(pretrained=True).eval()
# print(model)

# data = ImageNetFolder()
# model = timm.create_model('adv_inception_v3', pretrained=True).eval().cuda()

# for i in range(50):
#     print(model(data[i+250][0].unsqueeze(0).cuda()).argmax(dim=1))

# itr = 400
# var_cof_cnt = 0.00001 * (2 / math.pi * math.atan(itr / 100))
# print(var_cof_cnt)

# model = vgg16_bn(pretrained=False).eval()
# print(model)
# hook = model.features.norm5.register_forward_pre_hook(pre_hook)
# hook = model.classifier.register_forward_pre_hook(pre_hook)

# x = torch.randn(1, 3, 224, 224)
# model(x)

# x = torch.randn(2, 10, 1, 1)
# N, C, _, _ = x.shape
# # print(x.shape)
# score = torch.mean(x, dim=[2, 3])
# p = score / score.sum(dim=1, keepdim=True)
# p_r = torch.ones_like(p) / p
# r = torch.rand_like(p_r)
# key = r.pow(p_r)
# k = int(C * 1.0)  # hyper parameter
# mask = torch.stack([key[i] >= torch.kthvalue(key[i], k)[0] for i in range(N)])
# bernoulli = torch.distributions.bernoulli.Bernoulli(2122)
# mask = bernoulli.sample((3, 3))
# res = x * mask.view(N, C, 1, 1)
# print(res)

# print(model)
# def pre_hook(module, input):
#     x = input[0]
#     print(x.shape)
#     N, C, _, _ = x.shape
#     bernoulli = torch.distributions.bernoulli.Bernoulli(0.5)
#     mask = bernoulli.sample((N, C, 1, 1)).cuda()
#     # mask = torch.normal(1.0, 0.1, size=(N, C)).view(N, C).cuda()
#     # print(mask.shape)
#     res = x * mask
#     return tuple([res])

# hook = model.features[33].register_forward_pre_hook(pre_hook)
# for i in range(5):
#     x = norm(dataset[353][0]).unsqueeze(0).cuda()
#     # x = torch.ones(1, 3, 224, 224) * 0.5
#     # x.requires_grad = True
#     output = model(x)
#     print(output.argmax(dim=1))
# hook.remove()

# class xxnet(nn.Module):
#     def __init__(self):
#         super(xxnet, self).__init__()
#         self.layer1 = nn.Linear(128, 64)
#         self.layer2 = nn.Linear(64, 32)
#         self.fc = nn.Linear(32, 16)
#         self.relu = nn.ReLU()

#     def forward(self, x):
#         x = self.layer1(x)
#         x = self.relu(x)
#         x = self.layer2(x)
#         x = self.relu(x)
#         x = x * (x > 0.3) + x * (x <= 0) * 0
#         x = self.fc(x)
#         return x

# net = xxnet().eval().cuda()

# net.fc.register_forward_pre_hook(pre_hook)
# x = torch.ones(128).float().requires_grad_()
# output = net(x)
# print(output)
# output.sum().backward()
# print(x.grad)

# transform = transforms.Compose([
#             transforms.Resize(224),
#             transforms.ToTensor(),
#             ])

# while True:
#     img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/fe94909a2fad4ffe.png'
#     img = Image.open(img_path)

#     img = transform(img)

#     batch_size = 1
#     img = torch.stack([img.squeeze(0) for i in range(batch_size)]).cuda()
#     # img = None
#     torch.cuda.empty_cache()

# x = np.zeros((4, 20))
# x[0] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
# x[1] = [0, 0, 32, 20, 26, 1, 2, 27, 25, 29, 12, 26, 33, 36, 37, 44, 49, 43, 47, 55]
# x[2] = [1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600, 1600]
# x[3] = [0, 96, 477, 1015, 1266, 1424, 1515, 1552, 1566, 1502, 1575, 1566, 1586, 1578, 1584, 1587, 1580, 1584, 1582, 1581]
# np.save('/root/su/tmp/output/effect/densenet121-source_979757e16b67ac7e-method_DTMI_OtherOne_test_sky(2).npy', x)

# result = np.load('/root/su/tmp/output/effect/densenet121-source_ff5182599937c1ec-method_DTMI_OtherOne_test_focus.npy')
# result2 = np.load('/root/su/tmp/output/effect/densenet121-source_ff5182599937c1ec-method_DTMI_OtherOne_test_focus(2).npy')
# result = result + result2
# black_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']

# for i in range(len(black_models)):
#     print(black_models[i] + ': ', end='')
#     for id, x in enumerate(result[i]):
#         if id == len(result[i]) - 1:
#             print(int(x/2))
#         else:
#             print(int(x/2), end=', ')

# model = nn.Sequential(Normalize(), models.densenet121(pretrained=True)).eval()
# print(model[1])

result = pd.read_csv('/home/ubuntu/su/tmp/output/Paper-resnet50-NIPSDataset-DTMI_nonFocus_WCD_gauss_pro-Target_CE-xsj/result_910.8162138462067_1-1000-depth3-drop_1.0-rnd_0.5-gauss_1.1.csv')
result += pd.read_csv('/home/ubuntu/su/tmp/output/Paper-resnet50-NIPSDataset-DTMI_nonFocus_WCD_gauss_pro-Target_CE-xsj/result_920.0396990776062_1-1000-depth3-drop_1.0-rnd_0.5-gauss_1.1.csv')
result += pd.read_csv('/home/ubuntu/su/tmp/output/Paper-resnet50-NIPSDataset-DTMI_nonFocus_WCD_gauss_pro-Target_CE-xsj/result_962.1311082839966_1-1000-depth3-drop_1.0-rnd_0.5-gauss_1.1.csv')

result = result / 3.0

# for model_name in ['inception_v3', 'resnet50', 'vgg16_bn']:
#     mx = 0
#     output = []
#     for i in range(20):
#         mx = max(mx, result.iloc[i].loc[model_name])
#         if i in [0, 4, 14, 19]:
#             output.append(round(mx * 100. / 1000, 2))
#     print(model_name, '{}/{}/{}/{}'.format(*output))

for model_name in ['inception_v3', 'densenet121', 'vgg16_bn']:
        mx = 0
        output = []
        for i in range(25):
            mx = max(mx, result.iloc[i].loc[model_name])
            if i in [0, 4, 14, 19, 24, 29, 34, 39, 44, 49]:
                output.append(round(mx * 100. / 1000, 2))
        txt = model_name + ' '
        for i in output:
            txt += '{}/'.format(i)
        print(txt)