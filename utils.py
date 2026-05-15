import os
import csv
import cv2
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np
import pandas as pd


# 输出文件夹
OPT_PATH = '/home/ubuntu/su/tmp/output'
# NIPS数据集位置
NIPS_DATA = '/home/ubuntu/datasets/nips17_adversarial_competition_dataset'
# ImageNet数据集位置
IMAGENET_DATA = '/root/datasets/ILSVRC2012_img_val_pytorch'
# 定义数据集的均值和标准差
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
toPIL = transforms.ToPILImage()
toGray = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

# 标准化函数
class Normalize(nn.Module):
    def __init__(self, mean = MEAN, std = STD):
        super(Normalize, self).__init__()
        self.mean = torch.tensor(mean).float()
        self.std = torch.tensor(std).float()

    def forward(self, x):
        return (x - self.mean.to(x.device)[None, :, None, None]
                ) / self.std.to(x.device)[None, :, None, None]

# 获取图像原标签以及目标标签
def load_ground_truth(csv_filename=os.path.join(NIPS_DATA, 'dev_dataset.csv')):
    image_id_list = []
    label_ori_list = []
    label_tar_list = []

    with open(csv_filename) as csvfile:
        reader = csv.DictReader(csvfile, delimiter=',')
        for row in reader:
            # 增加判断图片存在
            if os.path.exists(os.path.join(NIPS_DATA, 'images', '{}.png'.format(row['ImageId']))):
                image_id_list.append( row['ImageId'] )
                label_ori_list.append( int(row['TrueLabel']) - 1 )
                label_tar_list.append( int(row['TargetClass']) - 1 )

    return image_id_list, label_ori_list, label_tar_list

# 计算结果
def cal_output():
    fileName = '/root/su/tmp/output/Paper-densenet121-NIPSDataset-DTMI_Focus-Target_CE-xsj/result_1739.3513503074646_1-1000.csv'
    result = pd.read_csv(fileName)

    for model_name in ['inception_v3', 'resnet50', 'vgg16_bn']:
        mx = 0
        output = []
        for i in range(20):
            mx = max(mx, result.iloc[i].loc[model_name])
            if i in [0, 4, 14, 19]:
                output.append(round(mx * 100. / 1000, 2))
        print(model_name, '{}/{}/{}/{}'.format(*output))

def cal_contrast(img):
    img = img.detach().clone()
    img = toGray(toPIL(img))
    m, n = img.shape[1], img.shape[2]
    img.mul_(255).add_(0.5).clamp_(0, 255)

    img_ext = F.pad(img, pad=(1, 1), mode='replicate').squeeze(0)
    rows_ext, cols_ext = img_ext.shape[0], img_ext.shape[1]
    b = 0.0
    for i in range(1,rows_ext-1):
        for j in range(1,cols_ext-1):
            b += ((img_ext[i,j]-img_ext[i,j+1])**2 + (img_ext[i,j]-img_ext[i,j-1])**2 + 
                    (img_ext[i,j]-img_ext[i+1,j])**2 + (img_ext[i,j]-img_ext[i-1,j])**2)

    cg = b/(4*(m-2)*(n-2)+3*(2*(m-2)+2*(n-2))+2*4)
    return cg

def cal_saturation(img):
    img = img.detach().clone()
    hsv = cv2.cvtColor(np.asarray(toPIL(img)), cv2.COLOR_RGB2HSV)
    H, S, V = cv2.split(hsv)
    s = S.ravel()[np.flatnonzero(S)]
    average_s  = sum(s)/len(s)
    
    return average_s

def print_imformation(img):
    print('mean:', torch.mean(img, dim=(1, 2)))
    print('contrast:', cal_contrast(img).item())
    print('saturation:', cal_saturation(img))
    print('1d entropy:', cal_1d_entropy(img))
    print('2d entropy:', cal_2d_entropy(img))

def get_gaussian_kernel(kernel_size=3, pad=2, sigma=2, channels=3):
    # Create a x, y coordinate grid of shape (kernel_size, kernel_size, 2)
    x_coord = torch.arange(kernel_size)
    x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
    y_grid = x_grid.t()
    xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

    mean = (kernel_size - 1) / 2.
    variance = sigma ** 2.

    # Calculate the 2-dimensional gaussian kernel which is
    # the product of two gaussian distributions for two different
    # variables (in this case called x and y)
    gaussian_kernel = (1. / (2. * math.pi * variance)) * \
                      torch.exp(
                          -torch.sum((xy_grid - mean) ** 2., dim=-1) / \
                          (2 * variance)
                      )

    # Make sure sum of values in gaussian kernel equals 1.
    gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)

    # Reshape to 2d depthwise convolutional weight
    gaussian_kernel = gaussian_kernel.view(1, 1, kernel_size, kernel_size)
    # plt.imshow(Tensor2np(gaussian_kernel.squeeze(0)))
    gaussian_kernel = gaussian_kernel.repeat(channels, 1, 1, 1)
    # print(gaussian_kernel.shape)

    gaussian_filter = nn.Conv2d(in_channels=channels, out_channels=channels,
                                kernel_size=kernel_size, groups=channels, padding=kernel_size-pad,  bias=False)

    gaussian_filter.weight.data = gaussian_kernel
    gaussian_filter.weight.requires_grad = False

    return gaussian_filter

def cal_L1_dis(x, y):
    return torch.abs(x - y).sum()

def cal_1d_entropy(img):
    img = img.detach().clone()
    img = toGray(toPIL(img))

    img.mul_(255).add_(0.5).clamp_(0, 255)
    hist = torch.histc(img, 256, 0, 255).numpy()

    prob = hist / (img.shape[1] * img.shape[2])
    entropy = np.sum([p *np.log2(1/p) for p in prob if p > 0.])

    return entropy

def cal_2d_entropy(img):
    img = img.detach().clone()
    img = toGray(toPIL(img)).squeeze(0)
    img = img.mul_(255).add_(0.5).clamp_(0, 255).numpy()
    height, width = img.shape
    matrix = np.zeros((256, 256))
    
    for x in range(height):
        for y in range(width):
            i = int(img[x, y])
            j = int(np.mean(img[max(0, x-1):min(height, x+2), max(0, y-1):min(width, y+2)]))
            matrix[i, j] += 1

    prob_matrix = np.where(matrix > 0, matrix / np.sum(matrix), 1e-8)
    log_matrix = np.log2(prob_matrix)
    info_matrix = -prob_matrix * log_matrix
    entropy = np.sum(info_matrix)
    
    return entropy