import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import glob
import numpy as np
import scipy.stats as st
from utils import OPT_PATH, print_imformation, get_gaussian_kernel, Normalize, MEAN, STD, NIPS_DATA, cal_contrast
from dataset import NIPSDataset_with_name
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision.models import resnet50, densenet121, inception_v3, vgg16_bn
from tqdm import tqdm


toPIL = transforms.ToPILImage()
nips_dataset = NIPSDataset_with_name()
loader = torch.utils.data.DataLoader(
            nips_dataset, batch_size=16,
            num_workers=4, shuffle=False, pin_memory=True)

models = ['densenet121', 'resnet50', 'inception_v3', 'vgg16_bn']

for model_name in models:
    if model_name != 'inception_v3':
        model = nn.Sequential(Normalize(), getattr(torchvision.models, model_name)(pretrained=True)).eval().cuda()
    else:
        model = nn.Sequential(Normalize(), getattr(torchvision.models, model_name)(pretrained=True, transform_input=True)).eval().cuda()

    if model_name == 'densenet121':
        target_layers = [model[1].features[-1]]
    elif model_name == 'resnet50':
        target_layers = [model[1].layer4[-1]]
    elif model_name == 'inception_v3':
        target_layers = [model[1].Mixed_7c]
    else:
        target_layers = [model[1].features[-1]]
    # model = nn.Sequential(Normalize(), densenet121(pretrained=True)).eval().cuda()
    # model = nn.Sequential(Normalize(), resnet50(pretrained=True)).eval().cuda()
    # model = nn.Sequential(Normalize(), inception_v3(pretrained=True, transform_input=True)).eval().cuda()
    # model = nn.Sequential(Normalize(), vgg16_bn(pretrained=True)).eval().cuda()
    # target_layers = [model[1].features[-1]]  # densenet121
    # target_layers = [model[1].layer4[-1]]  # resnet50
    # target_layers = [model[1].Mixed_7c]  # inception_v3
    # target_layers = [model[1].features[-1]]  # vgg16_bn
    
    cam = GradCAM(model=model, target_layers=target_layers)

    for images, image_ids, ori_labels, target_labels in tqdm(loader):
        if isinstance(images, list):
            for ind in range(len(images)):
                images[ind] = images[ind].cuda()
        else:
            images = images.cuda()
        ori_labels = ori_labels.cuda()
        target_labels = target_labels.cuda()
        batch_size = images.shape[0]

        targets = [ClassifierOutputTarget(label) for label in ori_labels]
        # grayscale_cam = cam(input_tensor=images, targets=None)
        grayscale_cam = cam(input_tensor=images, targets=targets)
        
        for idx, image in enumerate(images):
            crop_matrix = torch.from_numpy(grayscale_cam[idx]) > 0.5
            crop_matrix = crop_matrix.cuda()

            l, r, u, b = 255, 0, 255, 0
            ori_img = image.detach().clone()

            for x in range(image.shape[1]):
                for y in range(image.shape[2]):
                    if crop_matrix[x, y]:
                        l = min(l, y)
                        r = max(r, y)
                        u = min(u, x)
                        b = max(b, x)

            height = b - u + 1
            width = r - l + 1
            img_box = ori_img[:, u:b+1, l:r+1].cuda()
            crop_matrix_box = crop_matrix[u:b+1, l:r+1].unsqueeze(0).repeat(3, 1, 1).float()
            if cal_contrast(img_box) > 50.:
                crop_matrix_box = torch.ones_like(crop_matrix_box)
            # print(img_box.shape)
            # print_imformation(img_box)

            margin_x = 0
            margin_y = 0
            if height < ori_img.shape[1] * 0.5:
                margin_x = int(ori_img.shape[1] * 0.25 - height * 0.5)
            if width < ori_img.shape[2] * 0.5:
                margin_y = int(ori_img.shape[2] * 0.25 - width * 0.5)


            img_focus = torch.empty_like(ori_img).uniform_(-32./255., 32./255.) + torch.mean(ori_img, dim=[1, 2]).view(3, 1, 1)
            img_focus = img_focus.cuda()
            # img_focus = torch.zeros_like(ori_img)

            size_factor = 1.0
            if height > width:
                height_scale = int(ori_img.shape[1] * size_factor)
                width_scale = int(height_scale / height * width)
                margin_x = 0
                margin_y = int((ori_img.shape[2] - width_scale) * 0.5)
            else:
                width_scale = int(ori_img.shape[2] * size_factor)
                height_scale = int(width_scale / width * height)
                margin_x = int((ori_img.shape[1] - height_scale) * 0.5)
                margin_y = 0

            toTensor = transforms.ToTensor()
            img_box = toPIL(img_box).resize((width_scale, height_scale), Image.NEAREST)
            img_box = toTensor(img_box).cuda()
            crop_matrix_box = toPIL(crop_matrix_box).resize((width_scale, height_scale), Image.NEAREST)
            crop_matrix_box = toTensor(crop_matrix_box).cuda()
            height, width = img_box.shape[1], img_box.shape[2]
            # img_focus[:, margin_x:margin_x+height, margin_y:margin_y+width] = img_box
            img_focus[:, margin_x:margin_x+height, margin_y:margin_y+width] = img_focus[:, margin_x:margin_x+height, margin_y:margin_y+width] * (1- crop_matrix_box) \
                                                                        + img_box * crop_matrix_box

            # if height > ori_img.shape[1] * 0.5 or width > ori_img.shape[2] * 0.5:
            #     size_factor = 0.7
            #     if height < ori_img.shape[1] * size_factor and width < ori_img.shape[2] * size_factor:
            #         if height > width:
            #             height_scale = int(ori_img.shape[1] * size_factor)
            #             width_scale = int(height_scale / height * width)
            #         else:
            #             width_scale = int(ori_img.shape[2] * size_factor)
            #             height_scale = int(width_scale / width * height)

            #         toTensor = transforms.ToTensor()
            #         img_box = toPIL(img_box).resize((width_scale, height_scale), Image.NEAREST)
            #         img_box = toTensor(img_box).cuda()
            #         crop_matrix_box = toPIL(crop_matrix_box).resize((width_scale, height_scale), Image.NEAREST)
            #         crop_matrix_box = toTensor(crop_matrix_box).cuda()
            #         height, width = img_box.shape[1], img_box.shape[2]
                
            #     size_factor = 0.9
            #     if height > ori_img.shape[1] * size_factor or width > ori_img.shape[2] * size_factor:
            #         if height > width:
            #             height_scale = int(ori_img.shape[1] * size_factor)
            #             width_scale = int(height_scale / height * width)
            #         else:
            #             width_scale = int(ori_img.shape[2] * size_factor)
            #             height_scale = int(width_scale / width * height)

            #         toTensor = transforms.ToTensor()
            #         img_box = toPIL(img_box).resize((width_scale, height_scale), Image.NEAREST)
            #         img_box = toTensor(img_box).cuda()
            #         crop_matrix_box = toPIL(crop_matrix_box).resize((width_scale, height_scale), Image.NEAREST)
            #         crop_matrix_box = toTensor(crop_matrix_box).cuda()
            #         height, width = img_box.shape[1], img_box.shape[2]

            #     mid_x = img_focus.shape[1] // 2 - img_box.shape[1] // 2
            #     mid_y = img_focus.shape[2] // 2 - img_box.shape[2] // 2
            #     img_focus[:, mid_x:mid_x+height, mid_y:mid_y+width] = img_focus[:, mid_x:mid_x+height, mid_y:mid_y+width] * (1 - crop_matrix_box) + img_box * crop_matrix_box
                
            # else:
            #     size_factor = 0.5
            #     if height > width:
            #         height_scale = int(ori_img.shape[1] * size_factor)
            #         width_scale = int(height_scale / height * width)
            #         margin_x = 0
            #         margin_y = int(ori_img.shape[2] * 0.5 - width_scale)
            #     else:
            #         width_scale = int(ori_img.shape[2] * size_factor)
            #         height_scale = int(width_scale / width * height)
            #         margin_y = 0
            #         margin_x = int(ori_img.shape[1] * 0.5 - height_scale)

            #     toTensor = transforms.ToTensor()
            #     img_box = toPIL(img_box).resize((width_scale, height_scale), Image.NEAREST)
            #     img_box = toTensor(img_box).cuda()
            #     crop_matrix_box = toPIL(crop_matrix_box).resize((width_scale, height_scale), Image.NEAREST)
            #     crop_matrix_box = toTensor(crop_matrix_box).cuda()
            #     height, width = img_box.shape[1], img_box.shape[2]

            #     img_focus[:, margin_x:margin_x+height, margin_y:margin_y+width] = \
            #         img_focus[:, margin_x:margin_x+height, margin_y:margin_y+width] * (1 - crop_matrix_box) \
            #         + img_box * crop_matrix_box

            #     img_focus[:, margin_x:margin_x+height, img_focus.shape[2]-width-margin_y:img_focus.shape[2]-margin_y] = \
            #         img_focus[:, margin_x:margin_x+height, img_focus.shape[2]-width-margin_y:img_focus.shape[2]-margin_y] * (1 - crop_matrix_box) \
            #         + img_box * crop_matrix_box

            #     img_focus[:, img_focus.shape[1]-height-margin_x:img_focus.shape[1]-margin_x, margin_y:margin_y+width] = \
            #         img_focus[:, img_focus.shape[1]-height-margin_x:img_focus.shape[1]-margin_x, margin_y:margin_y+width] * (1 - crop_matrix_box) \
            #         + img_box * crop_matrix_box

            #     img_focus[:, img_focus.shape[1]-height-margin_x:img_focus.shape[1]-margin_x, img_focus.shape[2]-width-margin_y:img_focus.shape[2]-margin_y] = \
            #         img_focus[:, img_focus.shape[1]-height-margin_x:img_focus.shape[1]-margin_x, img_focus.shape[2]-width-margin_y:img_focus.shape[2]-margin_y] * (1 - crop_matrix_box) \
            #         + img_box * crop_matrix_box
                # mid_x = img_focus.shape[1] // 2 - img_box.shape[1] // 2
                # mid_y = img_focus.shape[2] // 2 - img_box.shape[2] // 2
                # img_focus[:, mid_x:mid_x+height, mid_y:mid_y+width] = img_focus[:, mid_x:mid_x+height, mid_y:mid_y+width] * (1 - crop_matrix_box) + img_box * crop_matrix_box

            img_focus.clamp_(0, 1)

            if not os.path.exists(os.path.join(NIPS_DATA, 'images-focus-{}-check-label'.format(model_name))):
                os.mkdir(os.path.join(NIPS_DATA, 'images-focus-{}-check-label'.format(model_name)))
            toPIL(img_focus).save(os.path.join(NIPS_DATA, 'images-focus-{}-check-label'.format(model_name), '{}.png'.format(image_ids[idx])), 'png')