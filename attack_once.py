import os
import random
import numpy as np
import torch
import torch.nn as nn
import attacks
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
from utils import OPT_PATH, Normalize
from tqdm import tqdm

def setup_seed(seed=1024):
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

# setup_seed()

transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            ])

args = {
    'gpu': '0',
    'white_box': 'densenet121',  # 白盒模型，可以是inception_v3, resnet50, densenet121, vgg16_bn
    'batch_size': 16,  # 批次数量
    'dataset': 'NIPSDataset',  # 数据集
    'attack': 'DTMI_Focus_test',  # 攻击算法，可以是DTMI, DTMI_Local_FeatureSimilarityLoss
    'loss_fn': 'Logit',  # 损失函数，可以是CE, Logit
    'steps': 500,  # 迭代次数
    'target': True,  # 是否是有目标攻击
    'DI': True,  # 是否使用DI方法
    'TI': True,  # 是否使用TI方法
    'MI': True,  # 是否使用MI方法
    'scale_start': 0.2,  # 裁剪面积下界
    'scale_interval': 0.1,  # 裁剪面积中界
    'fsl_coef': 0.001,  # 特征相似度系数
    'depth': 3,  # 特征选择的层数
    'part': 1,  # 将数据集分块
    'part_index': 1,  # 数据集块编号
    'saveperts': False,  # 是否保存扰动
    'file_tailor': 'xsj',  # 实验标记
    'adv_path': None  # 输出路径
}

scale = (args['scale_start'], args['scale_interval'])

all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
# black_models = [i for i in all_models if i != args['white_box']]
black_models = all_models

# sourse_images = ['fe94909a2fad4ffe',
#                  '00c3cd597f1ee96f',
#                  'a5949b0719d3ea77',
#                  'd7984e6e1a51b3c4',
#                  '979757e16b67ac7e',
#                  '60ab0fb53634bc3c',
#                  'ad333e5d6953cbbf',
#                  '2b7e6f0d6f73fa1f',
#                  '4063377442ea93d3',
#                  '60ed157b21d49c4c',
#                  'ff5182599937c1ec',
#                  'fdedd06cdf58084e',
#                  'f963957ccfa82f6b']
# ori_labels = [547, 183, 981, 518, 323, 766, 633, 638, 596, 755, 325, 982, 143]
# target_labels = [965, 96, 473, 937, 798, 552, 297, 235, 814, 960, 210, 428, 8]

# sourse_images = ['979757e16b67ac7e', 'ff5182599937c1ec', 'fdedd06cdf58084e']
# ori_labels = [323, 325, 982]
# target_labels = [798, 210, 428]

sourse_images = ['4063377442ea93d3']
ori_labels = [596]
target_labels = [814]

# attack_methods = ['DTMI_OtherOne_test_qiangzhi', 'DTMI_OtherOne_test_flower', 'DTMI_OtherOne_test_su', 'DTMI_OtherOne_test_sky']
# attack_methods = ['DTMI_Local_FeatureSimilarityLoss']
attack_methods = ['DTMI_Focus_test']

for idx, sourse_image in enumerate(sourse_images):
    print('################################################### sourse_image ' + sourse_image + ' ###################################################')

    img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/' + sourse_image + '.png'
    img = Image.open(img_path)
    img = transform(img)
    batch_size = 32
    img = torch.stack([img.squeeze(0) for i in range(batch_size)]).cuda()

    for times in range(1):
        for attack_method in attack_methods:
            # if sourse_image == 'fe94909a2fad4ffe' and attack_method != 'DTMI_OtherOne_test_ffe1':
            #     continue
            # if sourse_image == '979757e16b67ac7e' and attack_method != 'DTMI_OtherOne_test_c7e3':
            #     continue
            # if sourse_image == '4063377442ea93d3' and attack_method != 'DTMI_OtherOne_test_3d32':
            #     continue

            print('########################## attack_method ' + attack_method + ' ##########################')
            # load models
            if args['white_box'] != 'inception_v3':
                white_model = nn.Sequential(Normalize(), getattr(models, args['white_box'])(pretrained=True)).eval()
            else:
                white_model = nn.Sequential(Normalize(), getattr(models, args['white_box'])(pretrained=True, transform_input=True)).eval()
            for param in white_model[1].parameters():
                param.requires_grad = False
            white_model.cuda()

            eval_models = []
            for model_name in black_models:
                if model_name == 'inception_v3':
                    this_model = nn.Sequential(Normalize(), getattr(models, model_name)(pretrained=True, transform_input=True)).eval()
                else:
                    this_model =  nn.Sequential(Normalize(), getattr(models, model_name)(pretrained=True)).eval()
                for param in this_model[1].parameters():
                    param.requires_grad = False
                this_model.cuda()
                eval_models.append(this_model)

            attacker = getattr(attacks, attack_method)(args['white_box'], args['depth'], args['fsl_coef'], scale, white_model.cuda(), eval_models=eval_models, \
                            loss_fn=args['loss_fn'], eval_steps=[i+20 for i in range(0, args['steps'], 20)], steps=args['steps'], \
                            target=args['target'], DI=args['DI'], TI=args['TI'], MI=args['MI'], save_perts=False)
            
            result = np.zeros((4, args['steps']//20))
            for i in tqdm(range(50)):
                (rst, _, _) = attacker.perturb(img, torch.Tensor([ori_labels[idx]] * batch_size).long().cuda(), torch.Tensor([target_labels[idx]] * batch_size).long().cuda())
                result += rst

            # save
            if os.path.exists(os.path.join(OPT_PATH, 'effect', 'densenet121-source_{}-method_{}.npy'.format(sourse_image, attack_method))):
                plus = 2
                while os.path.exists(os.path.join(OPT_PATH, 'effect', 'densenet121-source_{}-method_{}({}).npy'.format(sourse_image, attack_method, plus))):
                    plus += 1
                np.save(os.path.join(OPT_PATH, 'effect', 'densenet121-source_{}-method_{}({})'.format(sourse_image, attack_method, plus)), result)
            else:
                np.save(os.path.join(OPT_PATH, 'effect', 'densenet121-source_{}-method_{}'.format(sourse_image, attack_method)), result)

            for i in range(len(black_models)):
                print(black_models[i] + ': ', end='')
                for id, x in enumerate(result[i]):
                    if id == len(result[i]) - 1:
                        print(int(x))
                    else:
                        print(int(x), end=', ')

            del attacker
            for i in range(20):
                torch.cuda.empty_cache()

    for i in range(20):
        torch.cuda.empty_cache()
