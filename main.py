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
from utils import OPT_PATH, NIPS_DATA, MEAN, STD, Normalize, load_ground_truth
from dataset import NIPSDataset, ImageNetFolder, NIPSDataset_with_focus
from losses import LogitLoss
import attacks


parser = argparse.ArgumentParser(description='')
parser.add_argument('--gpu', type=str, default='0', help='gpu device.')
parser.add_argument('--white_box', type=str, default='densenet121', help='inception_v3, resnet50, densenet121, vgg16_bn')
parser.add_argument('--batch_size', type=int, default=16, metavar='N', help='input batch size for reference (default: 10)')
parser.add_argument('--dataset', type=str, default='NIPSDataset', help='class in dataset.py')
parser.add_argument('--attack', type=str, default='DTMI', help='class in attacks.py')
parser.add_argument('--loss_fn', type=str, default='CE', help='CE or Logit')
parser.add_argument('--steps', type=int, default=500, help='iteration')
parser.add_argument('--epsilon', type=float, default=16., help='epsilon')
parser.add_argument('--target', action='store_true')
parser.add_argument('--no-target', dest='target', action='store_false')
parser.set_defaults(target=True)
parser.add_argument('--MI', action='store_true')
parser.add_argument('--no-MI', dest='MI', action='store_false')
parser.set_defaults(MI=True)
parser.add_argument('--TI', action='store_true')
parser.add_argument('--no-TI', dest='TI', action='store_false')
parser.set_defaults(TI=True)
parser.add_argument('--DI', action='store_true')
parser.add_argument('--no-DI', dest='DI', action='store_false')
parser.set_defaults(DI=True)

# hyper-parameters used in this method
parser.add_argument('--scale_start', type=float, default=0.2, help='the lower bound for the local image(For SU)')
parser.add_argument('--scale_interval', type=float, default=0.1, help='scale_start+scale_interval determines the upper bound(For SU)')
parser.add_argument('--fsl_coef', type=float, default=0.001, help='the coefficient of feature similarity loss(For SU)')
parser.add_argument('--depth', type=int, default=3, help='the layer used to extract features(For SU)')

parser.add_argument('--part', type=int, default=1, help='devide the dataset')
parser.add_argument('--part_index', type=int, default=1, help='devide the dataset')
parser.add_argument('--saveperts', action='store_true')
parser.add_argument('--no-saveperts', dest='saveperts', action='store_false')
parser.set_defaults(saveperts=False)
parser.add_argument('--file_tailor', type=str, default='xsj', help='experiment tag')
parser.add_argument('--result_tag', type=str, default='', help='result tag')

# hyper-parameters used in activation variance loss
parser.add_argument('--ori', action='store_true')
parser.set_defaults(ori=False)
parser.add_argument('--aux', action='store_true')
parser.set_defaults(aux=False)
parser.add_argument('--var_cof', type=float, default=1.0, help='variance loss cof')
parser.add_argument('--mean_cof', type=float, default=1.0, help='mean loss cof')
parser.add_argument('--squ_cof', type=float, default=1.0, help='square loss cof')
parser.add_argument('--norm_cof', type=float, default=1.0, help='norm loss cof')
parser.add_argument('--drop_prop', type=float, default=0.5, help='drop proportion')
parser.add_argument('--gauss_std', type=float, default=0.5, help='gauss std')
parser.add_argument('--small_part', action='store_true')
parser.add_argument('--large_part', dest='small_part', action='store_false')
parser.set_defaults(small_part=True)
parser.add_argument('--rnd_p', type=float, default=0.5, help='p for bernoulli')


args = parser.parse_args()
args.adv_path = os.path.join(OPT_PATH, 'Paper-{}-{}-{}-Target_{}-{}'.format(args.white_box, args.dataset, args.attack, args.loss_fn, args.file_tailor))
if not os.path.exists(args.adv_path):
    os.makedirs(args.adv_path)

args.epsilon = args.epsilon / 255.

print('###############################################################################################################################\n')
print(args, end='\n')
print('###############################################################################################################################\n')
# args = {
#     'gpu': '0',
#     'white_box': 'densenet121',  # 白盒模型，可以是inception_v3, resnet50, densenet121, vgg16_bn
#     'batch_size': 16,  # 批次数量
#     'dataset': 'NIPSDataset',  # 数据集
#     'attack': 'DTMI',  # 攻击算法，可以是DTMI, DTMI_Local_FeatureSimilarityLoss
#     'loss_fn': 'CE',  # 损失函数，可以是CE, Logit
#     'steps': 500,  # 迭代次数
#     'target': True,  # 是否是有目标攻击
#     'DI': True,  # 是否使用DI方法
#     'TI': True,  # 是否使用TI方法
#     'MI': True,  # 是否使用MI方法
#     'scale_start': 0.2,  # 裁剪面积下界
#     'scale_interval': 0.1,  # 裁剪面积中界
#     'fsl_coef': 0.001,  # 特征相似度系数
#     'depth': 3,  # 特征选择的层数
#     'part': 1,  # 将数据集分块
#     'part_index': 1,  # 数据集块编号
#     'saveperts': False,  # 是否保存扰动
#     'file_tailor': 'xsj',  # 实验标记
#     'adv_path': None  # 输出路径
# }


os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

if args.adv_path is None:
    args.adv_path = os.path.join(OPT_PATH, 'Paper-{}-{}-{}-Target_{}-{}'.format(args.white_box, args.dataset, args.attack, args.loss_fn, args.file_tailor))
if not os.path.exists(args.adv_path):
    os.makedirs(args.adv_path)
print ('Save to ', args.adv_path)

if os.path.exists(os.path.join(args.adv_path, 'result.csv')):
    print ('Exist', os.path.join(args.adv_path, 'result.csv'))
else:
    torch.manual_seed(1024)
    torch.backends.cudnn.deterministic = True

    # loading models
    all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
    # all_models = ['resnet152', 'vgg19_bn', 'mobilenet_v3_large', 'PNASNet', 'SENet']
    # all_models = ['adv_inception_v3', 'ens_adv_inception_resnet_v2', 'Fast_AT', 'DeepAugment_AugMix']
    # all_models = ['Fast_AT']
    # all_models = ['resnet50_trained_on_SIN', 'resnet50_trained_on_SIN_and_IN']
    
    if args.white_box == 'inception_v3':
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        white_model = nn.Sequential(Normalize(mean=mean, std=std), getattr(models, args.white_box)(pretrained=True, transform_input=True)).eval()
    else:
        white_model = nn.Sequential(Normalize(), getattr(models, args.white_box)(pretrained=True)).eval()

    print("---------------",white_model[1].parameters())
    for param in white_model[1].parameters():
        param.requires_grad = False
    white_model.cuda()

    black_models = [i for i in all_models if i != args.white_box]
    eval_models = []
    for model_name in black_models:
        if model_name == 'inception_v3':
            mean = (0.5, 0.5, 0.5)
            std = (0.5, 0.5, 0.5)
            this_model = nn.Sequential(Normalize(mean=mean, std=std), getattr(models, model_name)(pretrained=True, transform_input=True)).eval()
        elif model_name == 'PNASNet':
            mean = (0.5, 0.5, 0.5)
            std = (0.5, 0.5, 0.5)
            this_model = nn.Sequential(Normalize(mean=mean, std=std), timm.create_model('pnasnet5large',pretrained=True)).eval()
        elif model_name == 'SENet':
            this_model = nn.Sequential(Normalize(), pretrainedmodels.__dict__['senet154'](num_classes=1000, pretrained='imagenet')).eval()
        elif model_name == 'adv_inception_v3':
            # https://github.com/huggingface/pytorch-image-models/blob/d8e69206be253892b2956341fea09fdebfaae4e3/timm/models/inception_v3.py
            mean = (0.5, 0.5, 0.5)
            std = (0.5, 0.5, 0.5)
            this_model = nn.Sequential(Normalize(mean=mean, std=std), timm.create_model('adv_inception_v3', pretrained=True)).eval()
        elif model_name == 'ens_adv_inception_resnet_v2':
            # https://github.com/huggingface/pytorch-image-models/blob/d8e69206be253892b2956341fea09fdebfaae4e3/timm/models/inception_resnet_v2.py
            mean = (0.5, 0.5, 0.5)
            std = (0.5, 0.5, 0.5)
            this_model = nn.Sequential(Normalize(mean=mean, std=std), timm.create_model('ens_adv_inception_resnet_v2', pretrained=True)).eval()
        elif model_name == 'Fast_AT':
            # https://github.com/locuslab/fast_adversarial/tree/master/ImageNet
            model = getattr(models, 'resnet50')(pretrained=False)
            checkpoint = torch.load("/root/models/ckpts/imagenet_model_weights_4px.pth.tar", map_location='cpu')
            model.load_state_dict({k[7:]: v for k, v in checkpoint['state_dict'].items()})
            this_model = nn.Sequential(Normalize(), model).eval()
        elif model_name == 'DeepAugment_AugMix':
            # https://github.com/hendrycks/imagenet-r
            model = getattr(models, 'resnet50')(pretrained=False)
            checkpoint = torch.load("/root/models/ckpts/deepaugment_and_augmix.pth.tar", map_location='cpu')
            model.load_state_dict({k[7:]: v for k, v in checkpoint['state_dict'].items()})
            this_model = nn.Sequential(Normalize(), model).eval()
        elif model_name == 'resnet50_trained_on_SIN':
            # https://github.com/rgeirhos/texture-vs-shape
            resnet50_trained_on_SIN = 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/6f41d2e86fc60566f78de64ecff35cc61eb6436f/resnet50_train_60_epochs-c8e5653e.pth.tar'
            model = models.resnet50(pretrained=False)
            model = torch.nn.DataParallel(model).eval()
            checkpoint = model_zoo.load_url(resnet50_trained_on_SIN)
            model.load_state_dict(checkpoint["state_dict"])
            model = model.module
            this_model = nn.Sequential(Normalize(), model).eval()
        elif model_name == 'resnet50_trained_on_SIN_and_IN':
            # https://github.com/rgeirhos/texture-vs-shape
            resnet50_trained_on_SIN_and_IN = 'https://bitbucket.org/robert_geirhos/texture-vs-shape-pretrained-models/raw/60b770e128fffcbd8562a3ab3546c1a735432d03/resnet50_train_45_epochs_combined_IN_SF-2a0d100e.pth.tar'
            model = models.resnet50(pretrained=False)
            model = torch.nn.DataParallel(model).eval()
            checkpoint = model_zoo.load_url(resnet50_trained_on_SIN_and_IN)
            model.load_state_dict(checkpoint["state_dict"])
            model = model.module
            this_model = nn.Sequential(Normalize(), model).eval()
        else:
            this_model =  nn.Sequential(Normalize(), getattr(models, model_name)(pretrained=True)).eval()
        for param in this_model[1].parameters():
            param.requires_grad = False
        this_model.cuda()
        eval_models.append(this_model)

    # loading dataset
    # attack_dataset = NIPSDataset(part=args.part, part_index=args.part_index)
    attack_dataset = NIPSDataset_with_focus(part=args.part, model_name=args.white_box, part_index=args.part_index)
    # target_dataset = ImageNetFolder()
    print ('length of attack dataset', len(attack_dataset))

    dataloader = torch.utils.data.DataLoader(
                    attack_dataset, batch_size=args.batch_size,
                    num_workers=4, shuffle=False, pin_memory=True)

    # attack
    if args.attack in ['DTMI', 'DTEMI', 'DTMI_SI',  'DTMI_Admix']:
        adversor = getattr(attacks, args.attack)(white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI)
        
    elif args.attack in ['DTMI_Mask']:
        adversor = getattr(attacks, args.attack)(args.white_box, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI)
        
    elif args.attack in ['DTMI_Local_FeatureSimilarityLoss', 'DTMI_Empty_FeatureSimilarityLoss', 'DTMI_Avg_FeatureSimilarityLoss', \
                            'DTMI_UniNoise_FeatureSimilarityLoss', 'DTMI_Zero_FeatureSimilarityLoss', 'DTMI_Robust_FeatureSimilarityLoss', \
                            'DTMI_RobustKL_FeatureSimilarityLoss', 'DTMI_AvgRobust_FeatureSimilarityLoss', 'DTMI_RandRobust_FeatureSimilarityLoss', \
                            'DTMI_RobustCrop_FeatureSimilarityLoss', 'DTMI_Impression_FeatureSimilarityLoss', 'DTMI_Focus_FeatureSimilarityLoss', \
                            'DTMI_Focus', 'DTMI_Focus_Mask', 'DTMI_Focus_ActivationVarianceLoss']:
        scale = (args.scale_start, args.scale_interval)
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI)
        
    elif args.attack in ['DTMI_Other_FeatureSimilarityLoss', 'DTMI_Target_FeatureSimilarityLoss', 'DTMI_Same_FeatureSimilarityLoss', \
                            'DTMI_Dual_FeatureSimilarityLoss', 'DTMI_OtherOne_FeatureSimilarityLoss']:
        scale = (args.scale_start, args.scale_interval)
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, target_dataset=target_dataset, DI=args.DI, TI=args.TI, MI=args.MI)
        
    elif args.attack in ['DTMI_MulFtKL_FeatureSimilarityLoss', 'DTMI_MulFtCE_FeatureSimilarityLoss', 'DTMI_MulFtKLR_FeatureSimilarityLoss', 'DTMI_LocalKL_FeatureSimilarityLoss']:
        scale = (args.scale_start, args.scale_interval)
        target_distribution = torch.load('/root/su/tmp/distribution/distribution-sum_50.pt')
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, target_distr=target_distribution, DI=args.DI, TI=args.TI, MI=args.MI)
        
    elif args.attack in ['DTMI_Focus_ActivationVarianceLoss_test']:
        scale = (args.scale_start, args.scale_interval)
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI, ori=args.ori, aux=args.aux, var_cof=args.var_cof)
    
    elif args.attack in ['DTMI_Focus_ActivationVarianceMeanLoss_test']:
        scale = (args.scale_start, args.scale_interval)
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI, ori=args.ori, aux=args.aux, var_cof=args.var_cof, mean_cof=args.mean_cof, squ_cof=args.squ_cof, norm_cof=args.norm_cof)
        
    elif args.attack in ['DTMI_Focus_WCD', 'DTMI_Focus_WCD_pros', 'DTMI_Focus_WCD_double', 'DTMI_Focus_WD', 'DTMI_Focus_WD_ada', 'DTMI_Focus_WD_sl', 'DTMI_Focus_WCD_small', 'DTMI_Focus_WCD_small_pro']:
        scale = (args.scale_start, args.scale_interval)
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI, drop_prop=args.drop_prop, small_part=args.small_part, rnd_p=args.rnd_p)
        
    elif args.attack in ['DTMI_Focus_WCD_gauss_pro', 'DTMI_Focus_WCD_gauss_pro_fix', 'DTMI_nonFocus_WCD_gauss_pro', 'DTMI_nonFocus_WCD_gauss_pro_allLayer']:
        scale = (args.scale_start, args.scale_interval)
        adversor = getattr(attacks, args.attack)(args.white_box, args.depth, args.fsl_coef, scale, white_model, eval_models, loss_fn=args.loss_fn, eval_steps=[i+20 for i in range(0, args.steps, 20)], steps=args.steps, \
            target=args.target, DI=args.DI, TI=args.TI, MI=args.MI, drop_prop=args.drop_prop, small_part=args.small_part, rnd_p=args.rnd_p, gauss_std=args.gauss_std, epsilon=args.epsilon)
    else:
        print (args.attack)
    # main loop
    result = None
    save_flag = 0
    gradient_norm_matrix = []
    success_attack = None
    sa = None
    for inputs, focus, ori_labels, target_labels in dataloader:
        if isinstance(inputs, list):
            for ind in range(len(inputs)):
                inputs[ind] = inputs[ind].cuda()
        else:
            inputs = inputs.cuda()
        ori_labels = ori_labels.cuda()
        target_labels = target_labels.cuda()

        if 'Admix' in args.attack:
            admix_images = []
            for i in torch.randperm(len(attack_dataset))[:8]:
                a_image,_,_ = attack_dataset[i]
                admix_images.append(a_image)
            admix_images = torch.stack(admix_images, dim=0).cuda()
            if args.attack in ['']:
                if 'Focus' in args.attack:
                    re, perturbations, norm, sa = adversor.perturb(inputs, focus, ori_labels, target_labels, admix_images)
                else:
                    re, perturbations, norm, sa = adversor.perturb(inputs, ori_labels, target_labels, admix_images)
            else:
                if 'Focus' in args.attack:
                    re, perturbations, norm = adversor.perturb(inputs, focus, ori_labels, target_labels, admix_images)
                else:
                    re, perturbations, norm = adversor.perturb(inputs, ori_labels, target_labels, admix_images)
        else:
            if args.attack in ['']:
                if 'Focus' in args.attack:
                    re, perturbations, norm, sa = adversor.perturb(inputs, focus, ori_labels, target_labels)
                else:
                    re, perturbations, norm, sa = adversor.perturb(inputs, ori_labels, target_labels)
            else:
                if 'Focus' in args.attack:
                    re, perturbations, norm = adversor.perturb(inputs, focus, ori_labels, target_labels)
                else:
                    re, perturbations, norm = adversor.perturb(inputs, ori_labels, target_labels)
        if result is None:
            result = re
        else:
            result += re
        
        if sa is not None:
            if success_attack is None:
                success_attack = sa
            else:
                for model_name in black_models:
                    success_attack[model_name] = np.append(success_attack[model_name], sa[model_name])

        gradient_norm_matrix.append(norm)

        if args.saveperts:
            for per_ind in range(len(ori_labels)):
                ori_l, tar_l = ori_labels[per_ind].item(), target_labels[per_ind].item()
                tmp_pert = perturbations[per_ind].detach().clone().cpu().numpy()
                np.save(os.path.join(args.adv_path, 'pert-from_{}_to_{}_{}'.format(ori_l, tar_l, save_flag)), tmp_pert)
                save_flag += 1
        torch.cuda.empty_cache()

    attack_time = time.time()-adversor.begin_time

    # 保存每次eval的结果
    # save result
    df = pd.DataFrame(columns = ['iter'] + black_models)
    for ind, itr in enumerate(adversor.eval_steps):
        df.loc[ind] = [itr] + list(result[:,ind])
    
    if args.result_tag == '':
        df.to_csv(os.path.join(args.adv_path, 'result_{}_{}-1000.csv'.format(attack_time, args.part_index)), index=False)
    else:
        df.to_csv(os.path.join(args.adv_path, 'result_{}_{}-1000-{}.csv'.format(attack_time, args.part_index, args.result_tag)), index=False)

    # 保存随迭代次数增长的梯度的变化
    # gradient_norm_matrix = np.concatenate(gradient_norm_matrix, axis=1)
    # np.save(os.path.join(args.adv_path, 'gradient_magnitude'), gradient_norm_matrix)

    # 保存攻击成功的样本编号
    if success_attack is not None:
        for key in success_attack:
            success_attack[key] = success_attack[key].astype(np.int16)
        np.save(os.path.join(args.adv_path, 'success_ids-{}'.format(attack_time)), success_attack)

    # print(df)

    result = df
    for model_name in black_models:
        mx = 0
        output = []
        for i in range(args.steps//20):
            mx = max(mx, result.iloc[i].loc[model_name])
            if i in [0, 4, 14, 19, 24, 29, 34, 39, 44, 49]:
                output.append(round(mx * 100. / 1000, 2))
        txt = model_name + ' '
        for i in output:
            txt += '{}/'.format(i)
        print(txt)