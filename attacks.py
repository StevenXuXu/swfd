import os
import math
import random
import torch
import torchvision
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from losses import LogitLoss
import time
import scipy.stats as st
from PIL import Image
from utils import MEAN, OPT_PATH, get_gaussian_kernel


class Base(object):
    def __init__(self, loss_fn, eval_steps, steps, target=False, random_start=False, epsilon=16./255., alpha=2./255.):
        self.eval_steps = eval_steps  # 测试模型的迭代数
        self.steps = steps  # 迭代次数
        self.target = target  # 是否是有目标攻击
        self.random_start = random_start  # 是否随机起点
        self.epsilon = epsilon  # 扰动边界
        self.alpha = alpha  # 更新步长
        if loss_fn == 'CE':
            self.loss_fn = nn.CrossEntropyLoss()
        elif loss_fn == 'Logit':
            self.loss_fn = LogitLoss()

        self.begin_time = time.time()

    # 先将X_in进行resize，然后pad，最终变为(330, 330)
    def _DI(self, X_in):
        rnd = np.random.randint(299, 330,size=1)[0]
        h_rem = 330 - rnd
        w_rem = 330 - rnd
        pad_top = np.random.randint(0, h_rem,size=1)[0]
        pad_bottom = h_rem - pad_top
        pad_left = np.random.randint(0, w_rem,size=1)[0]
        pad_right = w_rem - pad_left

        c = np.random.rand(1)
        if c <= 0.7:
            # X_out = F.pad(F.interpolate(X_in, size=(rnd,rnd)),(pad_left,pad_right,pad_top,pad_bottom),mode='constant', value=0)
            X_out = F.pad(F.interpolate(X_in, size=(int(rnd),int(rnd))),(pad_left,pad_right,pad_top,pad_bottom),mode='constant', value=0)
            return  X_out
        else:
            return  X_in

    def _DI_WO_Prob(self, X_in):
        rnd = np.random.randint(299, 330,size=1)[0]
        h_rem = 330 - rnd
        w_rem = 330 - rnd
        pad_top = np.random.randint(0, h_rem,size=1)[0]
        pad_bottom = h_rem - pad_top
        pad_left = np.random.randint(0, w_rem,size=1)[0]
        pad_right = w_rem - pad_left

        # X_out = F.pad(F.interpolate(X_in, size=(rnd,rnd)),(pad_left,pad_right,pad_top,pad_bottom),mode='constant', value=0)
        X_out = F.pad(F.interpolate(X_in, size=(int(rnd),int(rnd))),(pad_left,pad_right,pad_top,pad_bottom),mode='constant', value=0)
        X_out = F.interpolate(X_out, size=(X_in.shape[-2], X_in.shape[-1]))
        return  X_out

    # 生成shape为[3, 1, 5, 5]的卷积核
    def _TI_kernel(self):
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
        gaussian_kernel = torch.from_numpy(gaussian_kernel).cuda()
        return gaussian_kernel

    def _target_layer(self, model_name, depth):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        depth: [1, 2, 3, 4]
        '''
        if model_name == 'resnet50':
            return getattr(self.model[1], 'layer{}'.format(depth))[-1]
        if model_name == 'resnet18':
            return getattr(self.model[1], 'layer{}'.format(depth))[-1]
        elif model_name == 'vgg16_bn':
            depth_to_layer = {1:12,2:22,3:32,4:42}
            return getattr(self.model[1], 'features')[depth_to_layer[depth]]
        elif model_name == 'densenet121':
            return getattr(getattr(self.model[1], 'features'), 'denseblock{}'.format(depth))
        elif model_name == 'inception_v3':
            depth_to_layer = {1:'Conv2d_4a_3x3', 2:'Mixed_5d', 3:'Mixed_6e', 4:'Mixed_7c'}
            return getattr(self.model[1], '{}'.format(depth_to_layer[depth]))
        
    def _pre_target_layer(self, model_name, depth):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        depth: [1, 2, 3, 4]
        '''
        if model_name == 'resnet50':
            
            depth_to_layer = {1:'layer2', 2:'layer3', 3:'layer4', 4:'avgpool'}
            return getattr(self.model[1], '{}'.format(depth_to_layer[depth]))
        if model_name == 'resnet18':
            depth_to_layer = {1:'layer2', 2:'layer3', 3:'layer4', 4:'avgpool'}
            return getattr(self.model[1], '{}'.format(depth_to_layer[depth]))
        elif model_name == 'vgg16_bn':
            if depth == 5:
                return getattr(self.model[1], 'classifier')[6]
            depth_to_layer = {1:13,2:23,3:33,4:43}
            return getattr(self.model[1], 'features')[depth_to_layer[depth]]
        elif model_name == 'densenet121':
            if depth == 5:
                return getattr(self.model[1], 'classifier')
            depth_to_layer = {1:'transition1', 2:'transition2', 3:'transition3', 4:'norm5'}
            return getattr(getattr(self.model[1], 'features'), '{}'.format(depth_to_layer[depth]))
        elif model_name == 'inception_v3':
            depth_to_layer = {1:'maxpool2', 2:'Mixed_6a', 3:'Mixed_7a', 4:'avgpool', 5:'fc'}
            return getattr(self.model[1], '{}'.format(depth_to_layer[depth]))

    def perturb(self, images, ori_labels, target_labels):
        raise NotImplementedError
    
class DTMI(Base):
    '''
    Use TI, MI and DI as the baseline attack.
    '''
    def __init__(self, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI, self).__init__(loss_fn, eval_steps, steps, target)
        self.model = model
        self.eval_models = eval_models
        self.save_perts = save_perts

        self.DI, self.TI, self.MI = DI, TI, MI
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()  # 初始化扰动

        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        norm_matrix = np.zeros((self.steps, batch_size))

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        # begin_time = time.time()
        grad_norm = []
        for itr in range(self.steps):
            if self.DI:
                logits = self.model(self._DI(adv_images+delta))
                loss_label = used_label
            else:
                logits = self.model(adv_images+delta)
                loss_label = used_label
            loss = self.loss_fn(logits, loss_label)
            loss.backward()
            grad_c = delta.grad.clone()

            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 20:
                grad_norm.append(torch.mean(torch.norm(grad_c.view(batch_size, -1), dim=1).cpu()).item())
                if (itr + 1) % 100 == 0:
                    print('{}!'.format(itr + 1))
        if batch_size == 20:
            norm_name = '/root/su/tmp/grad_norm/norm_DTMI_CE'
            if not os.path.exists(norm_name + '.npy'):
                np.save(norm_name + '.npy', np.array(grad_norm))
            else:
                flag = 1
                while os.path.exists(norm_name + '({})'.format(flag) + '.npy'):
                    flag += 1
                np.save(norm_name + '({})'.format(flag) + '.npy', np.array(grad_norm))
            print('grad norm saved!')
        # end_time = time.time()
        # print (end_time-begin_time)
        return result_matrix, delta.data, norm_matrix

class DTMI_Mask(Base):
    '''
    Use TI, MI and DI as the baseline attack.
    '''
    def __init__(self, model_name, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False):
        super(DTMI_Mask, self).__init__(loss_fn, eval_steps, steps, target)
        self.model = model
        self.eval_models = eval_models
        self.model_name = model_name

        self.DI, self.TI, self.MI = DI, TI, MI
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()
        
        self._register_hook()

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C, _, _ = x.shape
            bernoulli = torch.distributions.bernoulli.Bernoulli(0.7)
            mask = bernoulli.sample((N, C, 1, 1)).cuda()
            # mask = torch.normal(1.0, 2.0, size=(N, C)).view(N, C).cuda()
            # k = int(C * 0.7)
            # topk = x.topk(k=k, dim=1).values[:, k-1]
            # mask = x >= topk.view(N, 1)
            res = x * mask
            return tuple([res])
        # set hook
        if self.model_name == 'densenet121':
            # self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].features.transition3.register_forward_pre_hook(pre_hook)  # after denseblock3
        elif self.model_name == 'resnet50':
            # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].layer4.register_forward_pre_hook(pre_hook)  # after layer3
        elif self.model_name == 'inception_v3':
            # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].Mixed_7a.register_forward_pre_hook(pre_hook)  # after Mixed_6e
        elif self.model_name == 'vgg16_bn':
            # self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].features[33].register_forward_pre_hook(pre_hook)  # after features[32]

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()  # 初始化扰动

        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        norm_matrix = np.zeros((self.steps, batch_size))

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        # begin_time = time.time()
        for itr in range(self.steps):
            if self.DI:
                logits = self.model(self._DI(adv_images+delta))
                loss_label = used_label
            else:
                logits = self.model(adv_images+delta)
                loss_label = used_label
            loss = self.loss_fn(logits, loss_label)
            loss.backward()
            grad_c = delta.grad.clone()

            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        # end_time = time.time()
        # print (end_time-begin_time)
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Local_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Local_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        grad_norm = []
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                li_inputs = self._LI_WO_prob(adv_images)
                accom_inputs = torch.cat([adv_images+delta, li_inputs+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                li_inputs = self._LI_WO_prob(adv_images)
                accom_inputs = torch.cat([adv_images+delta, li_inputs+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            classifier_loss = self.loss_fn(logits, loss_label.long())

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 20:
                grad_norm.append(torch.mean(torch.norm(grad_c.view(batch_size, -1), dim=1).cpu()).item())
                if (itr + 1) % 100 == 0:
                    print('{}!'.format(itr + 1))
        if batch_size == 20:
            norm_name = '/root/su/tmp/grad_norm/norm_SU_CE'
            if not os.path.exists(norm_name + '.npy'):
                np.save(norm_name + '.npy', np.array(grad_norm))
            else:
                flag = 1
                while os.path.exists(norm_name + '({})'.format(flag) + '.npy'):
                    flag += 1
                np.save(norm_name + '({})'.format(flag) + '.npy', np.array(grad_norm))
            print('grad norm saved!')

        return result_matrix, delta.data, norm_matrix
    
class DTMI_Fight_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Fight_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        # noise
        noise = torch.empty_like(adv_images).uniform_(0, 1).cuda()
        noise.requires_grad_()
        opt = optim.Adam([noise], lr=0.1)
        
        for itr in range(self.steps):
            self.activations = []

            accom_inputs = torch.cat([adv_images+delta, noise+delta], dim=0)

            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)
                
            loss_label = torch.cat([used_label, used_label], dim=0)
            classifier_loss = self.loss_fn(logits, loss_label.long())

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            # loss = classifier_loss + self.coef * used_coef * fs_loss
            loss = -classifier_loss
            opt.zero_grad()
            loss.backward(retain_graph=True)

            # update noise
            opt.step()
            # noise.data = noise.data + torch.empty_like(noise).uniform_(-10./255, 10./255)

            loss = -(self.coef * used_coef * fs_loss)
            loss.backward()
            
            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            # delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data - used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_FightOne_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, noise_model=None):
        super(DTMI_FightOne_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.noise_model = noise_model if noise_model is not None else model

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self.local_transform_noise = torchvision.transforms.RandomResizedCrop(224, scale=(0.7, 1))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        # noise
        noise = torch.empty_like(adv_images).uniform_(0, 1).cuda()
        noise.requires_grad_()
        opt = optim.Adam([noise], lr=0.1)

        # generate fake labels
        fake_labels = torch.empty(noise.shape[0]).uniform_(0, 1000).long().cuda()
        while (fake_labels == used_label).sum() > 0:
            fake_labels = (fake_labels != used_label) * fake_labels + (fake_labels == used_label) * torch.empty(fake_labels.shape).uniform_(0, 1000).long().cuda()
        
        for itr in range(self.steps):
            self.activations = []

            accom_inputs = torch.cat([adv_images+delta, noise+delta], dim=0)

            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)
            
            # calculate the classifier loss
            loss_label = torch.cat([used_label, used_label], dim=0)
            classifier_loss = self.loss_fn(logits, loss_label.long())

            # calculate the feature loss
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()
            
            # backward for updating noise
            logits = self.noise_model(self._DI(noise))
            loss = 0
            loss += logits.gather(1, used_label.unsqueeze(1)).squeeze(1).mean() * 1.0
            fake_confs = F.softmax(logits).gather(1, fake_labels.unsqueeze(1).long()).squeeze(1)
            change = (fake_confs > 0.6).long()
            fake_labels = (1. - change) * fake_labels + change * torch.empty(fake_labels.shape).uniform_(0, 1000).long().cuda()
            while (fake_labels == used_label).sum() > 0:
                fake_labels = (fake_labels != used_label) * fake_labels + (fake_labels == used_label) * torch.empty(fake_labels.shape).uniform_(0, 1000).long().cuda()
            loss -= logits.gather(1, fake_labels.unsqueeze(1).long()).squeeze(1).mean() * 1.0

            opt.zero_grad()
            loss.mean().backward()

            # update noise
            opt.step()
            c = np.random.rand(1)
            if c <= 0.2:
                noise.data = self.local_transform_noise(noise.data)  # random crop
            noise.data = noise.data + torch.empty_like(noise).uniform_(-20./255, 20./255)  # add noise
            noise.data = noise.data.clamp(0, 1)

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_FightPred_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, noise_model=None):
        super(DTMI_FightPred_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.noise_model = noise_model if noise_model is not None else model

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self.local_transform_noise = torchvision.transforms.RandomResizedCrop(224, scale=(0.7, 1))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        # initiate noise
        noise = torch.empty_like(adv_images).uniform_(0, 1).cuda()
        noise.requires_grad_()
        opt = optim.Adam([noise], lr=0.1)
        
        for itr in range(self.steps):
            self.activations = []

            accom_inputs = torch.cat([adv_images+delta, noise+delta], dim=0)

            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)
            
            # calculate the classifier loss
            loss_label = torch.cat([used_label, used_label], dim=0)
            classifier_loss = self.loss_fn(logits, loss_label.long())

            # calculate the feature loss
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()
            
            # backward for updating noise
            # logits = self.noise_model(self._DI(noise))
            logits = self.noise_model(noise)
            loss = 0
            loss += logits.max(dim=1)[0].mean()
            
            opt.zero_grad()
            loss.backward()

            # update noise
            opt.step()
            c = np.random.rand(1)
            if c <= 0.2:
                noise.data = self.local_transform_noise(noise.data)  # random crop
            noise.data = noise.data + torch.empty_like(noise).uniform_(-20./255, 20./255)  # add noise
            noise.data = noise.data.clamp(0, 1)

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_LocalKL_FeatureSimilarityLoss(Base):
    '''
    Utilize the feature maps from multiple layers of CNN instead of classification loss.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_distr, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_LocalKL_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_distr = target_distr
        self.beta = self.epsilon * 0.4  # hyper parameter: 0.4 for CE
        self.kl = nn.KLDivLoss(reduction='batchmean')

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            
            li_inputs = self._LI_WO_prob(adv_images)
            accom_inputs = torch.cat([adv_images+delta, li_inputs + delta], dim=0)  # Robust
            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)

            # logits of proxy target images
            target_images_distr = torch.stack([self.target_distr[label] for label in target_labels]).cuda()

            # KL loss
            kl_loss = 0
            kl_loss += self.kl(F.log_softmax(logits[:batch_size], dim=1), F.softmax(target_images_distr, dim=1))
            kl_loss += self.kl(F.log_softmax(target_images_distr, dim=1), F.softmax(logits[:batch_size], dim=1))
            kl_loss += self.kl(F.log_softmax(logits[batch_size:batch_size*2], dim=1), F.softmax(target_images_distr, dim=1))
            kl_loss += self.kl(F.log_softmax(target_images_distr, dim=1), F.softmax(logits[batch_size:batch_size*2], dim=1))

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][batch_size:batch_size*2].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)

            loss = kl_loss * 1.0 + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_Other_FeatureSimilarityLoss(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset, DI=False, TI=False, MI=False):
        super(DTMI_Other_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.target_dataset = target_dataset

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        
        for itr in range(self.steps):
            self.activations = []
            
            rnd = torch.empty(batch_size).uniform_(0, 867).type(torch.long).tolist()
            target_images = torch.stack([self.target_dataset[rnd[i]][0] for i in range(batch_size)]).cuda()  # 使用其他图像
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_FeatureSimilarityLoss(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.7, 0.7))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.2, 0.2))

        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/3a7d9bd310202e93.png'
        img = Image.open(img_path).convert('RGB')
        # img = img.crop((30, 30, 299, 299))
        # img = torch.from_numpy(np.load('/root/su/tmp/output/noise_2000.npy')).squeeze(0)

        img = transform_nips(img)

        # img = brightnessjitter(img)
        img = contrastjitter(img)
        # img = saturationjitter(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        # img = F.conv2d(img, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
        return result_matrix, delta.data, norm_matrix, success_attack
    
class DTMI_OtherOne_test(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        # brightnessjitter = transforms.ColorJitter(brightness=(0.7, 0.7))
        # contrastjitter = transforms.ColorJitter(contrast=(0.7, 0.7))
        # saturationjitter = transforms.ColorJitter(saturation=(0.7, 0.7))

        # img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/7f045354f4577c16.png'
        # img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/3a7d9bd310202e93.png'  # qiangzhi
        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/6d6078c60e59e9f4.png'  # flower
        img = Image.open(img_path).convert('RGB')
        # img = img.crop((130, 130, 299, 299))
        # img = torch.from_numpy(np.load('/root/su/tmp/output/noise_2000.npy')).squeeze(0)

        img = transform_nips(img)

        # img = brightnessjitter(img)
        # img = contrastjitter(img)
        img = saturationjitter(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        # random_img = torch.zeros(adv_images.shape) * 0.9
        # random_img = random_img.cuda()
        
        # img = F.conv2d(img, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_qiangzhi(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_qiangzhi, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        # img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/7f045354f4577c16.png'
        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/3a7d9bd310202e93.png'  # qiangzhi
        # img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/6d6078c60e59e9f4.png'  # flower
        img = Image.open(img_path).convert('RGB')
        # img = img.crop((130, 130, 299, 299))
        # img = torch.from_numpy(np.load('/root/su/tmp/output/noise_2000.npy')).squeeze(0)

        img = transform_nips(img)

        # img = brightnessjitter(img)
        img = contrastjitter(img)
        # img = saturationjitter(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        # random_img = torch.zeros(adv_images.shape) * 0.9
        # random_img = random_img.cuda()
        
        # img = F.conv2d(img, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_qiangzhi2(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_qiangzhi2, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.8, 0.8))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/3a7d9bd310202e93.png'  # qiangzhi
        img = Image.open(img_path).convert('RGB')

        img = transform_nips(img)

        img = brightnessjitter(img)
        img = contrastjitter(img)
        # img = saturationjitter(img)

        img = img - torch.Tensor([0.2, 0, 0.3]).view(3, 1, 1)
        img = img.clamp(0, 1)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_pixel_noise(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_pixel_noise, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])

        img_path = '/root/su/tmp/images/a5949b0719d3ea77_3.png'
        img = Image.open(img_path).convert('RGB')

        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_OtherOne_test_pixel_black(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_pixel_black, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])

        img_path = '/root/su/tmp/images/ff5182599937c1ec_4.png'
        img = Image.open(img_path).convert('RGB')

        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_OtherOne_test_square_noise(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_square_noise, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])

        img_path = '/root/su/tmp/images/a5949b0719d3ea77_2.png'
        img = Image.open(img_path).convert('RGB')

        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_square_black(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_square_black, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])

        img_path = '/root/su/tmp/images/ff5182599937c1ec_6.png'
        img = Image.open(img_path).convert('RGB')

        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_flower4(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_flower4, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(1.3, 1.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/6d6078c60e59e9f4.png'  # flower
        img = Image.open(img_path).convert('RGB')

        img = transform_nips(img)

        # img = brightnessjitter(img)
        # img = contrastjitter(img)
        img = saturationjitter(img)

        filter = get_gaussian_kernel()
        img = filter(img)
        img = filter(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_su(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_su, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(adv_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(adv_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_sky(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_sky, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])

        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/7f045354f4577c16.png'
        img = Image.open(img_path).convert('RGB')
        # img = img.crop((130, 130, 299, 299))
        # img = torch.from_numpy(np.load('/root/su/tmp/output/noise_2000.npy')).squeeze(0)
        img = transform_nips(img)
        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_sky2(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_sky2, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images/7f045354f4577c16.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        # img = brightnessjitter(img)
        # img = contrastjitter(img)
        img = saturationjitter(img)
        img = img + torch.Tensor([0.1, 0.1, 0]).view(3, 1, 1)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_c7e1(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_c7e1, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/su/tmp/images/979757e16b67ac7e_1.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_c7e2(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_c7e2, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/su/tmp/images/979757e16b67ac7e_2.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_c7e3(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_c7e3, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/su/tmp/images/979757e16b67ac7e_3.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_3d31(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_3d31, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/su/tmp/images/4063377442ea93d3_1.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_3d32(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_3d32, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/su/tmp/images/4063377442ea93d3_2.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_ffe1(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_ffe1, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        brightnessjitter = transforms.ColorJitter(brightness=(0.3, 0.3))
        contrastjitter = transforms.ColorJitter(contrast=(0.8, 0.8))
        saturationjitter = transforms.ColorJitter(saturation=(0.5, 0.5))

        img_path = '/root/su/tmp/images/fe94909a2fad4ffe_1.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_OtherOne_test_focus(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset=None, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_OtherOne_test_focus, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])

        img_path = '/root/su/tmp/images/fe94909a2fad4ffe_2.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_FeatureSimilarityLoss(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix, success_attack

class DTMI_Focus(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            # classifier_loss = self.loss_fn(logits[-batch_size:], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) * 0.1 + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix, success_attack
    
class DTMI_Focus_Mask(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus_Mask, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C, _, _ = x.shape
            bernoulli = torch.distributions.bernoulli.Bernoulli(0.5)
            mask = bernoulli.sample((N, C, 1, 1)).cuda()
            # mask = torch.normal(1.0, 0.5, size=(N, C, 1, 1)).cuda()
            # k = int(C * 0.5)
            # topk = x.topk(k=k, dim=1).values[:, k-1]
            # mask = x >= topk.view(N, 1)
            res = x * mask
            return tuple([res])
        # set hook
        # if self.model_name == 'densenet121':
        #     # self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].features.transition3.register_forward_pre_hook(pre_hook)  # after denseblock3
        # elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
        #     # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].layer4.register_forward_pre_hook(pre_hook)  # after layer3
        # elif self.model_name == 'inception_v3':
        #     # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].Mixed_7a.register_forward_pre_hook(pre_hook)  # after Mixed_6e
        # elif self.model_name == 'vgg16_bn':
        #     # self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].features[33].register_forward_pre_hook(pre_hook)  # after features[32]
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_Mask_test(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus_Mask_test, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C, _, _ = x.shape
            bernoulli = torch.distributions.bernoulli.Bernoulli(0.5)
            mask = bernoulli.sample((N, C, 1, 1)).cuda()
            # mask = torch.normal(1.0, 0.5, size=(N, C)).cuda()
            # k = int(C * 0.5)
            # topk = x.topk(k=k, dim=1).values[:, k-1]
            # mask = x >= topk.view(N, 1)
            res = x * mask
            return tuple([res])
        # set hook
        if self.model_name == 'densenet121':
            # self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].features.transition3.register_forward_pre_hook(pre_hook)  # after denseblock3
        elif self.model_name == 'resnet50':
            # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].layer4.register_forward_pre_hook(pre_hook)  # after layer3
        elif self.model_name == 'inception_v3':
            # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].Mixed_7a.register_forward_pre_hook(pre_hook)  # after Mixed_6e
        elif self.model_name == 'vgg16_bn':
            # self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].features[33].register_forward_pre_hook(pre_hook)  # after features[32]

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        
        img_path = '/root/datasets/nips17_adversarial_competition_dataset/images-focus-resnet50-check-label/60ed157b21d49c4c.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()

        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_test(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus_test, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0

        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        
        img_path = '/root/su/tmp/images/4063377442ea93d3_non_sa.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()

        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_test_pixel(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus_test_pixel, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0

        transform_nips = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
        ])
        
        img_path = '/root/su/tmp/images/ff5182599937c1ec_11.png'
        img = Image.open(img_path).convert('RGB')
        img = transform_nips(img)

        random_img = torch.stack([img for i in range(batch_size)]).cuda()

        for itr in range(self.steps):
            self.activations = []
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(random_img)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_ActivationVarianceLoss(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Focus_ActivationVarianceLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        self.penultimate = []
        def forward_hook(module, input, output):
            self.penultimate += input[0].tolist()
            return None
        # set hook
        if self.model_name == 'densenet121':
            self.hook = self.model[1].classifier.register_forward_hook(forward_hook)
        elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
            self.hook = self.model[1].fc.register_forward_hook(forward_hook)
        elif self.model_name == 'inception_v3':
            self.hook = self.model[1].fc.register_forward_hook(forward_hook)
        elif self.model_name == 'vgg16_bn':
            self.hook = self.model[1].classifier[6].register_forward_hook(forward_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            self.penultimate = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            variance = np.var(self.penultimate, axis=1).sum()
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0 + variance * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_ActivationVarianceLoss_test(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, ori=True, aux=True, var_cof=1.0):
        super(DTMI_Focus_ActivationVarianceLoss_test, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.ori = ori
        self.aux = aux
        self.var_cof = var_cof

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        self.penultimate = []
        def forward_hook(module, input, output):
            self.penultimate += input[0].tolist()
            return None
        # set hook
        if self.model_name == 'densenet121':
            self.hook = self.model[1].classifier.register_forward_hook(forward_hook)
        elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
            self.hook = self.model[1].fc.register_forward_hook(forward_hook)
        elif self.model_name == 'inception_v3':
            self.hook = self.model[1].fc.register_forward_hook(forward_hook)
        elif self.model_name == 'vgg16_bn':
            self.hook = self.model[1].classifier[6].register_forward_hook(forward_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            self.penultimate = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            variance = 0
            if self.ori:
                variance += np.var(self.penultimate[:batch_size], axis=1).sum()
            if self.aux:
                variance += np.var(self.penultimate[batch_size:], axis=1).sum()
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0 + variance * self.var_cof
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_ActivationVarianceMeanLoss_test(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, ori=True, aux=True, var_cof=1.0, mean_cof=1.0, squ_cof=1.0, norm_cof=1.0):
        super(DTMI_Focus_ActivationVarianceMeanLoss_test, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.ori = ori
        self.aux = aux
        self.var_cof = var_cof
        self.mean_cof = mean_cof
        self.squ_cof = squ_cof
        self.norm_cof = norm_cof
        self.itr = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        self.penultimate = []
        def forward_hook(module, input, output):
            if len(output) == 4:
                x = torch.mean(output, dim=[2, 3])
            else:
                x = output
            self.penultimate += x
            return None
        # set hook
        # if self.model_name == 'densenet121':
        #     # self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].features.denseblock3.register_forward_hook(forward_hook)  # after denseblock3
        # elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
        #     # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].layer3.register_forward_hook(forward_hook)  # after layer3
        # elif self.model_name == 'inception_v3':
        #     # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].Mixed_6e.register_forward_hook(forward_hook)  # after Mixed_6e
        # elif self.model_name == 'vgg16_bn':
        #     # self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)
        #     self.hook = self.model[1].features[32].register_forward_hook(forward_hook)  # after features[32]
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.itr = itr
            self.activations = []
            self.penultimate = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            variance = 0
            mean = 0
            square = 0
            norm = 0
            self.penultimate = torch.stack(self.penultimate)
            if self.ori:
                variance += torch.var(self.penultimate[:batch_size], dim=1).sum()
                mean += torch.mean(self.penultimate[:batch_size], dim=1).sum()
                square += self.penultimate[:batch_size].pow(2).mean(dim=1).sum()
                norm += torch.norm(self.penultimate[:batch_size], dim=1).sum()
            if self.aux:
                variance += torch.var(self.penultimate[batch_size:], dim=1).sum()
                mean += torch.mean(self.penultimate[batch_size:], dim=1).sum()
                square += self.penultimate[batch_size:].pow(2).mean(dim=1).sum()
                norm += torch.norm(self.penultimate[batch_size:], dim=1).sum()
            # var_cof_cnt = self.var_cof * (2 / math.pi * math.atan(self.itr / 100))
            # mean_cof_cnt = self.mean_cof * (2 / math.pi * math.atan(self.itr / 100))
            rnd = (torch.rand(1) <= 1.0).item()
            var_cof_cnt = self.var_cof * rnd
            mean_cof_cnt = self.mean_cof * rnd
            squ_cof_cnt = self.squ_cof * rnd
            norm_cof_cnt = self.norm_cof * rnd
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0 + variance * var_cof_cnt + mean * mean_cof_cnt + square * squ_cof_cnt + norm * norm_cof_cnt
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_ActivationSuppress(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, ori=True, aux=True, var_cof=1.0, mean_cof=1.0):
        super(DTMI_Focus_ActivationSuppress, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.ori = ori
        self.aux = aux
        self.var_cof = var_cof
        self.mean_cof = mean_cof

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        self.penultimate = []
        def forward_hook(module, input, output):
            if len(input.shape) == 4:
                x = torch.mean(output, dim=[2, 3])
            else:
                x = input
            self.penultimate += x.tolist()
            return None
        # set hook
        if self.model_name == 'densenet121':
            self.hook = self.model[1].classifier.register_forward_hook(forward_hook)
            # self.hook = self.model[1].features.denseblock3.register_forward_hook(forward_hook)  # after denseblock3
        elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
            self.hook = self.model[1].fc.register_forward_hook(forward_hook)
            # self.hook = self.model[1].layer3.register_forward_hook(forward_hook)  # after layer3
        elif self.model_name == 'inception_v3':
            self.hook = self.model[1].fc.register_forward_hook(forward_hook)
            # self.hook = self.model[1].Mixed_6e.register_forward_hook(forward_hook)  # after Mixed_6e
        elif self.model_name == 'vgg16_bn':
            self.hook = self.model[1].classifier[6].register_forward_hook(forward_hook)
            # self.hook = self.model[1].features[32].register_forward_hook(forward_hook)  # after features[32]

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            self.penultimate = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            variance = 0
            mean = 0
            # if self.ori:
            #     variance += np.var(self.penultimate[:batch_size], axis=1).sum()
            #     mean += np.mean(self.penultimate[:batch_size], axis=1).sum()
            # if self.aux:
            #     variance += np.var(self.penultimate[batch_size:], axis=1).sum()
            #     mean += np.mean(self.penultimate[batch_size:], axis=1).sum()
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0 + np.sum()
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_WCD(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WCD, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            p = score / score.sum(dim=1, keepdim=True)
            p_r = torch.ones_like(p) / p
            r = torch.rand_like(p_r)
            key = r.pow(p_r)
            k = int(C * self.drop_prop)  # hyper parameter
            if self.small_part:
                mask = torch.stack([key[i] <= torch.kthvalue(key[i], k)[0] for i in range(N)])
            else:
                mask = torch.stack([key[i] >= torch.kthvalue(key[i], k)[0] for i in range(N)])
            # k2 = int(C * (1 - self.drop_prop))
            # mask = torch.stack([(key[i] <= torch.kthvalue(key[i], k)[0]) + (key[i] >= torch.kthvalue(key[i], k2)[0]) for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C)).cuda()
            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1)
            else:
                res = x * mask
            return tuple([res])
        # set hook
        # if self.model_name == 'densenet121':
        #     # self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
        #     # self.hook = self.model[1].features.transition3.register_forward_pre_hook(pre_hook)  # after denseblock3
        #     self.hook = self.model[1].features.norm5.register_forward_pre_hook(pre_hook)  # after denseblock4
        # elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
        #     # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        #     # self.hook = self.model[1].layer4.register_forward_pre_hook(pre_hook)  # after layer3
        #     self.hook = self.model[1].avgpool.register_forward_pre_hook(pre_hook)  # after layer4
        # elif self.model_name == 'inception_v3':
        #     # self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        #     # self.hook = self.model[1].Mixed_7a.register_forward_pre_hook(pre_hook)  # after Mixed_6e
        #     self.hook = self.model[1].avgpool.register_forward_pre_hook(pre_hook)  # after Mixed_7c
        # elif self.model_name == 'vgg16_bn':
        #     # self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)
        #     # self.hook = self.model[1].features[33].register_forward_pre_hook(pre_hook)  # after features[32]
        #     self.hook = self.model[1].features[43].register_forward_pre_hook(pre_hook)  # after features[42]
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        torch.save(self.fluency, '/root/su/tmp/act_fluency/randomls3507.pt')

        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_WCD_double(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WCD_double, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()
            p = score / score.sum(dim=1, keepdim=True)
            p_r = torch.ones_like(p) / p
            r = torch.rand_like(p_r)
            key = r.pow(p_r)
            k = int(C * self.drop_prop)  # hyper parameter
            # if self.small_part:
            #     mask = torch.stack([key[i] <= torch.kthvalue(key[i], k)[0] for i in range(N)])
            # else:
            #     mask = torch.stack([key[i] >= torch.kthvalue(key[i], k)[0] for i in range(N)])
            k2 = int(C * (1 - self.drop_prop))
            # print('k2-------------------------:', k2)
            mask = torch.stack([(key[i] <= torch.kthvalue(key[i], k)[0]) + (key[i] >= torch.kthvalue(key[i], k2)[0]) for i in range(N)])
            # print('before:', mask[0].sum())
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C)).cuda()
            # print('after:', mask[0].sum())
            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1)
            else:
                res = x * mask
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            sign = 'randomls4505_resnet50_depth4'
            if (itr + 1) % 100 == 0:
                flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                if not os.path.exists(flu_name + '.pt'):
                    torch.save(self.fluency, flu_name + '.pt')
                else:
                    flag = 1
                    while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                        flag += 1
                    torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                if not os.path.exists(act_name + '.pt'):
                    torch.save(self.act, act_name + '.pt')
                else:
                    flag = 1
                    while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                        flag += 1
                    torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                print('save {}!'.format(itr+1))
        flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        if not os.path.exists(flu_name + '.pt'):
            torch.save(self.fluency, flu_name + '.pt')
        else:
            flag = 1
            while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                flag += 1
            torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        act_name = '/root/su/tmp/act/{}'.format(sign)
        if not os.path.exists(act_name + '.pt'):
            torch.save(self.act, act_name + '.pt')
        else:
            flag = 1
            while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                flag += 1
            torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_WCD_small(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WCD_small, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()

            score = score.abs().detach().clone().cpu()
            r = torch.rand_like(score) * torch.rand_like(score)
            key = r * score
            k = int(C * self.drop_prop)  # hyper parameter
            mask = torch.stack([key[i] <= torch.kthvalue(key[i], k)[0] for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C))

            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1).cuda()
            else:
                res = x * mask.cuda()
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 1:
                sign = 'vgg16_bn_depth3'
                if (itr + 1) % 100 == 0:
                    flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                    if not os.path.exists(flu_name + '.pt'):
                        torch.save(self.fluency, flu_name + '.pt')
                    else:
                        flag = 1
                        while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                            flag += 1
                        torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                    act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                    if not os.path.exists(act_name + '.pt'):
                        torch.save(self.act, act_name + '.pt')
                    else:
                        flag = 1
                        while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                            flag += 1
                        torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                    print('save {}!'.format(itr+1))
        # flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        # if not os.path.exists(flu_name + '.pt'):
        #     torch.save(self.fluency, flu_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        # act_name = '/root/su/tmp/act/{}'.format(sign)
        # if not os.path.exists(act_name + '.pt'):
        #     torch.save(self.act, act_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_WCD_small_pro(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WCD_small_pro, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()

            score = score.abs().detach().clone().cpu()
            r = torch.rand_like(score) * torch.rand_like(score)
            key = r * score
            p1 = (score > 0.0).sum(dim=1) / C
            mask = torch.stack([key[i] <= torch.kthvalue(key[i], int((1 - p1[i] + p1[i] * self.drop_prop) * C))[0] for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C))

            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1).cuda()
            else:
                res = x * mask.cuda()
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 1:
                sign = 'vgg16_bn_depth3'
                if (itr + 1) % 100 == 0:
                    flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                    if not os.path.exists(flu_name + '.pt'):
                        torch.save(self.fluency, flu_name + '.pt')
                    else:
                        flag = 1
                        while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                            flag += 1
                        torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                    act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                    if not os.path.exists(act_name + '.pt'):
                        torch.save(self.act, act_name + '.pt')
                    else:
                        flag = 1
                        while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                            flag += 1
                        torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                    print('save {}!'.format(itr+1))
        # flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        # if not os.path.exists(flu_name + '.pt'):
        #     torch.save(self.fluency, flu_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        # act_name = '/root/su/tmp/act/{}'.format(sign)
        # if not os.path.exists(act_name + '.pt'):
        #     torch.save(self.act, act_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_WCD_gauss_pro(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5, gauss_std=0.5, epsilon=16./255.):
        super(DTMI_Focus_WCD_gauss_pro, self).__init__(loss_fn, eval_steps, steps, target, epsilon=epsilon)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p
        self.gauss_std = gauss_std

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()

            score = score.abs().detach().clone().cpu()
            key = score * torch.normal(1, self.gauss_std, size=(score.shape))
            p1 = (score > 0.0).sum(dim=1) / C
            mask = torch.stack([key[i] <= torch.kthvalue(key[i], int((1 - p1[i] + p1[i] * self.drop_prop) * C))[0] for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C))

            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1).cuda()
            else:
                res = x * mask.cuda()
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        grad_norm = []
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 1:
                sign = 'densenet121_Logit_depth4'
                # if (itr + 1) % 100 == 0:
                #     flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                #     if not os.path.exists(flu_name + '.pt'):
                #         torch.save(self.fluency, flu_name + '.pt')
                #     else:
                #         flag = 1
                #         while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                #             flag += 1
                #         torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                #     act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                #     if not os.path.exists(act_name + '.pt'):
                #         torch.save(self.act, act_name + '.pt')
                #     else:
                #         flag = 1
                #         while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                #             flag += 1
                #         torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                #     print('save {}!'.format(itr+1))
            if batch_size == 20:
                grad_norm.append(torch.mean(torch.norm(grad_c.view(batch_size, -1), dim=1).cpu()).item())
                if (itr + 1) % 100 == 0:
                    print('{}!'.format(itr + 1))
        if batch_size == 20:
            norm_name = '/root/su/tmp/grad_norm/norm_SWFD_CE'
            if not os.path.exists(norm_name + '.npy'):
                np.save(norm_name + '.npy', np.array(grad_norm))
            else:
                flag = 1
                while os.path.exists(norm_name + '({})'.format(flag) + '.npy'):
                    flag += 1
                np.save(norm_name + '({})'.format(flag) + '.npy', np.array(grad_norm))
            print('grad norm saved!')
        # flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        # if not os.path.exists(flu_name + '.pt'):
        #     torch.save(self.fluency, flu_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        # act_name = '/root/su/tmp/act/{}'.format(sign)
        # if not os.path.exists(act_name + '.pt'):
        #     torch.save(self.act, act_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_nonFocus_WCD_gauss_pro(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5, gauss_std=0.5, epsilon=16./255.):
        super(DTMI_nonFocus_WCD_gauss_pro, self).__init__(loss_fn, eval_steps, steps, target, epsilon=epsilon)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p
        self.gauss_std = gauss_std

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()

            score = score.abs().detach().clone().cpu()
            key = score * torch.normal(1, self.gauss_std, size=(score.shape))
            p1 = (score > 0.0).sum(dim=1) / C
            mask = torch.stack([key[i] <= torch.kthvalue(key[i], int((1 - p1[i] + p1[i] * self.drop_prop) * C))[0] for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C))

            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1).cuda()
            else:
                res = x * mask.cuda()
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        grad_norm = []
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, used_label)
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 1:
                sign = 'densenet121_Logit_depth4'
                # if (itr + 1) % 100 == 0:
                #     flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                #     if not os.path.exists(flu_name + '.pt'):
                #         torch.save(self.fluency, flu_name + '.pt')
                #     else:
                #         flag = 1
                #         while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                #             flag += 1
                #         torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                #     act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                #     if not os.path.exists(act_name + '.pt'):
                #         torch.save(self.act, act_name + '.pt')
                #     else:
                #         flag = 1
                #         while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                #             flag += 1
                #         torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                #     print('save {}!'.format(itr+1))
            if batch_size == 20:
                grad_norm.append(torch.mean(torch.norm(grad_c.view(batch_size, -1), dim=1).cpu()).item())
                if (itr + 1) % 100 == 0:
                    print('{}!'.format(itr + 1))
        if batch_size == 20:
            norm_name = '/root/su/tmp/grad_norm/norm_SWFD_CE'
            if not os.path.exists(norm_name + '.npy'):
                np.save(norm_name + '.npy', np.array(grad_norm))
            else:
                flag = 1
                while os.path.exists(norm_name + '({})'.format(flag) + '.npy'):
                    flag += 1
                np.save(norm_name + '({})'.format(flag) + '.npy', np.array(grad_norm))
            print('grad norm saved!')
        # flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        # if not os.path.exists(flu_name + '.pt'):
        #     torch.save(self.fluency, flu_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        # act_name = '/root/su/tmp/act/{}'.format(sign)
        # if not os.path.exists(act_name + '.pt'):
        #     torch.save(self.act, act_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix

class DTMI_nonFocus_WCD_gauss_pro_allLayer(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5, gauss_std=0.5, epsilon=16./255.):
        super(DTMI_nonFocus_WCD_gauss_pro_allLayer, self).__init__(loss_fn, eval_steps, steps, target, epsilon=epsilon)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p
        self.gauss_std = gauss_std

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        for i in range(4):
            target_layer = self._target_layer(self.model_name, i+1)
            target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()

            score = score.abs().detach().clone().cpu()
            key = score * torch.normal(1, self.gauss_std, size=(score.shape))
            p1 = (score > 0.0).sum(dim=1) / C
            mask = torch.stack([key[i] <= torch.kthvalue(key[i], int((1 - p1[i] + p1[i] * self.drop_prop) * C))[0] for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C))

            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1).cuda()
            else:
                res = x * mask.cuda()
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        grad_norm = []
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, used_label)
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 1:
                sign = 'densenet121_Logit_depth4'
                # if (itr + 1) % 100 == 0:
                #     flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                #     if not os.path.exists(flu_name + '.pt'):
                #         torch.save(self.fluency, flu_name + '.pt')
                #     else:
                #         flag = 1
                #         while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                #             flag += 1
                #         torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                #     act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                #     if not os.path.exists(act_name + '.pt'):
                #         torch.save(self.act, act_name + '.pt')
                #     else:
                #         flag = 1
                #         while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                #             flag += 1
                #         torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                #     print('save {}!'.format(itr+1))
            if batch_size == 20:
                grad_norm.append(torch.mean(torch.norm(grad_c.view(batch_size, -1), dim=1).cpu()).item())
                if (itr + 1) % 100 == 0:
                    print('{}!'.format(itr + 1))
        if batch_size == 20:
            norm_name = '/root/su/tmp/grad_norm/norm_SWFD_CE'
            if not os.path.exists(norm_name + '.npy'):
                np.save(norm_name + '.npy', np.array(grad_norm))
            else:
                flag = 1
                while os.path.exists(norm_name + '({})'.format(flag) + '.npy'):
                    flag += 1
                np.save(norm_name + '({})'.format(flag) + '.npy', np.array(grad_norm))
            print('grad norm saved!')
        # flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        # if not os.path.exists(flu_name + '.pt'):
        #     torch.save(self.fluency, flu_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        # act_name = '/root/su/tmp/act/{}'.format(sign)
        # if not os.path.exists(act_name + '.pt'):
        #     torch.save(self.act, act_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_WCD_gauss_pro_fix(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5, gauss_std=0.5, epsilon=16./255.):
        super(DTMI_Focus_WCD_gauss_pro_fix, self).__init__(loss_fn, eval_steps, steps, target, epsilon=epsilon)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p
        self.gauss_std = gauss_std

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        # self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print(x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            if len(x.shape) == 4:
                score = torch.mean(x, dim=[2, 3])
            else:
                score = x
            self.act = score[0].detach().clone().cpu()

            score = score.abs().detach().clone().cpu()
            key = score * torch.normal(1, self.gauss_std, size=(score.shape))
            p1 = (score > 0.0).sum(dim=1) / C
            mask = torch.stack([key[i] <= torch.kthvalue(key[i], int((1 - p1[i] + p1[i] * self.drop_prop) * C))[0] for i in range(N)])
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C))

            self.fluency += mask[0].detach().clone().cpu().type(torch.int)
            if len(x.shape) == 4:
                res = x * mask.view(N, C, 1, 1).cuda() / (self.drop_prop * self.rnd_p)
            else:
                res = x * mask.cuda() / (self.drop_prop * self.rnd_p)
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.fluency = None
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            
            if batch_size == 1:
                sign = 'vgg16_bn_depth3'
                if (itr + 1) % 100 == 0:
                    flu_name = '/root/su/tmp/act_fluency/{}_{}'.format(sign, itr+1)
                    if not os.path.exists(flu_name + '.pt'):
                        torch.save(self.fluency, flu_name + '.pt')
                    else:
                        flag = 1
                        while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                            flag += 1
                        torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
                    act_name = '/root/su/tmp/act/{}_{}'.format(sign, itr+1)
                    if not os.path.exists(act_name + '.pt'):
                        torch.save(self.act, act_name + '.pt')
                    else:
                        flag = 1
                        while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
                            flag += 1
                        torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
                    print('save {}!'.format(itr+1))
        # flu_name = '/root/su/tmp/act_fluency/{}'.format(sign)
        # if not os.path.exists(flu_name + '.pt'):
        #     torch.save(self.fluency, flu_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        # act_name = '/root/su/tmp/act/{}'.format(sign)
        # if not os.path.exists(act_name + '.pt'):
        #     torch.save(self.act, act_name + '.pt')
        # else:
        #     flag = 1
        #     while os.path.exists(act_name + '({})'.format(flag) + '.pt'):
        #         flag += 1
        #     torch.save(self.act, act_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_WCD_pros(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WCD_pros, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p
        self.itr = 0

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C, _, _ = x.shape
            # print(x.shape)
            score = torch.mean(x, dim=[2, 3])
            p = score / score.sum(dim=1, keepdim=True)
            p_r = torch.ones_like(p) / p
            r = torch.rand_like(p_r)
            key = r.pow(p_r)
            k = int(C * self.drop_prop)  # hyper parameter
            # if self.small_part:
            #     mask = torch.stack([key[i] <= torch.kthvalue(key[i], k)[0] for i in range(N)])
            # else:
            #     mask = torch.stack([key[i] >= torch.kthvalue(key[i], k)[0] for i in range(N)])
            k2 = int(C * (1 - self.drop_prop))
            mask = torch.stack([(key[i] <= torch.kthvalue(key[i], k)[0]) + (key[i] >= torch.kthvalue(key[i], k2)[0]) for i in range(N)])
            p_max = 1 - self.rnd_p
            p = p_max * (2 / math.pi * math.atan(self.itr / 25))
            bernoulli = torch.distributions.bernoulli.Bernoulli(1 - p)
            mask = mask * bernoulli.sample((N, C)).cuda()
            res = x * mask.view(N, C, 1, 1)
            return tuple([res])
        # set hook
        select_layer = self._pre_target_layer(self.model_name, self.depth)
        self.hook = select_layer.register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.itr = itr
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            # classifier_loss = self.loss_fn(logits[-batch_size:], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Focus_WD(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WD, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _get_weights(self, target_labels):
        if self.model_name == 'densenet121':
            for param in self.model[1].classifier.state_dict():
                if 'weight' in param:
                    weights = self.model[1].classifier.state_dict()[param]
        elif self.model_name == 'resnet50' or self.model_name == 'inception_v3':
            for param in self.model[1].fc.state_dict():
                if 'weight' in param:
                    weights = self.model[1].fc.state_dict()[param]
        elif self.model_name == 'vgg16_bn':
            for param in self.model[1].classifier[6].state_dict():
                if 'weight' in param:
                    weights = self.model[1].classifier[6].state_dict()[param]
        return weights[target_labels]

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape
            # print('haha!!!!!!!!!!!!!!!!!!!!!!',x.shape)
            bound = torch.rand(1).clamp(min=0.0).item() * self.drop_prop
            mask = (self.weights.abs() > bound)
            sum = mask.sum().item()
            bernoulli = torch.distributions.bernoulli.Bernoulli(self.rnd_p)
            mask = mask * bernoulli.sample((N, C)).cuda()
            res = x * mask
            return tuple([res])
        # set hook
        if self.model_name == 'densenet121':
            self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
            self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'inception_v3':
            self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'vgg16_bn':
            self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.weights = self._get_weights(torch.cat([used_label, used_label], dim=0))

        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_WD_sl(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WD_sl, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _get_weights(self, target_labels):
        if self.model_name == 'densenet121':
            for param in self.model[1].classifier.state_dict():
                if 'weight' in param:
                    weights = self.model[1].classifier.state_dict()[param]
        elif self.model_name == 'resnet50' or self.model_name == 'inception_v3':
            for param in self.model[1].fc.state_dict():
                if 'weight' in param:
                    weights = self.model[1].fc.state_dict()[param]
        elif self.model_name == 'vgg16_bn':
            for param in self.model[1].classifier[6].state_dict():
                if 'weight' in param:
                    weights = self.model[1].classifier[6].state_dict()[param]
        return weights[target_labels]

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape[:2]
            # print('haha!!!!!!!!!!!!!!!!!!!!!!',x.shape)
            if self.fluency == None:
                self.fluency = torch.zeros(C)
            mask1 = (self.weights.abs() >= 0.001)
            p1 = self.drop_prop * self.rnd_p
            mask1 = torch.stack([mask1[i] * (torch.rand(C).cuda() < (p1 / mask1[i].sum() * C)) for i in range(N)])
            mask2 = (self.weights.abs() < 0.001)
            p2 = self.rnd_p - p1
            mask2 = torch.stack([mask2[i] * (torch.rand(C).cuda() < (p2 / mask2[i].sum() * C)) for i in range(N)])
            self.fluency += (mask1 + mask2)[0].cpu()
            if len(x.shape) == 2:
                res = x * (mask1 + mask2)
            else:
                res = x * (mask1 + mask2).view(N, C, 1, 1)
            return tuple([res])
        # set hook
        if self.model_name == 'densenet121':
            # self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
            self.hook = self.model[1].features.norm5.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
            self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'inception_v3':
            self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'vgg16_bn':
            self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.weights = self._get_weights(torch.cat([used_label, used_label], dim=0))
        self.fluency = None
        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
            if (itr + 1) % 100 == 0:
                flu_name = '/root/su/tmp/act_fluency/sl0605_{}'.format(itr+1)
                if not os.path.exists(flu_name + '.pt'):
                    torch.save(self.fluency, flu_name + '.pt')
                else:
                    flag = 1
                    while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                        flag += 1
                    torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        flu_name = '/root/su/tmp/act_fluency/sl0605'
        if not os.path.exists(flu_name + '.pt'):
            torch.save(self.fluency, flu_name + '.pt')
        else:
            flag = 1
            while os.path.exists(flu_name + '({})'.format(flag) + '.pt'):
                flag += 1
            torch.save(self.fluency, flu_name + '({})'.format(flag) + '.pt')
        
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Focus_WD_ada(Base):
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False, drop_prop=1.0, small_part=True, rnd_p=0.5):
        super(DTMI_Focus_WD_ada, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.tot = 0
        self.drop_prop = drop_prop
        self.small_part = small_part
        self.rnd_p = rnd_p

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()
        self._register_hook()

    def _get_weights(self, target_labels):
        if self.model_name == 'densenet121':
            for param in self.model[1].classifier.state_dict():
                if 'weight' in param:
                    weights = self.model[1].classifier.state_dict()[param]
        elif self.model_name == 'resnet50' or self.model_name == 'inception_v3':
            for param in self.model[1].fc.state_dict():
                if 'weight' in param:
                    weights = self.model[1].fc.state_dict()[param]
        elif self.model_name == 'vgg16_bn':
            for param in self.model[1].classifier[6].state_dict():
                if 'weight' in param:
                    weights = self.model[1].classifier[6].state_dict()[param]
        return weights[target_labels]

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _register_hook(self):
        def pre_hook(module, input):
            x = input[0]
            N, C = x.shape
            # print('haha!!!!!!!!!!!!!!!!!!!!!!',x.shape)
            bound = torch.rand(1).clamp(min=0.0).item() * self.drop_prop
            mask = (self.weights.abs() > bound)
            tmp = torch.rand(mask.shape).cuda()
            mask = torch.stack([mask[i] * (tmp[i] <= min(self.rnd_p / (1.0 * mask[i].sum().item() / C), 1.0)) for i in range(N)])
            res = x * mask.cuda()
            return tuple([res])
        # set hook
        if self.model_name == 'densenet121':
            self.hook = self.model[1].classifier.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'resnet50' or self.model_name == 'resnet18':
            self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'inception_v3':
            self.hook = self.model[1].fc.register_forward_pre_hook(pre_hook)
        elif self.model_name == 'vgg16_bn':
            self.hook = self.model[1].classifier[6].register_forward_pre_hook(pre_hook)

    def _LI_WO_prob(self, X_in):
        X_in = X_in.detach().clone()
        return self.local_transform(X_in)

    def perturb(self, images, focus_images, ori_labels, target_labels):
        adv_images = images.clone()
        focus_images = focus_images.clone().cuda()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        all_models = ['inception_v3', 'resnet50', 'densenet121', 'vgg16_bn']
        black_models = [i for i in all_models if i != self.model_name]
        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        # 存攻击成功的样本编号
        success_attack = {model_name: np.array([]).astype(np.int16) for model_name in black_models}
        # 存攻击样本编号
        ids = torch.arange(batch_size) + self.tot
        ids = ids.cuda()
        self.tot += batch_size

        iter_flag = 0
        if self.MI:
            grad_pre = 0
        self.weights = self._get_weights(torch.cat([used_label, used_label], dim=0))

        for itr in range(self.steps):
            self.activations = []
            # noise = torch.empty_like(focus_images).uniform_(-16./255., 16./255.)
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                # loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(focus_images)+delta], dim=0)
                logits = self.model(accom_inputs)
                # loss_label = torch.cat([used_label, used_label], dim=0)
            # remove hook
            # self.hook.remove()

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits[:batch_size], used_label) + self.loss_fn(logits[-batch_size:], used_label) * 1.0
            classifier_loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # TI operation
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    preds = torch.argmax(this_logit, dim=1)
                    if self.target:
                        success_nums = torch.sum(preds == used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds == used_label].cpu().numpy())
                    else:
                        success_nums = torch.sum(preds != used_label).cpu().item()
                        # success_attack[black_models[m_id]] = np.append(success_attack[black_models[m_id]], ids[preds != used_label].cpu().numpy())
                    result_matrix[m_id, iter_flag] = success_nums
                    # success_attack[black_models[m_id]] = np.unique(success_attack[black_models[m_id]])
                iter_flag += 1
                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    if((itr+1) > 99):
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)
                    else:
                        np.save(os.path.join(OPT_PATH, 'perts', 'pert-{}-itr_0{}'.format(self.model_name, itr + 1)), tmp_pert)
        
        return result_matrix, delta.data, norm_matrix

class DTMI_Impression_FeatureSimilarityLoss(Base):
    
    '''
    Using other class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False):
        super(DTMI_Impression_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        impression = torch.from_numpy(np.load('/root/su/tmp/impression/impression_7.npy')).squeeze(0).cuda()
        impression = F.conv2d(impression, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
        noise = torch.stack([impression for i in range(batch_size)]).cuda()
        for itr in range(self.steps):
            self.activations = []
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(noise)+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, self._LI_WO_prob(noise)+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Same_FeatureSimilarityLoss(Base):
    '''
    Using the same class of images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset, DI=False, TI=False, MI=False):
        super(DTMI_Same_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.target_dataset = target_dataset

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0

        
        for itr in range(self.steps):
            self.activations = []
            
            target_images = torch.stack([self.target_dataset[int(i) * 50 + (itr % 50)][0] for idx, i in enumerate(ori_labels)]).cuda()  # 使用同类图像
            # target_images = torch.stack([self.target_dataset[(int(i) + 1) % 1000][0] for i in target_labels])  # 使用其他图像
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Empty_FeatureSimilarityLoss(Base):
    '''
    Using empty images instead of locality to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False):
        super(DTMI_Empty_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0

        target_images = (torch.ones_like(adv_images) * 0.5).cuda()  # 使用空白图像
        # rnd = torch.empty(len(ori_labels)).uniform_(0, 50).type(torch.long)  # 随机选择同类图像
        # target_images = torch.stack([self.target_dataset[int(i) * 50 + rnd[idx]][0] for idx, i in enumerate(ori_labels)]).cuda()  # 使用同类图像
        # target_images = torch.stack([self.target_dataset[(int(i) + 1) % 1000][0] for i in target_labels])  # 使用其他图像
        for itr in range(self.steps):
            self.activations = []
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Avg_FeatureSimilarityLoss(Base):
    '''
    Using perturbation directly instead of locality of the image to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False):
        super(DTMI_Avg_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0

        avg = torch.Tensor(MEAN).view(1, 3, 1, 1).cuda()
        target_images = (torch.ones_like(adv_images) * avg).cuda()
        # target_images = (torch.ones_like(adv_images) * 0.5).cuda()  # 使用空白图像
        # rnd = torch.empty(len(ori_labels)).uniform_(0, 50).type(torch.long)  # 随机选择同类图像
        # target_images = torch.stack([self.target_dataset[int(i) * 50 + rnd[idx]][0] for idx, i in enumerate(ori_labels)]).cuda()  # 使用同类图像
        # target_images = torch.stack([self.target_dataset[(int(i) + 1) % 1000][0] for i in target_labels])  # 使用其他图像
        for itr in range(self.steps):
            self.activations = []
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        return result_matrix, delta.data, norm_matrix
    
class DTMI_AvgRobust_FeatureSimilarityLoss(Base):
    '''
    Using perturbation directly instead of locality of the image to train the perturbation.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False):
        super(DTMI_AvgRobust_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.beta = self.epsilon * 1.0  # hyper parameter: 0.4 for CE

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0

        avg = torch.Tensor(MEAN).view(1, 3, 1, 1).cuda()
        target_images = (torch.ones_like(adv_images) * avg).cuda()
        
        for itr in range(self.steps):
            self.activations = []
            
            # noise
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta).cuda()
            noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta+noise], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, target_images+delta+noise], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1
        return result_matrix, delta.data, norm_matrix
    
class DTMI_Zero_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Zero_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0

        for itr in range(self.steps):
            self.activations = []
            
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label.long())

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_Robust_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Robust_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.beta = self.epsilon * 0.8  # hyper parameter: 0.4 for CE

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        for itr in range(self.steps):
            self.activations = []
            
            # noise = torch.randn(adv_images.shape).cuda()
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta).cuda()
            noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label.long())

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix

class DTMI_RandRobust_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_RandRobust_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.beta = self.epsilon * 0.4  # hyper parameter: 0.4 for CE

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        for itr in range(self.steps):
            self.activations = []
            
            # noise
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta) + torch.normal(0.5, 0.2, size=(1, 3, 1, 1)).cuda()
            # noise = (torch.normal(0, 0.8, size=adv_images.shape) + torch.normal(0.5, 0.9, size=(1, 3, 1, 1))).cuda()
            # noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            # classifier_loss = self.loss_fn(logits[:batch_size], used_label)
            classifier_loss = self.loss_fn(logits, loss_label.long())

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_RobustKL_FeatureSimilarityLoss(Base):
    '''
    Incorporate locality of images and the feature similarity loss between global features and local features.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_RobustKL_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.beta = self.epsilon * 0.4  # hyper parameter: 0.4 for CE
        self.kl = nn.KLDivLoss(reduction='batchmean')

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
            
        for itr in range(self.steps):
            self.activations = []
            
            # noise = torch.randn(adv_images.shape).cuda()
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta).cuda()
            noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            if self.DI:
                accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
                logits = self.model(self._DI(accom_inputs))
                loss_label = torch.cat([used_label, used_label], dim=0)
            else:
                accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
                logits = self.model(accom_inputs)
                loss_label = torch.cat([used_label, used_label], dim=0)

            loss_label = torch.eye(1000)[loss_label.tolist()].cuda()
            # KL loss
            kl_loss = 0
            kl_loss += self.kl(F.log_softmax(logits, dim=1), F.softmax(loss_label, dim=1))
            kl_loss += self.kl(F.log_softmax(loss_label, dim=1), F.softmax(logits, dim=1))

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = kl_loss * 3 + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_MulFtCE_FeatureSimilarityLoss(Base):
    '''
    Utilize the feature maps from multiple layers of CNN instead of classification loss.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_distr, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_MulFtCE_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_distr = target_distr
        self.beta = self.epsilon * 0.2  # hyper parameter: 0.4 for CE

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            
            # noise for perturbation
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta).cuda()
            noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)

            # proxy target images
            # target_images_num = 20  # num of target images for each class
            # target_images = torch.stack([self.target_dataset[label*50 + (itr%target_images_num)][0] for label in target_labels]).cuda()

            accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)
            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)

            # logits of proxy target images
            target_images_distr = torch.stack([self.target_distr[label] for label in target_labels]).cuda()

            classifier_loss = 0
            classifier_loss += self.loss_fn(logits[:batch_size], target_images_distr)
            classifier_loss += self.loss_fn(logits[batch_size:batch_size*2], target_images_distr)

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][batch_size:batch_size*2].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)
            loss = classifier_loss + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_MulFtKL_FeatureSimilarityLoss(Base):
    '''
    Utilize the feature maps from multiple layers of CNN instead of classification loss.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_distr, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_MulFtKL_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_distr = target_distr
        self.beta = self.epsilon * 0.4  # hyper parameter: 0.4 for CE
        self.kl = nn.KLDivLoss(reduction='batchmean')

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        avg = torch.Tensor(MEAN).view(1, 3, 1, 1).cuda()
        avg_images = (torch.ones_like(adv_images) * avg).cuda()
        for itr in range(self.steps):
            self.activations = []
            
            # noise for perturbation
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta).cuda()
            noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)

            # proxy target images
            # target_images_num = 20  # num of target images for each class
            # target_images = torch.stack([self.target_dataset[label*50 + (itr%target_images_num)][0] for label in target_labels]).cuda()

            # accom_inputs = torch.cat([adv_images+delta, noise + delta + avg_images], dim=0)  # AvgRobust
            accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)  # Robust
            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)

            # logits of proxy target images
            target_images_distr = torch.stack([self.target_distr[label] for label in target_labels]).cuda()

            kl_loss = 0
            kl_loss += self.kl(F.log_softmax(logits[:batch_size], dim=1), F.softmax(target_images_distr, dim=1))
            kl_loss += self.kl(F.log_softmax(target_images_distr, dim=1), F.softmax(logits[:batch_size], dim=1))
            kl_loss += self.kl(F.log_softmax(logits[batch_size:batch_size*2], dim=1), F.softmax(target_images_distr, dim=1))
            kl_loss += self.kl(F.log_softmax(target_images_distr, dim=1), F.softmax(logits[batch_size:batch_size*2], dim=1))

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][batch_size:batch_size*2].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)

            loss = kl_loss * 3 + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_MulFtKLR_FeatureSimilarityLoss(Base):
    '''
    Utilize the feature maps from multiple layers of CNN instead of classification loss.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_distr, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_MulFtKLR_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_distr = target_distr
        self.beta = self.epsilon * 0.8  # hyper parameter: 0.4 for CE
        self.kl = nn.KLDivLoss(reduction='batchmean')

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        avg = torch.Tensor(MEAN).view(1, 3, 1, 1).cuda()
        avg_images = (torch.ones_like(adv_images) * avg).cuda()
        for itr in range(self.steps):
            self.activations = []
            
            # noise for perturbation
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta) + torch.normal(0.5, 0.4, size=(1, 3, 1, 1)).cuda()
            # noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)

            # proxy target images
            # target_images_num = 20  # num of target images for each class
            # target_images = torch.stack([self.target_dataset[label*50 + (itr%target_images_num)][0] for label in target_labels]).cuda()

            # accom_inputs = torch.cat([adv_images+delta, noise + delta + avg_images], dim=0)  # AvgRobust
            accom_inputs = torch.cat([adv_images+delta, noise + delta], dim=0)  # Robust
            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)

            # logits of proxy target images
            target_images_distr = torch.stack([self.target_distr[label] for label in target_labels]).cuda()

            kl_loss = 0
            kl_loss += self.kl(F.log_softmax(logits[:batch_size], dim=1), F.softmax(target_images_distr, dim=1))
            kl_loss += self.kl(F.log_softmax(target_images_distr, dim=1), F.softmax(logits[:batch_size], dim=1))
            kl_loss += self.kl(F.log_softmax(logits[batch_size:batch_size*2], dim=1), F.softmax(target_images_distr, dim=1))
            kl_loss += self.kl(F.log_softmax(target_images_distr, dim=1), F.softmax(logits[batch_size:batch_size*2], dim=1))

            # 计算中间层输出的余弦相似度
            fs_loss = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][batch_size:batch_size*2].view(batch_size, -1))
            fs_loss = torch.mean(fs_loss)

            loss = kl_loss * 4 + self.coef * used_coef * fs_loss
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix
    
class DTMI_Dual_FeatureSimilarityLoss(Base):
    '''
    Utilize the feature maps from multiple layers of CNN instead of classification loss.
    '''
    def __init__(self, model_name, depth, coef, scale, model, eval_models, loss_fn, eval_steps, steps, target, target_dataset, DI=False, TI=False, MI=False, save_perts=False):
        super(DTMI_Dual_FeatureSimilarityLoss, self).__init__(loss_fn, eval_steps, steps, target)
        self.start, self.interval = scale  # 图片截取范围
        self.coef = coef  # 特征相似度损失系数
        self.model_name = model_name  # 模型名
        self.depth = depth  # 选择的中间层
        self.model = model  # 模型
        self.eval_models = eval_models  # 黑盒模型
        self.save_perts = save_perts
        self.target_dataset = target_dataset
        self.beta = self.epsilon * 0.4  # hyper parameter: 0.4 for CE
        self.kl = nn.KLDivLoss(reduction='batchmean')

        self.DI, self.TI, self.MI = DI, TI, MI  # 是否使用DI、TI、MI方法
        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

        self.local_transform = torchvision.transforms.RandomResizedCrop(224, scale=(self.start, self.start+self.interval))
        self._register_forward()

    def _register_forward(self):
        '''
        'inception_v3', 'resnet50', 'densenet121', 'vgg16_bn'
        '''
        self.activations = []
        # 得到该层输出
        def forward_hook(module, input, output):
            self.activations += [output]
            return None
        # 在该层上设置hook
        target_layer = self._target_layer(self.model_name, self.depth)
        target_layer.register_forward_hook(forward_hook)  # 在不改动网络结构的情况下获取网络中间层输出

    def _LI_WO_prob(self, X_in):
        return self.local_transform(X_in)

    def perturb(self, images, ori_labels, target_labels):
        adv_images = images.clone()
        batch_size = adv_images.shape[0]
        if self.target:
            used_label = target_labels
            used_coef = -1
        else:
            used_label = ori_labels
            used_coef = 1

        delta = torch.zeros_like(adv_images,requires_grad=True).cuda()

        # 结果矩阵，用于计算黑盒的攻击结果
        result_matrix = np.zeros((len(self.eval_models), len(self.eval_steps)))
        # 存梯度
        norm_matrix = np.zeros((self.steps, batch_size))
        iter_flag = 0
        if self.MI:
            grad_pre = 0
        
        for itr in range(self.steps):
            self.activations = []
            
            # noise for perturbation
            noise = torch.empty_like(adv_images).uniform_(-self.beta, self.beta).cuda()
            noise = F.conv2d(noise, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)

            # proxy target images
            target_images_num = 50  # num of target images for each class
            target_images = torch.stack([self.target_dataset[label*50 + (itr%target_images_num)][0] for label in target_labels]).cuda()

            accom_inputs = torch.cat([adv_images+delta, noise + delta, target_images], dim=0)
            if self.DI:
                logits = self.model(self._DI(accom_inputs))
            else:
                logits = self.model(accom_inputs)

            # KL loss
            kl_loss = 0
            kl_loss += self.kl(F.log_softmax(logits[:batch_size], dim=1), F.softmax(logits[-batch_size:], dim=1))
            kl_loss += self.kl(F.log_softmax(logits[-batch_size:], dim=1), F.softmax(logits[:batch_size], dim=1))
            kl_loss += self.kl(F.log_softmax(logits[:batch_size], dim=1), F.softmax(logits[batch_size:batch_size*2], dim=1))
            kl_loss += self.kl(F.log_softmax(logits[batch_size:batch_size*2], dim=1), F.softmax(logits[:batch_size], dim=1))

            # cosine similarity loss
            fs_loss_pert = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][batch_size:batch_size*2].view(batch_size, -1))
            fs_loss_pert = torch.mean(fs_loss_pert)
            fs_loss_target = torch.nn.functional.cosine_similarity(self.activations[0][:batch_size].view(batch_size, -1), self.activations[0][-batch_size:].view(batch_size, -1))
            fs_loss_target = torch.mean(fs_loss_target)

            loss = kl_loss * 5 + self.coef * used_coef * fs_loss_pert + self.coef * used_coef * fs_loss_target
            loss.backward()

            grad_c = delta.grad.clone()
            # grad_norm = torch.norm(grad_c.view(batch_size, -1), dim=1).cpu().numpy()
            # norm_matrix[itr] = grad_norm

            # 进行卷积操作
            if self.TI:
                grad_c = F.conv2d(grad_c, self.gaussian_kernel, bias=None, stride=1, padding=(2,2), groups=3)
            else:
                pass
            if self.MI:
                grad_a = grad_c / torch.mean(torch.abs(grad_c), (1, 2, 3), keepdim=True) + 1 * grad_pre
                grad_pre = grad_a
            else:
                grad_a = grad_c.clone()

            delta.grad.zero_()
            delta.data = delta.data + used_coef * self.alpha * torch.sign(grad_a)
            delta.data = delta.data.clamp(-self.epsilon, self.epsilon)
            delta.data = ((adv_images + delta.data).clamp(0,1)) - adv_images
            if itr+1 in self.eval_steps:
                for m_id, model in enumerate(self.eval_models):
                    with torch.no_grad():
                        this_logit = model(adv_images+delta)
                    if self.target:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) == used_label).cpu().item()
                    else:
                        success_nums = torch.sum(torch.argmax(this_logit, dim=1) != used_label).cpu().item()
                    result_matrix[m_id, iter_flag] = success_nums
                iter_flag += 1

                if self.save_perts:
                    tmp_pert = delta.detach().clone().cpu().numpy()
                    np.save(os.path.join(OPT_PATH, 'pert-{}-itr_{}'.format(self.model_name, itr + 1)), tmp_pert)

        return result_matrix, delta.data, norm_matrix