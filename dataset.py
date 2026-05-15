import os
import torch
from utils import NIPS_DATA, IMAGENET_DATA, load_ground_truth
import torchvision.transforms as transforms
from PIL import Image
import glob


class NIPSDataset(torch.utils.data.Dataset):
    def __init__(self, data_path=NIPS_DATA, part=1, part_index=1):
        image_id_list, self.label_ori_list, self.label_tar_list = load_ground_truth()
        self.image_paths = []
        for image_id in image_id_list:
            path = os.path.join(data_path, 'images', '{}.png'.format(image_id))
            self.image_paths.append(path)
        if part == 1:
            pass
        # 若part不为1，则将数据集分为part部分，选取第part_index个部分作为数据集
        else:
            length = len(self.image_paths)
            part_len = int(length / part)
            self.image_paths = self.image_paths[(part_index-1)*part_len:part_index*part_len]

        self.transforms = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path)
        image = self.transforms(image)
        return image, self.label_ori_list[idx], self.label_tar_list[idx]

class ImageNetFolder(torch.utils.data.Dataset):
    def __init__(self, data_path=IMAGENET_DATA):
        super(ImageNetFolder, self).__init__
        self.data_path = data_path
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ])

        sub_dir = os.listdir(data_path)
        sub_dir.sort()
        self.imgs = []
        for sdir in sub_dir:
            d_dir = os.path.join(data_path, sdir)
            img = glob.glob(d_dir + "/*")
            img.sort()
            img = [(i, int(sdir)) for i in img]
            self.imgs.extend(img)

    def __getitem__(self,idx):
        img_path = self.imgs[idx][0]
        label = self.imgs[idx][1]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        return image, label

    def __len__(self):
        return len(self.imgs)
    
class NIPSDataset_with_name(torch.utils.data.Dataset):
    def __init__(self, data_path=NIPS_DATA, part=1, part_index=1):
        self.image_id_list, self.label_ori_list, self.label_tar_list = load_ground_truth()
        self.image_paths = []
        for image_id in self.image_id_list:
            path = os.path.join(data_path, 'images', '{}.png'.format(image_id))
            self.image_paths.append(path)
        if part == 1:
            pass
        # 若part不为1，则将数据集分为part部分，选取第part_index个部分作为数据集
        else:
            length = len(self.image_paths)
            part_len = int(length / part)
            self.image_paths = self.image_paths[(part_index-1)*part_len:part_index*part_len]

        self.transforms = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path)
        image = self.transforms(image)
        return image, self.image_id_list[idx], self.label_ori_list[idx], self.label_tar_list[idx]
    
class NIPSDataset_with_focus(torch.utils.data.Dataset):
    def __init__(self, data_path=NIPS_DATA, model_name='densenet121', part=1, part_index=1):
        image_id_list, self.label_ori_list, self.label_tar_list = load_ground_truth()
        self.image_paths = []
        self.focus_paths = []
        for image_id in image_id_list:
            self.image_paths.append(os.path.join(data_path, 'images', '{}.png'.format(image_id)))
            self.focus_paths.append(os.path.join(data_path, f'images-focus-{model_name}-check-label', f'{image_id}.png'))
        if part == 1:
            pass
        # 若part不为1，则将数据集分为part部分，选取第part_index个部分作为数据集
        else:
            length = len(self.image_paths)
            part_len = int(length / part)
            self.image_paths = self.image_paths[(part_index-1)*part_len:part_index*part_len]

        self.transforms = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx])
        image = self.transforms(image)
        focus_image = Image.open(self.focus_paths[idx])
        focus_image = self.transforms(focus_image)
        return image, focus_image, self.label_ori_list[idx], self.label_tar_list[idx]