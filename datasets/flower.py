import torch
from PIL import Image
import os
import logging
import scipy.io as sio
from torch.utils.data.sampler import WeightedRandomSampler


def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


class Flower(torch.utils.data.Dataset):

    def __init__(self, root, transform=None, target_transform=None, train=False, loader=pil_loader):
        img_folder = os.path.join(root, "jpg")
        img_labels = sio.loadmat(os.path.join(root, 'imagelabels.mat'))['labels'][0] - 1
        splits = sio.loadmat(os.path.join(root, 'setid.mat'))
        train_idx = list(splits['trnid'][0]) + list(splits['valid'][0])
        test_idx = list(splits['tstid'][0])
        self.root = img_folder
        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader
        self.num_classes = 102
        if train:
            self.imgs = ['image_{}.jpg'.format(str(i).zfill(5)) for i in train_idx]
            self.label = torch.tensor([int(img_labels[i - 1]) for i in train_idx])
        else:
            self.imgs = ['image_{}.jpg'.format(str(i).zfill(5)) for i in test_idx]
            self.label = torch.tensor([int(img_labels[i - 1]) for i in test_idx])
        logging.info('===> num of data:{}'.format(len(self.imgs)))

    def __getitem__(self, index):
        img_path = self.imgs[index]
        img = self.loader(os.path.join(self.root, img_path))
        img = self.transform(img)
        target = self.label[index]
        return img, target, img_path

    def __len__(self):
        return len(self.imgs)
