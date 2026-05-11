import torch
import logging
from PIL import Image
import os
import pandas as pd
from torch.utils.data.sampler import WeightedRandomSampler
from scipy.io import loadmat


def pil_loader(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


def get_mat_frame(path, img_folder):
    results = {}
    tmp_mat = loadmat(path)
    anno = tmp_mat['annotations'][0]
    results['path'] = [os.path.join(img_folder, anno[i][-1][0]) for i in range(anno.shape[0])]
    results['label'] = [anno[i][-2][0, 0] for i in range(anno.shape[0])]
    return results


class Car(torch.utils.data.Dataset):

    def __init__(self, root='Stanford_Cars', transform=None, target_transform=None, train=False, loader=pil_loader):
        img_folder = root
        
        #load cars_annos.mat
        tmp_mat = loadmat(os.path.join(root, 'cars_annos.mat'))
        classnames = tmp_mat['class_names'][0]
        annotations = tmp_mat['annotations'][0]
        results = {}
        results['path'] = [os.path.join(img_folder, annotations[i][0][0]) for i in range(annotations.shape[0])]
        results['label'] = [annotations[i][-2][0, 0] for i in range(annotations.shape[0])]
        results['train_flag'] = [annotations[i][-1][0, 0] for i in range(annotations.shape[0])]
        
        data = pd.DataFrame(results)

        data = data[data['train_flag'] == train]
        data['label'] = data['label'] - 1

        imgs = data.reset_index(drop=True)

        if len(imgs) == 0:
            raise (RuntimeError("no csv file"))
        self.root = img_folder
        self.imgs = imgs
        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader
        self.train = train
        self.num_classes = 196
        self.label = torch.tensor([self.imgs.iloc[i]['label'] for i in range(len(self.imgs))])
        logging.info('===> num of data:{}'.format(len(imgs)))

    def __getitem__(self, index):
        item = self.imgs.iloc[index]
        file_path = item['path']
        target = int(item['label'])

        img = self.loader(os.path.join(self.root, file_path))
        img = self.transform(img)

        return img, target, file_path

    def __len__(self):
        return len(self.imgs)
