import logging

import torch
import torch.utils.data as data
from torchvision.datasets.folder import default_loader
import os
import numpy as np
import pandas as pd


def make_dataset(dir, image_ids, targets):
    assert (len(image_ids) == len(targets))
    images = []
    dir = os.path.expanduser(dir)
    for i in range(len(image_ids)):
        item = (os.path.join(dir, 'data', 'images', '%s.jpg' % image_ids[i]), targets[i])
        images.append(item)
    return images


def find_classes(classes_file):
    image_ids = []
    targets = []
    f = open(classes_file, 'r')
    for line in f:
        split_line = line.split(' ')
        image_ids.append(split_line[0])
        targets.append(' '.join(split_line[1:]))
    f.close()

    classes = np.unique(targets)
    class_to_idx = {classes[i]: i for i in range(len(classes))}
    targets = [class_to_idx[c] for c in targets]

    return image_ids, targets, classes, class_to_idx


class Aircraft(data.Dataset):
    url = 'http://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz'
    class_types = ('variant', 'family', 'manufacturer')
    splits = ('train', 'val', 'trainval', 'test')

    def __init__(self, root='data/aircraft', transform=None,
                 target_transform=None, train=True, loader=default_loader):
        self.root = os.path.expanduser(root)
        self.class_type = 'variant'
        self.split = 'trainval' if train else 'test'
        self.classes_file = os.path.join(self.root, 'data',
                                         'images_%s_%s.txt' % (self.class_type, self.split))

        (image_ids, targets, classes, class_to_idx) = find_classes(self.classes_file)
        samples = make_dataset(self.root, image_ids, targets)

        paths = []
        labels = []
        for sample in samples:
            path, label = sample
            paths.append(path)
            labels.append(label)

        datadict = {'path': paths, 'label': labels}
        data = pd.DataFrame(datadict)
        imgs = data.reset_index(drop=True)

        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader

        self.imgs = imgs
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.num_classes = 100
        self.label = torch.tensor([self.imgs.iloc[i]['label'] for i in range(len(self.imgs))])
        logging.info('===> num of data:{}'.format(len(imgs)))

    def __getitem__(self, index):
        item = self.imgs.iloc[index]
        path = item['path']
        target = item['label']
        img = self.loader(path)
        img = self.transform(img)
        return img, target, path

    def __len__(self):
        return len(self.imgs)

    def __repr__(self):
        fmt_str = 'Dataset ' + self.__class__.__name__ + '\n'
        fmt_str += '    Number of datapoints: {}\n'.format(self.__len__())
        fmt_str += '    Root Location: {}\n'.format(self.root)
        tmp = '    Transforms (if any): '
        fmt_str += '{0}{1}\n'.format(tmp, self.transform.__repr__().replace('\n', '\n' + ' ' * len(tmp)))
        tmp = '    Target Transforms (if any): '
        fmt_str += '{0}{1}'.format(tmp, self.target_transform.__repr__().replace('\n', '\n' + ' ' * len(tmp)))
        return fmt_str

    def _check_exists(self):
        return os.path.exists(os.path.join(self.root, 'data', 'images')) and \
               os.path.exists(self.classes_file)
