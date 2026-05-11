import logging
import random
from typing import Optional, Sized
from torch.utils.data import Sampler, DataLoader, Dataset
import torchvision.transforms as transforms
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import numpy as np
import os

import PIL.Image as Image

from datasets import aircraft, car, cub, inat, flower, nabirds
from utils_new.autoaugment import AutoAugImageNetPolicy

resize_dict = {'224': 256, '448': 512, '112': 128, '304': 400}  # aircraft/car 512, cub 600

root_dir = 'data/Datasets'

data_dir_dict = {
    'aircraft': root_dir + '/Aircraft_dataset/fgvc-aircraft-2013b/',
    'car': root_dir + '/Stanford_Car_New/',
    'cub': root_dir + '/CUB_200_2011/',
    'inat': root_dir + '/INat2017/',
    'flower': root_dir + '/flower102/',
    'bird': root_dir + '/nabirds/',
}

num_class_dict = {
    'aircraft': 100,
    'car': 196,
    'cub': 200,
    'inat': 5089,
    'flower': 102,
    'bird': 555,

    'dog': 120,
    'compcar': 431,
    'pet': 37,
}


def get_dataloader(conf):
    crop_size = 448
    if conf.dataset == 'inat':
        crop_size = 304
    resize = resize_dict[str(crop_size)]
    if conf.dataset == 'cub' or conf.dataset == 'food' or conf.dataset == 'flower':
        resize = 600

    resize = (resize, resize)
    crop_size = (crop_size, crop_size)

    logging.info('crop_size={}, resize={}'.format(crop_size, resize))
    data_dir = data_dir_dict[str(conf.dataset)]
    # data_dir = "datasets/CUB_paint"
    # data_dir = "datasets/CUB"
    num_class = num_class_dict[str(conf.dataset)]
    conf.num_class = num_class  # explicit number of class

    transform_train = transforms.Compose([
        transforms.Resize(resize),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    ])

    if conf.dataset == 'inat':
        logging.info('====> use auto aug ')
        transform_train = transforms.Compose([
            transforms.Resize(resize),
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
            AutoAugImageNetPolicy(),  # inat add
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        ])

    transform_test = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    ])

    if conf.dataset == 'aircraft':
        logging.info('=================> using dataset=aircraft')
        ds_train = aircraft.Aircraft(data_dir, train=True, transform=transform_train)
        ds_test = aircraft.Aircraft(data_dir, train=False, transform=transform_test)
    elif conf.dataset == 'car':
        logging.info('=================> using dataset=car')
        ds_train = car.Car(data_dir, train=True, transform=transform_train)
        ds_test = car.Car(data_dir, train=False, transform=transform_test)
    elif conf.dataset == 'cub':
        logging.info('=================> using dataset=cub')
        ds_train = cub.Cub(data_dir, train=True, transform=transform_train)
        ds_test = cub.Cub(data_dir, train=False, transform=transform_test)
    elif conf.dataset == 'inat':
        logging.info('=================> using dataset=inat')
        ds_train = inat.INat(data_dir, train=True, transform=transform_train)
        ds_test = inat.INat(data_dir, train=False, transform=transform_test)
    elif conf.dataset == 'food':
        logging.info('=================> using dataset=food')
        ds_train = food.Food101(data_dir, train=True, transform=transform_train)
        ds_test = food.Food101(data_dir, train=False, transform=transform_test)
    elif conf.dataset == 'flower':
        logging.info('=================> using dataset=flower')
        ds_train = flower.Flower(data_dir, train=True, transform=transform_train)
        ds_test = flower.Flower(data_dir, train=False, transform=transform_test)
    elif conf.dataset == 'bird':
        logging.info('=================> using dataset=bird')
        ds_train = nabirds.NABirds(data_dir, train=True, transform=transform_train)
        ds_test = nabirds.NABirds(data_dir, train=False, transform=transform_test)
    else:
        raise ValueError("No matching dataset ===> {}".format(conf.dataset))

    if conf.method == 'FENF':
        if conf.batch_size % conf.pairs != 0:
            raise ValueError("batch_size and pairs must match! batch={}, pairs={}".format(conf.batch_size, conf.pairs))
        logging.info('================> using PairsSampler, pairs={}'.format(conf.pairs))
        train_loader = DataLoader(ds_train, batch_size=conf.batch_size, num_workers=conf.workers,
                                  pin_memory=True, sampler=PairsSampler(ds_train, pairs=conf.pairs))
    else:
        logging.info('================> using defaultSampler, method={}'.format(conf.method))
        train_loader = DataLoader(ds_train, batch_size=conf.batch_size, num_workers=conf.workers,
                                  pin_memory=True, shuffle=True)
    val_loader = DataLoader(ds_test, batch_size=conf.batch_size, shuffle=False, num_workers=conf.workers,
                            pin_memory=True)

    return train_loader, val_loader


class PairsSampler(Sampler):
    def __init__(self, data, pairs=2):
        self.label = data.label
        self.num_classes = data.num_classes
        self.pairs = pairs

    def __iter__(self):
        class_group = []
        for i in range(self.num_classes):
            class_group.append([])
        for i in range(len(self.label)):
            class_group[int(self.label[i])].append(i)
        for i in range(self.num_classes):
            random.shuffle(class_group[i])
        random.shuffle(class_group)
        tmp_list = []
        for i in range(len(class_group)):
            tmp_list.extend(class_group[i])
        item_list = []
        item = []
        for i in tmp_list:
            if len(item) == self.pairs:
                item_list.append(item)
                item = [i]
            else:
                item.append(i)
        item_list.append(item)
        random.shuffle(item_list)

        indices = []
        for i in range(len(item_list)):
            indices.extend(item_list[i])

        return iter(indices)

    def __len__(self):
        return len(self.label)

root_uniform_dir = 'data/DatasetsUniform'
data_uniform_dir_dict = {
    'compcar': root_uniform_dir + '/CompCar/',
    'car': root_uniform_dir + '/StanfordCar/',
    'cub': root_uniform_dir + '/CUB_200_2011/',
    'pet': root_uniform_dir + '/OxfordPets/',
    'dog': root_uniform_dir + '/StanfordDogs/',
    'bird': root_uniform_dir + '/nabirds/',
}

def convert_promot_with_dataset(promot, dataset = 'cub'):
    if dataset == 'cub':
        new_promt = promot.replace('_', ' ').replace('&', '/')
        return f'a {new_promt} bird in the middle'
    # elif dataset == 'StanfordDog':
    #     return f'a painting of a {promot} dog'
    elif dataset == 'car':
        newpromote = promot.split('.')[-1]#remove id
        promot_cur = newpromote.replace('_', ' ').replace('&', '/')#repcae _ with space
        
        car_year = promot_cur.split(' ')[-1]
        car_type = promot_cur[:promot_cur.rfind(' ')]
        return f'a {car_year} {car_type} car'
        #return f'a {car_year} {car_type} car in the middle'
    elif dataset == 'compcar':
        newpromote = promot.split('.')[-1]#[:promot.split('.')[-1].rfind(' ')]#remove id
        years = newpromote.split(',')[1 : ]
        prompt = newpromote.split(',')[0]
        np.random.shuffle(years)
        promot_cur = prompt.replace('_', ' ').replace('&', '/')#repcae _ with space
        if promot_cur[0:3] == 'BWM':
            promot_cur = promot_cur.replace('BWM', 'BMW')
        return f'a {promot_cur} car in the middle'
    elif dataset == 'dog':
        newpromote = promot.split('.')[-1]#remove id
        promot_cur = newpromote.replace('_', ' ').replace('&', '/')#repcae _ with space
        
        return f'a {promot_cur} dog'
    elif dataset == 'aircraft':
        newpromote = promot.split('.')[-1]#remove id
        promot_cur = newpromote.replace('_', ' ').replace('&', '/')#repcae _ with space
        
        return f'a {promot_cur} plane'
    elif dataset == 'nabirds':
        newpromote = promot.split('.')[-1]
        promot_cur = newpromote.replace('_', ' ').replace('&', '/')
        return f'a {promot_cur} bird in the middle'
    
    else:
        return promot
    
class UniformDataset(Dataset):
    def __init__(self, istrain=1, dataset_name='cub', dataset_dummy='close_set', dummy_percent=0, sample_num=1,seed = 0 ,\
                 cur_seed = 47, diffusion_path = None, diffusion_number = 0, transforms_data = None) -> None:
        super().__init__()
        self.istrain = istrain
        self.dataset_name = dataset_name
        if dataset_name not in data_uniform_dir_dict.keys():
            self.dataset_name = 'cub'
        if istrain > 0:
            train_or_test = 'train'
        elif istrain < 0:
            train_or_test = 'all'
        else:
            train_or_test = 'test'

        self.extra_datasets_name = [x for x in data_uniform_dir_dict.keys() if x != self.dataset_name]

        self.data_dir = data_uniform_dir_dict[self.dataset_name]

        self.dataset_dummy = dataset_dummy#close set or open set
        self.dummy_percent = dummy_percent
        self.sample_num = sample_num
        self.diffusion_path = diffusion_path
        self.diffusion_number = diffusion_number

        crop_size = 448
        if dataset_name == 'inat':
            crop_size = 304
        resize = resize_dict[str(crop_size)]
        if dataset_name == 'cub' or dataset_name == 'food' or dataset_name == 'flower':
            resize = 600

        resize = (resize, resize)
        crop_size = (crop_size, crop_size)

        logging.info('crop_size={}, resize={}'.format(crop_size, resize))
        
        self.transform_train = transforms.Compose([
            transforms.Resize(resize),
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        ])

        if dataset_name == 'inat':
            logging.info('====> use auto aug ')
            self.transform_train = transforms.Compose([
                transforms.Resize(resize),
                transforms.RandomCrop(crop_size),
                transforms.RandomHorizontalFlip(),
                AutoAugImageNetPolicy(),  # inat add
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
            ])

        self.transform_test = transforms.Compose([
            transforms.Resize(resize),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        ])

        if transforms_data != None:
            self.transform_train = transforms_data
            self.transform_test = transforms_data
            
    
        self.class2id, self.imagepath2id, self.label_lists= self.get_images_from_folder(self.dataset_name, os.path.join(self.data_dir, train_or_test))
        
        self.class_names_lists = []
        if len(self.label_lists) > 0:
            for label in self.label_lists:
                class_name = label[4:]
                self.class_names_lists.append(convert_promot_with_dataset(class_name, self.dataset_name))
        self.class2id_diffusion, self.imagepath2id_diffusion = self.get_images_from_folder(self.dataset_name, self.diffusion_path, num_class_dict[self.dataset_name])
        if self.diffusion_number > 0:
            self.dummy_label = len(self.class2id) + 1 #开集标签是训练数据的最后一个，训练数据从0开始
        else:
            self.dummy_label = len(self.class2id)#开集标签是训练数据的最后一个，训练数据从0开始

        self.class2id_extras = {}
        if dataset_dummy == 'close_set':
            pass
        else:
            class_num = num_class_dict[self.dataset_name]#原始数据类别数
            class_dummy_num = int(class_num * dummy_percent)#开集类别数
            class_dummy_num_per_dataset = int(class_dummy_num // len(self.extra_datasets_name))

            np.random.seed(9)
            random.seed(9)
            
            self.imagepath2id = {}
            self.class2id = {}
            for extra_dataset_name in self.extra_datasets_name:
                class2id_extra, imagepath2id_extra, _ = self.get_images_from_folder(extra_dataset_name, os.path.join(data_uniform_dir_dict[extra_dataset_name], train_or_test))
                if len(class2id_extra) < class_dummy_num_per_dataset:
                    class_dummy_num_per_dataset = len(class2id_extra)
                if class_dummy_num_per_dataset <= 0:
                    continue
                labels_list = list(class2id_extra.keys())

                np.random.seed(cur_seed)
                random.seed(cur_seed)

                random.shuffle(labels_list)#随机标签
                labels_choose = labels_list[:class_dummy_num_per_dataset]
                
                self.class2id_extras[extra_dataset_name] = {x:class2id_extra[x] for x in labels_choose}
                
                labels_choose.sort()
                
                
                for label in labels_choose:
                    if self.dummy_label not in self.class2id.keys():
                        self.class2id[self.dummy_label] = []
                    self.class2id[self.dummy_label].extend(self.class2id_extras[extra_dataset_name][label])#add dummy data to train data
                    self.imagepath2id.update({x:self.dummy_label for x in self.class2id_extras[extra_dataset_name][label]})
            
            np.random.seed(seed)
            random.seed(seed)


    def get_images_from_folder(self, dataset_name, folder_name, image_id=None):
        image_list = []
        if folder_name == None or os.path.exists(folder_name) == False:
            return {}, {}
        
        for root, dirs, files in os.walk(os.path.join(folder_name)):
            for file in files:
                if file.endswith('.jpg') or file.endswith('.png') or file.endswith('.jpeg') or file.endswith('.bmp'):
                    image_list.append(os.path.join(root, file))
        class2id = {}
        imagepath2id = {}
        label_lists = []
        for image_path in image_list:
            class_name = image_path.split('/')[-2] if  self.dataset_name != 'CDLT' else image_path.split('/')[4]
            if self.dataset_name == 'CDLT':
                label = int(class_name.split('_')[0])
            else:
                label = int(class_name.split('.')[0])
            if class_name not in label_lists:
                label_lists.append(class_name)
            if dataset_name == 'cub' or dataset_name == 'CDLT':
                label = label - 1
            if image_id != None:
                label = num_class_dict[dataset_name]
            if label not in class2id.keys():
                class2id[label] = [image_path]
            else:
                class2id[label].append(image_path)
            imagepath2id[image_path] = label

            # imagepath2id[image_path] = class2id[class_name]
        label_lists.sort()
        return class2id, imagepath2id, label_lists

    def __len__(self):
        return len(self.imagepath2id)

    def __getitem__(self, index):
        if index < len(self.imagepath2id):
            image_path = list(self.imagepath2id.keys())[index]
            label = self.imagepath2id[image_path]
        else:
            image_path = list(self.imagepath2id_diffusion.keys())[index - len(self.imagepath2id)]
            label = self.imagepath2id_diffusion[image_path]
        
        image = Image.open(image_path).convert('RGB')

        if self.istrain:
            image = self.transform_train(image)
        else:
            image = self.transform_test(image)
        return image, label, image_path
    
    def get_class_num(self):
        return len(self.class2id)