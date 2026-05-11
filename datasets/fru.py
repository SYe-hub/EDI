import os

import pandas as pd
from torchvision.datasets import VisionDataset
from torchvision.datasets.folder import default_loader
from torchvision.datasets.utils import download_file_from_google_drive


class Fru(VisionDataset):
    """

        Args:
            root (string): Root directory of the dataset.
            train (bool, optional): If True, creates dataset from training set, otherwise
               creates from test set.
            transform (callable, optional): A function/transform that  takes in an PIL image
               and returns a transformed version. E.g, ``transforms.RandomCrop``
            target_transform (callable, optional): A function/transform that takes in the
               target and transforms it.
            download (bool, optional): If true, downloads the dataset from the internet and
               puts it in root directory. If dataset is already downloaded, it is not
               downloaded again.
    """
    base_folder = 'fru92_images'
    url = ''
    file_id = ''
    filename = ''
    tgz_md5 = ''

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        super(Fru, self).__init__(root, transform=transform, target_transform=target_transform)
        self.loader = default_loader
        self.train = train
        if download:
            self._download()

        # if not self._check_integrity():
        #     raise RuntimeError('Dataset not found or corrupted. You can use download=True to download it')

    # def _load_metadata(self):
        images_test = pd.read_csv(os.path.join(self.root, 'fru92_lists', 'fru_test.txt'), sep=' ',
                                  names=['filepath', 'target'])
        images_train = pd.read_csv(os.path.join(self.root, 'fru92_lists', 'fru_train.txt'), sep=' ',
                                   names=['filepath', 'target'])
        images_val = pd.read_csv(os.path.join(self.root, 'fru92_lists', 'fru_val.txt'), sep=' ',
                                 names=['filepath', 'target'])
        # image_class_labels = pd.read_csv(os.path.join(self.root, 'Veg200', 'veg200_lists', 'veg_subclasses.txt'),
        #                                  sep=' ', names=['img_id', 'target'])
        # train_test_split = pd.read_csv(os.path.join(self.root, 'Veg200', 'train_test_split.txt'),
        #                                sep=' ', names=['img_id', 'is_training_img'])

        # data = images.merge(image_class_labels, on='img_id')
        # self.data = data.merge(train_test_split, on='img_id')

        class_names = pd.read_csv(os.path.join(self.root, 'fru92_lists', 'fru_subclasses.txt'),
                                  sep=' ', names=['class_name'], usecols=[1])
        self.class_names = class_names['class_name'].to_list()
        if self.train:
            self.data = images_train
        else:
            self.data = images_test

    # def _check_integrity(self):
    #     try:
    #         self._load_metadata()
    #     except Exception:
    #         return False

    #     for index, row in self.data.iterrows():
    #         filepath = os.path.join(self.root, self.base_folder, row.filepath)
    #         if not os.path.isfile(filepath):
    #             print(filepath)
    #             return False
    #     return True

    def _download(self):
        import tarfile

        if self._check_integrity():
            print('Files already downloaded and verified')
            return

        download_file_from_google_drive(self.file_id, self.root, self.filename, self.tgz_md5)

        with tarfile.open(os.path.join(self.root, self.filename), "r:gz") as tar:
            tar.extractall(path=self.root)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data.iloc[idx]
        path = os.path.join(self.root, self.base_folder, sample.filepath)
        target = sample.target  # Targets start at 1 by default, so shift to 0
        img = self.loader(path)

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target
