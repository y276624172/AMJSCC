"""Datasets for AMJSCC. Cityscapes is loaded with torchvision.datasets.ImageFolder."""
import os
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class VOCDataset(Dataset):
    """PASCAL VOC multi-label images (used for training and evaluation)."""

    CLASSES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
               'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
               'train', 'tvmonitor']
    CLASSED2NUM = dict(zip(CLASSES, range(len(CLASSES))))

    def __init__(self, root_dir, year='2012', image_set='train', transforms=None):
        super(VOCDataset, self).__init__()
        self.root_dir = root_dir
        self.year = year
        self.image_set = image_set
        self.transforms = transforms

        voc_dir = f'VOC{year}'
        self.img_dir = os.path.join(root_dir, voc_dir, 'JPEGImages')
        self.anno_dir = os.path.join(root_dir, voc_dir, 'Annotations')
        split_txt = os.path.join(root_dir, voc_dir, 'ImageSets', 'Main', f'{image_set}.txt')

        with open(split_txt, 'r') as f:
            self.file_names = f.read().strip().split()

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        file_name = self.file_names[idx]
        img_path = os.path.join(self.img_dir, f'{file_name}.jpg')
        image = Image.open(img_path).convert('RGB')

        anno_path = os.path.join(self.anno_dir, f'{file_name}.xml')
        target = self.parse_annotation(anno_path)

        if self.transforms:
            image = self.transforms(image)
        return image, target

    def parse_annotation(self, anno_path):
        tree = ET.parse(anno_path)
        root = tree.getroot()

        multi_cls_label = np.zeros(len(self.CLASSES), np.float32)
        for obj in root.iter('object'):
            cls_name = obj.find('name').text.lower().strip()
            if cls_name in self.CLASSES:
                multi_cls_label[self.CLASSED2NUM[cls_name]] = 1.0
        return multi_cls_label
