import json
import logging
import os
import json
import random
from dataclasses import dataclass
from multiprocessing import Value
from typing import List
import numpy as np
from training.misc import get_tokenizer
from training.utils import mask2box
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
from open_clip.transform import FixedSizeCrop, _convert_to_rgb, det_image_transform, get_scale
from pycocotools.coco import COCO
from training.coco_api import COCOPanoptic
try:
    from panopticapi import utils
except:
    utils = None
from torchvision.transforms import Normalize
from torchvision.transforms import Normalize, Compose, RandomResizedCrop, InterpolationMode, ToTensor, Resize, \
    CenterCrop
# import mmcv
import io
# from mmengine.fileio import get
try:
    from petrel_client.client import Client
except:
    Client = None
from open_clip.transform import ResizeLongest



class ProposalDistillDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root,
                 crop_size=224,
                 tokenizer=None, args=None):
        logging.debug(f'Loading coco style data from {input_filename}.')
        self.coco = COCO(input_filename)
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.tokenize = tokenizer
        self.image_root = image_root
        self.image_ids = list(self.coco.imgs.keys())
        self.max_anns = 20
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.args = args
        self.min_size = args.min_size
        self.max_size = args.max_size
        self.ceph_root = args.train_ceph_root
        self.use_ceph = (self.ceph_root != "")
        self.FILE_CLIENT = None
        L = args.det_image_size//args.downsample_factor
        if args.use_vfm == "dino-B-8":  # patch 8
            proxy_resolution = L * 8 
        elif args.use_vfm in ["dinov2-L","dinov2-B"]: # patch 14
            proxy_resolution = L* 14
        elif args.use_vfm in ["sam-B","sam-L","dino-B-16"]: # patch 16
            proxy_resolution = L* 16
        else:
            raise NotImplementedError(f"Proxy type '{args.use_vfm}' is not implemented.")
        self.proxy_transform = det_image_transform(
                proxy_resolution,
                is_train=False,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None

        return image

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.imgs[image_id]
        if 'file_name' in image_info:
            image_name = image_info['file_name']
        else:
            assert 'coco_url' in image_info
            coco_url = image_info['coco_url'].split('/')
            image_name = os.path.join(coco_url[-2], coco_url[-1])

        old_image = self.read_image(image_name)
        proxy_image=self.proxy_transform(old_image)
        if old_image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        img_w, img_h = old_image.width, old_image.height
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)
        anns = self.coco.imgToAnns[image_id]
        boxes_template = torch.zeros(self.max_anns, 4 + 1)    # xyxy s
        texts=[]
        image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        indices = list(range(len(anns)))
        random.shuffle(indices)
        num_valid_boxes = 0
        for i, ann_id in enumerate(indices[:self.max_anns]):
            ann = anns[ann_id]
            x, y, w, h = ann['bbox']
            if w*h < (self.min_size ** 2) or w*h > (self.max_size ** 2):
                continue
            num_valid_boxes += 1
            cx, cy = x + w*0.5, y + h*0.5
            x0, y0, x1, y1 = \
                max(cx - w*0.75, 0), max(cy - h*0.75, 0), min(cx + w*0.75, img_w), min(cy + h*0.75, img_h)
            image_crops[i] = self.transforms[1](old_image.crop((x0, y0, x1, y1)))   # image crops
            box_info = torch.tensor([x, y, x + w, y + h, 1.0])    # x, y, x + w, y + h
            boxes_template[i] = box_info

        if num_valid_boxes == 0:
            boxes_template[0] = torch.tensor([0, 0, img_w / 4, img_h / 4, 1.0])    # avoid empty
            image_crops[0] = self.transforms[1](old_image.crop((0, 0, img_w // 4, img_h // 4)))

        _, h, w = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w
        boxes_template[:, [1, 3]] /= h
        return new_image, boxes_template, image_crops,proxy_image
    

class GridDistillDataset(Dataset):
    def __init__(self,
                 input_filename,
                 transforms,
                 image_root,
                 max_split=16,
                 crop_size=224,
                 pre_transforms=False,
                 ceph_root="",
                 args=None):
        if os.path.basename(input_filename) in ['lvis_v1_train.json', 'instances_train2017.json']:
            # coco style distillation
            logging.debug(f'Loading coco style data from {input_filename}.')
            self.coco = COCO(input_filename)
            logging.debug('Done loading data.')
            image_ids = list(self.coco.imgs.keys())
            self.style="coco"
        elif os.path.basename(input_filename) in ['chat.json','mixed_data.json','llava_v1_5_mix624k.json']:
            # llava style distillation
            with open(input_filename, 'r') as file:
                data = json.load(file)
            image_ids = [item["image"] for item in data]
            self.style="llava"
        else:
            raise ValueError(f"Unsupported file format or style for {input_filename}.")
        self._init_choices(max_split)
        self.transforms = transforms
        self.image_root = image_root
        self.args = args
        train_ratio = args.train_ratio
        if train_ratio < 1.0:
            num_images = int(len(image_ids) * train_ratio)
            random.shuffle(image_ids)
            image_ids = image_ids[:num_images]
        self.image_ids = image_ids
        self.max_anns = args.max_boxes
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self._init_boxes()
        self.ceph_root = ceph_root
        self.use_ceph = (ceph_root != "")
        self.FILE_CLIENT = None
        L = args.det_image_size//args.downsample_factor
        if args.use_vfm:
            if args.use_vfm == "dino-B-8":  # patch 8
                proxy_resolution = L * 8 
            elif args.use_vfm in ["dinov2-L","dinov2-B"]: # patch 14
                proxy_resolution = L* 14
            elif args.use_vfm in ["sam-B","sam-L","dino-B-16"]: # patch 16
                proxy_resolution = L* 16
            else:
                raise NotImplementedError(f"Proxy type '{args.use_vfm}' is not implemented.")
            self.proxy_transform = det_image_transform(
                    proxy_resolution,
                    is_train=False,
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
        else:
            self.proxy_transform=None

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None

        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None
        return image

    def _init_choices(self, M=16):
        choices = []
        for m in range(1, M+1):
            for n in range((m + 1)//2, min(m*2 + 1, M+1)):
                choices.append((m, n))
        self.choices = choices

    def __len__(self):
        return len(self.image_ids)

    def _init_boxes(self, ):
        box_templates = {}
        for choice in self.choices:
            M, N = choice
            grid_x, grid_y = torch.meshgrid(torch.linspace(0, 1, N + 1), torch.linspace(0, 1, M + 1),
                                            indexing='xy')
            x0y0s = torch.stack([grid_x[:M, :N], grid_y[:M, :N]], dim=-1)
            x1y1s = torch.stack([grid_x[1:, 1:], grid_y[1:, 1:]], dim=-1)
            pseudo_boxes = torch.cat([x0y0s, x1y1s],dim=-1).view(-1, 4)

            assert pseudo_boxes.shape[0] == M*N
            box_templates[choice] = pseudo_boxes

        self.box_templates = box_templates

    def _obtain_image_crops(self, image, choice):
        image_crops = []
        img_w, img_h = image.size
        normed_boxes = self.box_templates[choice]
        indices = list(range(len(normed_boxes)))
        random.shuffle(indices)
        indices = indices[:self.max_anns]
        boxes = normed_boxes * torch.tensor([img_w, img_h, img_w, img_h])
        for idx in indices:
            box = boxes[idx]
            x0, y0, x1, y1 = box.tolist()    # todo expand
            if self.args.crop_scale > 1.0:
                box_w, box_h = x1 - x0, y1 - y0
                cx, cy = (x1 + x0)/2, (y1 + y0)/2
                delta_factor = 0.5 * self.args.crop_scale
                x0, y0, x1, y1 = max(cx - box_w * delta_factor, 0), max(cy - box_h * delta_factor, 0), \
                    min(cx + box_w * delta_factor, img_w), min(cy + box_h * delta_factor, img_h)
            vanilla_view=self.transforms[1](image.crop((x0, y0, x1, y1)))
            image_crops.append(vanilla_view)
        return torch.stack(image_crops), boxes[indices]
    
    def _load_target(self, id: int):
        return self.coco.loadAnns(self.coco.getAnnIds(id))
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        if self.style=="coco":
            image_info = self.coco.imgs[image_id]
            if 'file_name' in image_info:
                image_name = image_info['file_name']
            else:
                assert 'coco_url' in image_info
                coco_url = image_info['coco_url'].split('/')
                image_name = os.path.join(coco_url[-2], coco_url[-1])
        else:
            image_name=image_id
        old_image = self.read_image(image_name)
        if self.proxy_transform:
            proxy_image=self.proxy_transform(old_image)
        else:
            proxy_image = torch.empty(0)
        if old_image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)
        boxes_template = torch.zeros(self.max_anns, 4 + 1)   
        image_crops_template = torch.zeros(self.max_anns, 3, *self.crop_size)
        image_crops, boxes = self._obtain_image_crops(old_image,random.choice(self.choices))
        assert image_crops.shape[0] == boxes.shape[0]
        _, h, w = new_image.shape
        boxes[:, :4] *= scale
        boxes[:, [0, 2]] /= w
        boxes[:, [1, 3]] /= h
        boxes_template[:boxes.shape[0], :4] = boxes
        boxes_template[:boxes.shape[0], 4] = 1.0
        image_crops_template[:boxes.shape[0]] = image_crops
        if self.args.precompute_knn:
            return new_image, boxes_template, image_crops_template, proxy_image, image_id
        else:
            return new_image, boxes_template, image_crops_template, proxy_image
        

class COCOPanopticDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root, embed_path,
                 segm_root,
                 crop_size=224,
                 tokenizer=None,
                 downsample_factor=16,
                 min_size=8, 
                 max_size=1024,
                 args=None):
        logging.debug(f'Loading coco caption style data from {input_filename}.')
        self.coco = COCOPanoptic(input_filename)
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.tokenize = tokenizer
        self.image_root = image_root
        self.embeddings = np.load(embed_path)
        self.image_ids = list(self.coco.imgs.keys())
        num_annos = [len(anns) for anns in self.coco.imgToAnns.values()]
        self.max_anns = min(max(num_annos), 100)
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.min_size = 8  # fix for val
        self.max_size = 1024
        self.segm_root = segm_root
        self.downsample_factor = downsample_factor
        self.segm_transform = ResizeLongest(max_size=self.transforms[0].transforms[0].max_size // downsample_factor,
                                            fill=0)       # downsample to the output size of image encoder
        self.args=args
        cat_ids = sorted([cat['id'] for cat in self.coco.cats.values()])
        self.cat_id2label = {cat_id: label for label, cat_id in enumerate(cat_ids)}
        self.label2cat_id = {label: cat_id for cat_id, label in self.cat_id2label.items()}
    def __len__(self):
        return len(self.image_ids)

    @staticmethod
    def _load_segm(segm_path):
        segmentation = np.array(
            Image.open(segm_path),
            dtype=np.uint8
        )
        # img_bytes = get(segm_path)
        # pan_png = mmcv.imfrombytes(
        #     img_bytes, flag='color', channel_order='rgb').squeeze()
        segm_map = utils.rgb2id(segmentation)

        return segm_map

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.imgs[image_id]
        image_name = image_info['file_name']
        segm_file = image_info['segm_file']
        image_path = os.path.join(self.image_root, image_name)
        segm_path = os.path.join(self.segm_root, segm_file)
        segm_map = self._load_segm(segm_path)
        old_image = Image.open(image_path)
        img_w, img_h = old_image.width, old_image.height
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)
        anns = self.coco.imgToAnns[image_id]
        boxes_template = torch.zeros(self.max_anns, 4 + 2 + 1 + 1)    # xyxy c valid size, isthing
        image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        gt_masks = torch.zeros(self.max_anns, self.segm_transform.max_size,self.segm_transform.max_size)
        masked_image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        for i, ann in enumerate(anns):
            if i == self.max_anns:
                break
            cat_id = ann['category_id']
            is_thing = self.coco.cats[cat_id]['isthing']
            if is_thing > 0:
                x, y, w, h = ann['bbox']
                cx, cy = x + w*0.5, y + h*0.5
                x0, y0, x1, y1 = \
                    max(cx - w*0.75, 0), max(cy - h*0.75, 0), min(cx + w*0.75, img_w), min(cy + h*0.75, img_h)
            else:
                x0, y0, x1, y1 = mask2box(segm_map == ann['id'])
                x, y, w, h = x0, y0, x1 - x0, y1 - y0
            if w * h < (self.min_size ** 2) or w * h > (self.max_size ** 2):
                continue
            image_crops[i] = self.transforms[1](old_image.crop((x0, y0, x1, y1)))   # image crops
            # masked image crop
            np_old_image = np.asarray(old_image.copy())
            np_old_image.setflags(write=True)
            np_old_image[segm_map != ann['id']] = 114
            masked_old_image = Image.fromarray(np_old_image)
            masked_image_crops[i] = self.transforms[1](masked_old_image.crop((x0, y0, x1, y1)))   # image crops

            gt_mask = torch.from_numpy(segm_map == ann['id']).float()
            gt_mask = self.segm_transform(gt_mask[None]) > 0.0
            cls_label = self.cat_id2label[cat_id]
            box_info = torch.tensor([x, y, x + w, y + h, cls_label, 1.0, w * h, is_thing])    # x, y, x + w, y + h
            boxes_template[i] = box_info
            gt_masks[i] = gt_mask[0]
        _, h, w = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w
        boxes_template[:, [1, 3]] /= h
        return image_name, new_image, boxes_template, image_crops, gt_masks, masked_image_crops


class COCORegionCLIPDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root, args):
        logging.debug(f'Loading coco caption style data from {input_filename}.')
        self.coco = COCO(input_filename)
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.image_root = image_root
        image_ids = list(self.coco.imgToAnns.keys())    # only use images that have anns
        train_ratio = args.train_ratio
        if train_ratio < 1.0:
            num_images = int(len(image_ids) * train_ratio)
            random.shuffle(image_ids)
            image_ids = image_ids[:num_images]
        self.image_ids = image_ids

        num_annos = [len(anns) for anns in self.coco.imgToAnns.values()]
        self.max_anns = min(max(num_annos), 20)
        self.args = args
        self.ceph_root = args.train_ceph_root
        self.use_ceph = (self.ceph_root != "")
        self.FILE_CLIENT = None
        cat_ids = sorted([cat['id'] for cat in self.coco.cats.values()])

        self.cat_id2label = {cat_id: label for label, cat_id in enumerate(cat_ids)}

    def __len__(self):
        return len(self.image_ids)

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            img_bytes = self.FILE_CLIENT.get(image_path)
            buff = io.BytesIO(img_bytes)
            image = Image.open(buff)
        else:
            image_path = os.path.join(self.image_root, image_name)
            image = Image.open(image_path)
        return image

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.imgs[image_id]
        image_name = image_info['file_name']
        # image_path = os.path.join(self.image_root, image_name)
        # old_image = Image.open(image_path)
        old_image = self.read_image(image_name)
        new_image = self.transforms[0](old_image)

        scale = get_scale(old_image, new_image)
        anns = self.coco.imgToAnns[image_id]
        boxes_template = torch.zeros(self.max_anns, 4 + 2)    # xyxy cls valid

        for i, ann in enumerate(anns):
            if i == self.max_anns:
                break
            cat_id = ann['category_id']
            x, y, w, h = ann['bbox']
            cls_label = self.cat_id2label[cat_id]
            box_info = torch.tensor([x, y, x + w, y + h, cls_label, 1.0])    # x, y, x + w, y + h
            boxes_template[i] = box_info

        _, h, w = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w
        boxes_template[:, [1, 3]] /= h

        return new_image, boxes_template


class COCOCaptionDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root,
                 tokenizer=None, args=None):
        logging.debug(f'Loading coco caption style data from {input_filename}.')
        with open(input_filename, 'r') as f:
            self.images = json.load(f)['images']
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.tokenize = get_tokenizer(args.model)
        self.image_root = image_root
        self.ceph_root = args.train_ceph_root
        self.use_ceph = (self.ceph_root != "")
        self.FILE_CLIENT = None

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None

        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None

        return image

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_info = self.images[idx]
        text = random.choice(image_info['captions'])
        image_name = image_info['file_name']
        image = self.read_image(image_name)
        if image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        image = self.transforms(image)
        text = self.tokenize([text])[0]
        return image, text


class RSGridDistillDataset(Dataset):
    """
    用于图像蒸馏任务的数据集类，支持COCO和LLaVA两种数据格式
    该类将图像划分为网格，并生成对应的图像块用于模型训练
    """
    def __init__(self,
                 image_folder,            # 图像文件夹路径（替代input_filename和image_root）
                 transforms,              # 图像变换操作列表
                 max_split=16,            # 最大网格分割数
                 crop_size=224,           # 裁剪图像块的尺寸
                 pre_transforms=False,    # 是否预变换
                 ceph_root="",            # Ceph存储根路径
                 args=None):              # 额外参数对象
        """
        初始化数据集
        现在只需要提供图像文件夹路径，自动扫描文件夹中的所有图像文件
        """
        image_files = [
            f for f in os.listdir(image_folder)
            if os.path.isfile(os.path.join(image_folder, f)) and not f.startswith('.')
        ]
        
        if len(image_files) == 0:
            raise ValueError(f"在文件夹 {image_folder} 中未找到任何图像文件")
        
        logging.debug(f'从 {image_folder} 加载了 {len(image_files)} 张图像。')
        
        # 设置为通用风格，因为现在是纯图像文件夹
        self.style = "folder"
        self.image_root = image_folder  # 图像根目录就是提供的文件夹
        self.image_ids = image_files    # 图像ID列表
        
        # 初始化网格选择参数
        self._init_choices(max_split)
        self.transforms = transforms  # 图像变换操作
        self.args = args  # 额外参数
        train_ratio = args.train_ratio  # 训练数据比例
        if train_ratio < 1.0:
            # 如果训练比例小于1，则随机选择部分图像用于训练
            num_images = int(len(self.image_ids) * train_ratio)
            random.shuffle(self.image_ids)  # 随机打乱图像ID
            self.image_ids = self.image_ids[:num_images]  # 选择指定数量的图像
        
        self.max_anns = args.max_boxes  # 最大标注框数量
        
        # 设置裁剪尺寸
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]  # 如果是单个值则转换为列表
        self.crop_size = crop_size
        
        # 初始化框模板
        self._init_boxes()
        self.ceph_root = ceph_root  # Ceph存储路径
        self.use_ceph = (ceph_root != "")  # 是否使用Ceph存储
        self.FILE_CLIENT = None  # 文件客户端对象
        
        # 计算代理分辨率（用于特征提取）
        L = args.det_image_size // args.downsample_factor
        if args.use_vfm:  # 如果使用视觉特征映射
            if args.use_vfm == "dino-B-8":  # DINO-B-8模型（patch大小为8）
                proxy_resolution = L * 8 
            elif args.use_vfm in ["dinov3-L","dinov3-B"]:
                proxy_resolution = L * 16
            elif args.use_vfm in ["dinov2-L","dinov2-B"]:  # DINOv2模型（patch大小为14）
                proxy_resolution = L * 14
            elif args.use_vfm in ["sam-B","sam-L","dino-B-16"]:  # SAM或DINO-B-16模型（patch大小为16）
                proxy_resolution = L * 16
            else:
                raise NotImplementedError(f"不支持的代理类型: '{args.use_vfm}'。")
            # 创建代理图像变换
            if args.use_vfm in ["dinov3-L","dinov3-B"]:
                self.proxy_transform = det_image_transform(
                    proxy_resolution,  # 代理分辨率
                    is_train=False,    # 不是训练模式
                    mean=[0.430, 0.411, 0.296],  # SAT-493M均值
                    std=[0.213, 0.156, 0.143])    # SAT-493M标准差
            else:
                self.proxy_transform = det_image_transform(
                        proxy_resolution,  # 代理分辨率
                        is_train=False,    # 不是训练模式
                        mean=[0.485, 0.456, 0.406],  # ImageNet均值
                        std=[0.229, 0.224, 0.225])    # ImageNet标准差
        else:
            self.proxy_transform = None  # 不使用代理变换

    def read_image(self, image_name):
        """
        读取图像文件
        Args:
            image_name: 图像文件名
        Returns:
            PIL图像对象或None
        """
        if self.use_ceph:  # 如果使用Ceph存储
            image_path = os.path.join(self.ceph_root, image_name)  # 构建完整路径
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()  # 初始化文件客户端
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)  # 从Ceph获取图像字节
                buff = io.BytesIO(img_bytes)  # 创建字节流缓冲区
                image = Image.open(buff)  # 打开图像
            except:
                print(f"无法加载 {image_path}", flush=True)  # 打印错误信息
                return None
        else:  # 如果使用本地文件系统
            image_path = os.path.join(self.image_root, image_name)  # 构建本地路径
            try:
                image = Image.open(image_path)  # 打开图像
            except:
                print(f"无法加载 {image_path}", flush=True)  # 打印错误信息
                return None

        # 检查图像尺寸是否有效
        width, height = image.size
        if width < 10 or height < 10:
            print(f"无效图像，尺寸为 {image.size}", flush=True)
            return None
        return image  # 返回图像对象

    def _init_choices(self, M=16):
        """
        初始化网格选择组合
        Args:
            M: 最大网格数
        """
        choices = []
        # 生成网格分割组合 (m, n)，其中 m 是行数，n 是列数
        for m in range(1, M+1):
            for n in range((m + 1)//2, min(m*2 + 1, M+1)):
                choices.append((m, n))  # 添加网格组合
        self.choices = choices  # 存储网格选择

    def __len__(self):
        """
        返回数据集长度
        """
        return len(self.image_ids)  # 返回图像ID数量

    def _init_boxes(self):
        """
        初始化框模板，用于生成网格框
        """
        box_templates = {}  # 存储框模板的字典
        for choice in self.choices:  # 遍历每个网格选择
            M, N = choice  # 获取行数和列数
            # 创建网格坐标
            grid_x, grid_y = torch.meshgrid(torch.linspace(0, 1, N + 1), torch.linspace(0, 1, M + 1),
                                            indexing='xy')
            # 计算左上角坐标
            x0y0s = torch.stack([grid_x[:M, :N], grid_y[:M, :N]], dim=-1)
            # 计算右下角坐标
            x1y1s = torch.stack([grid_x[1:, 1:], grid_y[1:, 1:]], dim=-1)
            # 合并坐标生成伪框
            pseudo_boxes = torch.cat([x0y0s, x1y1s], dim=-1).view(-1, 4)

            assert pseudo_boxes.shape[0] == M*N  # 验证框数量
            box_templates[choice] = pseudo_boxes  # 存储框模板

        self.box_templates = box_templates  # 保存框模板

    def _obtain_image_crops(self, image, choice):
        """
        获取图像裁剪块
        Args:
            image: 原始图像
            choice: 网格选择 (M, N)
        Returns:
            image_crops: 图像裁剪块张量
            boxes: 对应的框坐标
        """
        image_crops = []  # 存储图像裁剪块
        img_w, img_h = image.size  # 获取图像尺寸
        normed_boxes = self.box_templates[choice]  # 获取标准化框
        indices = list(range(len(normed_boxes)))  # 创建索引列表
        random.shuffle(indices)  # 随机打乱索引
        indices = indices[:self.max_anns]  # 限制索引数量
        # 将标准化框转换为实际坐标
        boxes = normed_boxes * torch.tensor([img_w, img_h, img_w, img_h])
        
        for idx in indices:  # 遍历每个索引
            box = boxes[idx]  # 获取框坐标
            x0, y0, x1, y1 = box.tolist()  # 转换为列表
            
            # 如果裁剪比例大于1，则扩展裁剪区域
            if self.args.crop_scale > 1.0:
                box_w, box_h = x1 - x0, y1 - y0  # 计算框宽高
                cx, cy = (x1 + x0)/2, (y1 + y0)/2  # 计算中心点
                delta_factor = 0.5 * self.args.crop_scale  # 计算扩展因子
                # 扩展裁剪区域，确保不超出图像边界
                x0, y0, x1, y1 = max(cx - box_w * delta_factor, 0), max(cy - box_h * delta_factor, 0), \
                    min(cx + box_w * delta_factor, img_w), min(cy + box_h * delta_factor, img_h)
            
            # 对裁剪区域应用变换
            vanilla_view = self.transforms[1](image.crop((x0, y0, x1, y1)))
            image_crops.append(vanilla_view)  # 添加到列表
        
        return torch.stack(image_crops), boxes[indices]  # 返回裁剪块和对应框
    
    def _load_target(self, id: int):
        """
        加载目标标注（仅适用于COCO风格）
        Args:
            id: 图像ID
        Returns:
            标注列表
        """
        # 由于现在是纯图像文件夹模式，不支持标注加载
        return []  # 返回空列表
    
    def __getitem__(self, idx):
        """
        获取数据集中的一个样本
        Args:
            idx: 样本索引
        Returns:
            处理后的图像和相关信息
        """
        try:
            image_name = self.image_ids[idx]  # 获取图像名称
            
            # 读取原始图像
            old_image = self.read_image(image_name)
            
            # 如果需要代理图像，进行变换
            if self.proxy_transform:
                proxy_image = self.proxy_transform(old_image)
            else:
                proxy_image = torch.empty(0)  # 创建空张量
            
            # 如果图像读取失败，随机选择另一个样本
            if old_image is None:
                next_id = random.choice(range(self.__len__()))
                return self.__getitem__(next_id)
            
            # 对原始图像应用变换
            new_image = self.transforms[0](old_image)
            # 计算变换尺度
            scale = get_scale(old_image, new_image)
            
            # 初始化模板张量
            boxes_template = torch.zeros(self.max_anns, 4 + 1)  # 框模板，包含4个坐标和1个置信度
            image_crops_template = torch.zeros(self.max_anns, 3, *self.crop_size)  # 图像裁剪模板
            
            # 随机选择网格分割并获取图像裁剪和框
            image_crops, boxes = self._obtain_image_crops(old_image, random.choice(self.choices))
            
            # 验证裁剪块和框的数量一致
            assert image_crops.shape[0] == boxes.shape[0]
            
            # 获取变换后图像的高宽
            _, h, w = new_image.shape
            # 调整框坐标到变换后的图像尺寸
            boxes[:, :4] *= scale
            boxes[:, [0, 2]] /= w  # 归一化x坐标
            boxes[:, [1, 3]] /= h  # 归一化y坐标
            
            # 填充框模板
            boxes_template[:boxes.shape[0], :4] = boxes
            boxes_template[:boxes.shape[0], 4] = 1.0  # 设置置信度为1
            
            # 填充图像裁剪模板
            image_crops_template[:boxes.shape[0]] = image_crops
            
            # 根据参数决定返回内容
            if self.args.precompute_knn:
                return new_image, boxes_template, image_crops_template, proxy_image, image_name
            else:
                return new_image, boxes_template, image_crops_template, proxy_image
        except Exception as e:
            print(f"处理样本 {idx} ({self.image_ids[idx]}) 时出错: {str(e)}", flush=True)
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        

class RSProposalDistillDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root, crop_size, tokenizer=None, args=None):
        super().__init__()
        self.input_filename = input_filename
        self.transforms = transforms
        self.tokenize = tokenizer
        self.image_root = image_root
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.args = args
        self.max_anns = args.max_boxes
        self._init_choices(args.max_split)
        self._init_boxes()
        self.data = self.load_json()
        
        L = args.det_image_size//args.downsample_factor
        if args.use_vfm:
            if args.use_vfm == "dino-B-8":
                proxy_resolution = L * 8 
            elif args.use_vfm in ["dinov3-L","dinov3-B"]:
                proxy_resolution = args.det_image_size
            elif args.use_vfm in ["dinov2-L","dinov2-B"]:
                proxy_resolution = L * 14
            elif args.use_vfm in ["sam-B","sam-L","dino-B-16"]:
                proxy_resolution = L * 16
            else:
                raise NotImplementedError(f"不支持的代理类型: '{args.use_vfm}'。")
            if args.use_vfm in ["dinov3-L","dinov3-B"]:
                self.proxy_transform = det_image_transform(
                    proxy_resolution,  # 代理分辨率
                    is_train=False,    # 不是训练模式
                    mean=[0.430, 0.411, 0.296],  # SAT-493M均值
                    std=[0.213, 0.156, 0.143])    # SAT-493M标准差
            else:
                self.proxy_transform = det_image_transform(
                        proxy_resolution,  # 代理分辨率
                        is_train=False,    # 不是训练模式
                        mean=[0.485, 0.456, 0.406],  # ImageNet均值
                        std=[0.229, 0.224, 0.225])    # ImageNet标准差
            vfm_crop_size = self.crop_size[0]
            if args.use_vfm in ["dinov3-L","dinov3-B"]:
                self.vfm_crop_transform = det_image_transform(
                    vfm_crop_size,
                    is_train=False,
                    mean=[0.430, 0.411, 0.296],
                    std=[0.213, 0.156, 0.143])
            else:
                self.vfm_crop_transform = det_image_transform(
                    vfm_crop_size,
                    is_train=False,
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
        else:
            self.proxy_transform = None
            self.vfm_crop_transform = None

    def _augment_image_and_boxes(self, image, boxes_info):
        """Apply Stage-2 geometry augmentation while keeping bbox coordinates valid."""
        boxes = [dict(box_info, box=list(box_info['box'])) for box_info in boxes_info]
        img_w, img_h = image.size

        # Random cropping provides the paper's crop/resize augmentation; the later
        # detection transform resizes the cropped canvas to the fixed 512x512 input.
        if len(boxes) > 0 and random.random() < 0.5:
            crop_scale = random.uniform(0.8, 1.0)
            crop_w = max(1, int(round(img_w * crop_scale)))
            crop_h = max(1, int(round(img_h * crop_scale)))
            if crop_w < img_w or crop_h < img_h:
                left = random.randint(0, img_w - crop_w)
                top = random.randint(0, img_h - crop_h)
                right = left + crop_w
                bottom = top + crop_h
                image = image.crop((left, top, right, bottom))

                cropped_boxes = []
                for box_info in boxes:
                    x0, y0, x1, y1 = box_info['box']
                    x0 = max(x0, left) - left
                    y0 = max(y0, top) - top
                    x1 = min(x1, right) - left
                    y1 = min(y1, bottom) - top
                    if x1 > x0 and y1 > y0:
                        box_info['box'] = [x0, y0, x1, y1]
                        cropped_boxes.append(box_info)
                boxes = cropped_boxes
                img_w, img_h = image.size

        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            flipped_boxes = []
            for box_info in boxes:
                x0, y0, x1, y1 = box_info['box']
                box_info['box'] = [img_w - x1, y0, img_w - x0, y1]
                flipped_boxes.append(box_info)
            boxes = flipped_boxes

        return image, boxes

    def _init_choices(self, M=16):
        choices = []
        for m in range(1, M + 1):
            for n in range((m + 1) // 2, min(m * 2 + 1, M + 1)):
                choices.append((m, n))
        self.choices = choices

    def _init_boxes(self):
        box_templates = {}
        for choice in self.choices:
            M, N = choice
            grid_x, grid_y = torch.meshgrid(
                torch.linspace(0, 1, N + 1),
                torch.linspace(0, 1, M + 1),
                indexing='xy')
            x0y0s = torch.stack([grid_x[:M, :N], grid_y[:M, :N]], dim=-1)
            x1y1s = torch.stack([grid_x[1:, 1:], grid_y[1:, 1:]], dim=-1)
            box_templates[choice] = torch.cat([x0y0s, x1y1s], dim=-1).view(-1, 4)
        self.box_templates = box_templates

    def _obtain_grid_crops(self, image, choice, max_boxes):
        img_w, img_h = image.size
        normed_boxes = self.box_templates[choice]
        indices = list(range(len(normed_boxes)))
        random.shuffle(indices)
        indices = indices[:max_boxes]
        boxes = normed_boxes * torch.tensor([img_w, img_h, img_w, img_h])

        image_crops = []
        vfm_image_crops = []
        selected_boxes = []
        for idx in indices:
            x0, y0, x1, y1 = boxes[idx].tolist()
            if self.args.crop_scale > 1.0:
                box_w, box_h = x1 - x0, y1 - y0
                cx, cy = (x1 + x0) / 2, (y1 + y0) / 2
                delta_factor = 0.5 * self.args.crop_scale
                x0, y0, x1, y1 = (
                    max(cx - box_w * delta_factor, 0),
                    max(cy - box_h * delta_factor, 0),
                    min(cx + box_w * delta_factor, img_w),
                    min(cy + box_h * delta_factor, img_h))
            crop = image.crop((x0, y0, x1, y1))
            image_crops.append(self.transforms[1](crop))
            if self.vfm_crop_transform is not None:
                vfm_image_crops.append(self.vfm_crop_transform(crop))
            selected_boxes.append(boxes[idx])
        if not image_crops:
            empty_crops = torch.empty(0, 3, *self.crop_size)
            return empty_crops, empty_crops, torch.empty(0, 4)
        if vfm_image_crops:
            vfm_image_crops = torch.stack(vfm_image_crops)
        else:
            vfm_image_crops = torch.stack(image_crops)
        return torch.stack(image_crops), vfm_image_crops, torch.stack(selected_boxes)
        
    def load_json(self):
        data = []
        with open(self.input_filename, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    
    def read_img(self, image_name):
        image_path = os.path.join(self.image_root, image_name)
        try:
            image = Image.open(image_path)
            return image
        except:
            print(f"Cannot load {image_path}", flush=True)
            return None
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        try:
            item = self.data[idx]
            image_name = item['img_name']
            boxes_info = item['boxes_info']
            old_image = self.read_img(image_name)
            if old_image is None:
                next_id = random.choice(range(self.__len__()))
                return self.__getitem__(next_id)
            old_image, boxes_info = self._augment_image_and_boxes(old_image, boxes_info)
            img_w, img_h = old_image.size
            new_image = self.transforms[0](old_image)
            proxy_image = self.proxy_transform(old_image) if self.proxy_transform is not None else new_image
            scale = get_scale(old_image, new_image)
            
            boxes_template = torch.zeros(self.max_anns, 4 + 1)
            image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
            vfm_image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
            gt_quota = self.max_anns // 2
            grid_quota = self.max_anns - gt_quota
            indices = list(range(len(boxes_info)))
            random.shuffle(indices)
            num_valid_boxes = 0
            write_idx = 0
            
            for box_id in indices:
                if write_idx >= gt_quota:
                    break
                x0, y0, x1, y1 = boxes_info[box_id]['box']
                width = x1 - x0
                height = y1 - y0
                new_width = width * 1.5
                new_height = height * 1.5
                delta_width = (new_width - width) / 2
                delta_height = (new_height - height) / 2
                new_x0 = max(x0 - delta_width, 0)
                new_y0 = max(y0 - delta_height, 0)
                new_x1 = min(x1 + delta_width, img_w)
                new_y1 = min(y1 + delta_height, img_h)

                # 计算裁剪后的宽和高
                crop_width = new_x1 - new_x0
                crop_height = new_y1 - new_y0

                # 如果裁剪后的宽或高小于30，则跳过此裁剪区域
                if crop_width < 30 or crop_height < 30:
                    continue

                if new_x1 > new_x0 and new_y1 > new_y0:
                    num_valid_boxes += 1
                    crop = old_image.crop((new_x0, new_y0, new_x1, new_y1))
                    image_crops[write_idx] = self.transforms[1](crop)
                    if self.vfm_crop_transform is not None:
                        vfm_image_crops[write_idx] = self.vfm_crop_transform(crop)
                    else:
                        vfm_image_crops[write_idx] = image_crops[write_idx]
                    boxes_template[write_idx] = torch.tensor([new_x0, new_y0, new_x1, new_y1, 1.0])
                    write_idx += 1

            grid_crops, vfm_grid_crops, grid_boxes = self._obtain_grid_crops(old_image, random.choice(self.choices), grid_quota)
            for grid_idx in range(grid_boxes.shape[0]):
                if write_idx >= self.max_anns:
                    break
                image_crops[write_idx] = grid_crops[grid_idx]
                vfm_image_crops[write_idx] = vfm_grid_crops[grid_idx]
                boxes_template[write_idx] = torch.cat([grid_boxes[grid_idx], torch.tensor([1.0])])
                num_valid_boxes += 1
                write_idx += 1

            if num_valid_boxes == 0:
                # 如果没有有效的裁剪区域，则提供一个默认值
                boxes_template[0] = torch.tensor([0, 0, img_w / 4, img_h / 4, 1.0])
                crop = old_image.crop((0, 0, img_w // 4, img_h // 4))
                image_crops[0] = self.transforms[1](crop)
                if self.vfm_crop_transform is not None:
                    vfm_image_crops[0] = self.vfm_crop_transform(crop)
                else:
                    vfm_image_crops[0] = image_crops[0]

            _, h, w = new_image.shape
            boxes_template[:, :4] *= scale
            boxes_template[:, [0, 2]] /= w
            boxes_template[:, [1, 3]] /= h
            
            return new_image, boxes_template, image_crops, proxy_image, vfm_image_crops
        except Exception as e:
                sample_name = self.data[idx].get('img_name', idx) if idx < len(self.data) else idx
                print(f"处理样本 {idx} ({sample_name}) 时出错: {str(e)}", flush=True)
                next_id = random.choice(range(self.__len__()))
                return self.__getitem__(next_id)
            

class RSPanopticDataset(Dataset):
    def __init__(self, 
                 image_root, 
                 segm_root, 
                 transforms, 
                 embed_path=None, 
                 crop_size=224,
                 tokenizer=None,
                 downsample_factor=16,
                 min_size=8, 
                 max_size=1024,
                 args=None,
                 ignore_label=255): 
        
        self.image_root = image_root
        self.segm_root = segm_root
        self.transforms = transforms
        self.tokenizer = tokenizer
        # 1. 获取所有非隐藏文件
        all_img_files = sorted([f for f in os.listdir(image_root) if not f.startswith('.')])
        all_seg_files = sorted([f for f in os.listdir(segm_root) if not f.startswith('.')])
        
        # 2. 构建 Mask 映射字典: {文件名无后缀 : 完整文件名}
        # 例如: {'sample_01': 'sample_01.png', 'test': 'test.bmp'}
        seg_map = {os.path.splitext(f)[0]: f for f in all_seg_files}
        
        self.data_pair_list = []
        
        # 3. 遍历图像寻找匹配的 Mask
        for img_file in all_img_files:
            base_name = os.path.splitext(img_file)[0]
            
            if base_name in seg_map:
                # 找到匹配，存入列表：(图像文件名, 标注文件名)
                mask_file = seg_map[base_name]
                self.data_pair_list.append((img_file, mask_file))
            else:
                logging.warning(f"Skipping {img_file}: No matching mask found with base name '{base_name}' in {segm_root}")

        if len(self.data_pair_list) == 0:
            raise RuntimeError(f"No valid image-mask pairs found in {image_root} and {segm_root}!")
            
        logging.info(f"Found {len(self.data_pair_list)} valid pairs.")

        if embed_path and os.path.exists(embed_path):
            self.embeddings = np.load(embed_path)
        else:
            self.embeddings = None

        self.max_anns = 100 
        
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.min_size = min_size
        self.max_size = max_size
        self.downsample_factor = downsample_factor
        
        self.segm_transform = ResizeLongest(max_size=self.transforms[0].transforms[0].max_size // downsample_factor,
                                            fill=0)
        self.args = args
        self.ignore_label = ignore_label

    def __len__(self):
        return len(self.data_pair_list)

    @staticmethod
    def _load_segm(segm_path):
        segmentation = Image.open(segm_path)
        segm_np = np.array(segmentation, dtype=np.uint8)
        if len(segm_np.shape) == 3:
            segm_map = segm_np[:, :, 0] 
        else:
            segm_map = segm_np
        return segm_map
    
    def mask2box(self, mask):
        """
        根据二值 mask 计算 xyxy 坐标 (x_min, y_min, x_max, y_max)
        """
        y, x = np.where(mask)
        if len(y) == 0:
            return 0, 0, 0, 0
        # +1 是为了包含边界
        return x.min(), y.min(), x.max() + 1, y.max() + 1

    def __getitem__(self, idx):
        image_name, segm_name = self.data_pair_list[idx]
        
        image_path = os.path.join(self.image_root, image_name)
        segm_path = os.path.join(self.segm_root, segm_name)
        
        old_image = Image.open(image_path).convert('RGB')
        segm_map = self._load_segm(segm_path)
        
        img_w, img_h = old_image.width, old_image.height
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)

        unique_ids = np.unique(segm_map)
        unique_ids = [uid for uid in unique_ids if uid != 0 and uid != self.ignore_label]

        boxes_template = torch.zeros(self.max_anns, 4 + 2 + 1 + 1) 
        image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        gt_masks = torch.zeros(self.max_anns, self.segm_transform.max_size, self.segm_transform.max_size)
        masked_image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)

        valid_obj_count = 0

        for i, uid in enumerate(unique_ids):
            if valid_obj_count >= self.max_anns:
                break
            
            binary_mask = (segm_map == uid)
            x0, y0, x1, y1 = self.mask2box(binary_mask)
            w, h = x1 - x0, y1 - y0

            if w * h < (self.min_size ** 2) or w * h > (self.max_size ** 2):
                continue

            cat_id = int(uid) 
            cls_label = cat_id
            is_thing = 1 

            image_crops[valid_obj_count] = self.transforms[1](old_image.crop((x0, y0, x1, y1)))

            np_old_image = np.array(old_image)
            np_old_image[segm_map != uid] = 114
            
            masked_old_image = Image.fromarray(np_old_image)
            masked_image_crops[valid_obj_count] = self.transforms[1](masked_old_image.crop((x0, y0, x1, y1)))

            gt_mask = torch.from_numpy(binary_mask).float()
            gt_mask = self.segm_transform(gt_mask[None]) > 0.0
            
            box_info = torch.tensor([x0, y0, x1, y1, cls_label, 1.0, w * h, is_thing])
            
            boxes_template[valid_obj_count] = box_info
            gt_masks[valid_obj_count] = gt_mask[0]
            
            valid_obj_count += 1

        _, h_new, w_new = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w_new
        boxes_template[:, [1, 3]] /= h_new

        return image_name, new_image, boxes_template, image_crops, gt_masks, masked_image_crops
    
    
class RSPanopticDistilMaskDataset(Dataset):
    def __init__(self, 
                 image_root, 
                 segm_root, 
                 transforms, 
                 embed_path=None, 
                 crop_size=224,
                 tokenizer=None,
                 downsample_factor=16,
                 min_size=8, 
                 max_size=1024,
                 args=None,
                 ignore_label=255): 
        
        self.image_root = image_root
        self.segm_root = segm_root
        self.transforms = transforms
        self.tokenizer = tokenizer
        # 1. 获取所有非隐藏文件
        all_img_files = sorted([f for f in os.listdir(image_root) if not f.startswith('.')])
        all_seg_files = sorted([f for f in os.listdir(segm_root) if not f.startswith('.')])
        
        # 2. 构建 Mask 映射字典: {文件名无后缀 : 完整文件名}
        # 例如: {'sample_01': 'sample_01.png', 'test': 'test.bmp'}
        seg_map = {os.path.splitext(f)[0]: f for f in all_seg_files}
        
        self.data_pair_list = []
        
        # 3. 遍历图像寻找匹配的 Mask
        for img_file in all_img_files:
            base_name = os.path.splitext(img_file)[0]
            
            if base_name in seg_map:
                # 找到匹配，存入列表：(图像文件名, 标注文件名)
                mask_file = seg_map[base_name]
                self.data_pair_list.append((img_file, mask_file))
            else:
                logging.warning(f"Skipping {img_file}: No matching mask found with base name '{base_name}' in {segm_root}")

        if len(self.data_pair_list) == 0:
            raise RuntimeError(f"No valid image-mask pairs found in {image_root} and {segm_root}!")
            
        logging.info(f"Found {len(self.data_pair_list)} valid pairs.")

        if embed_path and os.path.exists(embed_path):
            self.embeddings = np.load(embed_path)
        else:
            self.embeddings = None

        self.max_anns = 20 
        
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.min_size = min_size
        self.max_size = max_size
        self.downsample_factor = downsample_factor
        
        self.segm_transform = ResizeLongest(max_size=self.transforms[0].transforms[0].max_size // downsample_factor,
                                            fill=0)
        self.args = args
        self.ignore_label = ignore_label
        
        L = args.det_image_size//args.downsample_factor
        if args.use_vfm:
            if args.use_vfm == "dino-B-8":
                proxy_resolution = L * 8 
            elif args.use_vfm in ["dinov3-L","dinov3-B"]:
                proxy_resolution = L * 16
            elif args.use_vfm in ["dinov2-L","dinov2-B"]:
                proxy_resolution = L * 14
            elif args.use_vfm in ["sam-B","sam-L","dino-B-16"]:
                proxy_resolution = L * 16
            else:
                raise NotImplementedError(f"不支持的代理类型: '{args.use_vfm}'。")
            if args.use_vfm in ["dinov3-L","dinov3-B"]:
                self.proxy_transform = det_image_transform(
                    proxy_resolution,  # 代理分辨率
                    is_train=False,    # 不是训练模式
                    mean=[0.430, 0.411, 0.296],  # SAT-493M均值
                    std=[0.213, 0.156, 0.143])    # SAT-493M标准差
            else:
                self.proxy_transform = det_image_transform(
                        proxy_resolution,  # 代理分辨率
                        is_train=False,    # 不是训练模式
                        mean=[0.485, 0.456, 0.406],  # ImageNet均值
                        std=[0.229, 0.224, 0.225])    # ImageNet标准差
        else:
            self.proxy_transform = None

    def __len__(self):
        return len(self.data_pair_list)

    @staticmethod
    def _load_segm(segm_path):
        segmentation = Image.open(segm_path)
        segm_np = np.array(segmentation, dtype=np.uint8)
        if len(segm_np.shape) == 3:
            segm_map = segm_np[:, :, 0] 
        else:
            segm_map = segm_np
        return segm_map
    
    def mask2box(self, mask):
        """
        根据二值 mask 计算 xyxy 坐标 (x_min, y_min, x_max, y_max)
        """
        y, x = np.where(mask)
        if len(y) == 0:
            return 0, 0, 0, 0
        # +1 是为了包含边界
        return x.min(), y.min(), x.max() + 1, y.max() + 1

    def __getitem__(self, idx):
        image_name, segm_name = self.data_pair_list[idx]
        
        image_path = os.path.join(self.image_root, image_name)
        segm_path = os.path.join(self.segm_root, segm_name)
        
        old_image = Image.open(image_path).convert('RGB')
        segm_map = self._load_segm(segm_path)
        
        proxy_image = self.proxy_transform(old_image)
        
        img_w, img_h = old_image.width, old_image.height
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)

        unique_ids = np.unique(segm_map)
        unique_ids = [uid for uid in unique_ids if uid != 0 and uid != self.ignore_label]

        # boxes_template = torch.zeros(self.max_anns, 4 + 2 + 1 + 1) 
        # image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        gt_masks = torch.zeros(self.max_anns, self.segm_transform.max_size, self.segm_transform.max_size)
        masked_image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)

        valid_obj_count = 0

        for i, uid in enumerate(unique_ids):
            if valid_obj_count >= self.max_anns:
                break
            
            binary_mask = (segm_map == uid)
            x0, y0, x1, y1 = self.mask2box(binary_mask)
            w, h = x1 - x0, y1 - y0

            if w * h < (self.min_size ** 2) or w * h > (self.max_size ** 2):
                continue

            cat_id = int(uid) 
            cls_label = cat_id
            is_thing = 1 

            # image_crops[valid_obj_count] = self.transforms[1](old_image.crop((x0, y0, x1, y1)))

            np_old_image = np.array(old_image)
            np_old_image[segm_map != uid] = 114
            
            masked_old_image = Image.fromarray(np_old_image)
            masked_image_crops[valid_obj_count] = self.transforms[1](masked_old_image.crop((x0, y0, x1, y1)))

            gt_mask = torch.from_numpy(binary_mask).float()
            gt_mask = self.segm_transform(gt_mask[None]) > 0.0
            
            # box_info = torch.tensor([x0, y0, x1, y1, cls_label, 1.0, w * h, is_thing])
            
            # boxes_template[valid_obj_count] = box_info
            gt_masks[valid_obj_count] = gt_mask[0]
            
            valid_obj_count += 1

        # _, h_new, w_new = new_image.shape

        # boxes_template[:, :4] *= scale
        # boxes_template[:, [0, 2]] /= w_new
        # boxes_template[:, [1, 3]] /= h_new

        return new_image, gt_masks, masked_image_crops, proxy_image
    

class DIORDataset(Dataset):
    # 定义固定的类别列表
    CLASSES = [
        "background", "Expressway-Service-area", "Expressway-toll-station", "airplane", "airport", 
        "baseballfield", "basketballcourt", "bridge", "chimney", "dam", 
        "golffield", "groundtrackfield", "harbor", "overpass", "ship", 
        "stadium", "storagetank", "tenniscourt", "trainstation", "vehicle", "windmill"
    ]

    def __init__(self, 
                 image_root, 
                 jsonl_path, 
                 transforms, 
                 crop_size=224,
                 min_size=8, 
                 max_size=1024,
                 embed_path=None,
                 tokenizer=None,
                 downsample_factor=16,
                 args=None): 
        
        self.image_root = image_root
        self.transforms = transforms
        self.crop_size = crop_size
        if not isinstance(crop_size, (tuple, list)):
            self.crop_size = [crop_size, crop_size]
            
        self.min_size = min_size
        self.max_size = max_size
        self.max_anns = 100 
        self.tokenizer = tokenizer
        self.downsample_factor = downsample_factor
        self.args = args
        
        if embed_path and os.path.exists(embed_path):
            self.embeddings = np.load(embed_path)
        else:
            self.embeddings = None

        # 1. 构建类别映射 (String -> Int)
        # 根据你提供的列表，background为0，后续依次递增
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.CLASSES)}
        logging.info(f"Using fixed class mapping: {self.class_to_idx}")

        # 2. 加载 JSONL 数据
        self.data_list = []
        logging.info(f"Loading annotations from {jsonl_path}...")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data_list.append(json.loads(line))

        logging.info(f"Found {len(self.data_list)} images.")

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        entry = self.data_list[idx]
        image_name = entry['img_name']
        boxes_info = entry.get('boxes_info', [])
        
        image_path = os.path.join(self.image_root, image_name)
        
        # 1. 加载原始图像
        old_image = Image.open(image_path).convert('RGB')
        
        # 2. 图像变换
        new_image = self.transforms[0](old_image)
        
        # 3. 计算缩放比例
        scale = get_scale(old_image, new_image)

        # 4. 初始化 Tensor 容器
        boxes_template = torch.zeros(self.max_anns, 8) 
        image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        
        valid_obj_count = 0

        for i, obj in enumerate(boxes_info):
            if valid_obj_count >= self.max_anns:
                break
            
            cls_name = obj['cls']
            box = obj['box'] # [x0, y0, x1, y1]
            x0, y0, x1, y1 = box
            
            w, h = x1 - x0, y1 - y0
            
            if w * h < (self.min_size ** 2) or w * h > (self.max_size ** 2):
                continue
            
            # 获取类别 ID，如果不在列表中，默认为 0 (background) 或者你可以选择跳过
            cat_id = self.class_to_idx.get(cls_name, 0) 
            
            # 如果你不希望训练 background 类的 box，可以在这里加判断跳过
            # if cat_id == 0: continue 

            cls_label = cat_id
            is_thing = 1 

            # Crop 物体部分
            crop_box = (int(x0), int(y0), int(x1), int(y1))
            try:
                obj_img = old_image.crop(crop_box)
                image_crops[valid_obj_count] = self.transforms[1](obj_img)
            except Exception as e:
                # 这种通常是因为 box 坐标超出了图片边界
                logging.warning(f"Crop failed for {image_name} box {crop_box}: {e}")
                continue

            # 填入 Box 信息
            box_info_tensor = torch.tensor([
                float(x0), float(y0), float(x1), float(y1), 
                float(cls_label), 1.0, float(w * h), float(is_thing)
            ])
            
            boxes_template[valid_obj_count] = box_info_tensor
            valid_obj_count += 1

        # 5. 统一调整坐标并归一化
        if isinstance(new_image, torch.Tensor):
            h_new, w_new = new_image.shape[-2:]
        else:
            w_new, h_new = new_image.size

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w_new
        boxes_template[:, [1, 3]] /= h_new

        return image_name, new_image, boxes_template, image_crops


def get_coco_panoptic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    if args.image_crop_size>0 :
        image_crop_size=args.image_crop_size
    else:
        if args.model=="EVA02-CLIP-B-16" or args.model=="ViT-B-16" or args.model=="ViT-L-14":
            image_crop_size=224
        elif args.model=="siglip-so400m-patch14-384":
            image_crop_size=384 
        else:
            image_crop_size=336 # ViT-L-14-336 & EVA02-CLIP-L-14-336
    assert input_filename
    dataset = COCOPanopticDataset(
        input_filename,
        preprocess_fn,
        segm_root=args.val_segm_root,
        image_root=args.val_image_root,
        embed_path=args.embed_path,
        tokenizer=tokenizer,
        crop_size=image_crop_size,
        min_size=args.min_size,
        max_size=args.max_size,
        downsample_factor=args.downsample_factor,
        args=args,
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    if is_train:
        batch_size = args.batch_size
    else:
        batch_size = min(args.batch_size, 1)     # only support bs = 1 for inference
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_proposal_distill_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data  # if is_train else args.val_data
    assert input_filename
    dataset = ProposalDistillDataset(
        input_filename,
        preprocess_fn,
        image_root=args.train_image_root,
        tokenizer=tokenizer,
        crop_size=args.input_size,
        args=args
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_grid_distill_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    dataset = GridDistillDataset(
        input_filename=input_filename,
        transforms=preprocess_fn,
        image_root=args.train_image_root,
        crop_size=args.input_size,
        max_split=args.max_split,
        ceph_root=args.train_ceph_root,
        pre_transforms=args.pre_transforms,
        args=args
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_region_clip_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    dataset = COCORegionCLIPDataset(
        input_filename=input_filename,
        transforms=preprocess_fn,
        image_root=args.train_image_root,
        args=args,
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_coco_caption_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    dataset = COCOCaptionDataset(
        input_filename,
        preprocess_fn,
        image_root=args.train_image_root,
        tokenizer=tokenizer,
        args=args
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_rs_grid_distill_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    train_metadata = args.train_metadata
    with open(train_metadata, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data = {**data['seg'], **data['det']}
    dataset_list = []
    for key, value in data.items():
        dataset = RSGridDistillDataset(
            image_folder=value['img_dir'],
            transforms=preprocess_fn,
            crop_size=args.input_size,
            max_split=args.max_split,
            ceph_root=args.train_ceph_root,
            pre_transforms=args.pre_transforms,
            args=args
        )
        dataset_list.append(dataset)
    dataset = ConcatDataset(dataset_list)
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_rs_proposal_distill_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data  # if is_train else args.val_data
    assert input_filename
    
    train_metadata = args.train_metadata
    with open(train_metadata, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data = {**data['seg'], **data['det']}
    dataset_list = []
    for key, value in data.items():
        dataset = RSProposalDistillDataset(
            value['box_pth'],
            preprocess_fn,
            image_root=value['img_dir'],
            tokenizer=tokenizer,
            crop_size=args.input_size,
            args=args
        )
        dataset_list.append(dataset)
    dataset = ConcatDataset(dataset_list)
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_rs_panoptic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    if args.image_crop_size>0 :
        image_crop_size=args.image_crop_size
    else:
        if args.model=="EVA02-CLIP-B-16" or args.model=="ViT-B-16" or args.model=="ViT-L-14":
            image_crop_size=224
        elif args.model=="siglip-so400m-patch14-384":
            image_crop_size=384 
        else:
            image_crop_size=336 # ViT-L-14-336 & EVA02-CLIP-L-14-336
    assert input_filename
    dataset = RSPanopticDataset(
        image_root=args.val_img_dir,
        segm_root=args.val_ann_dir,
        transforms=preprocess_fn,
        embed_path=args.embed_path,
        tokenizer=tokenizer,
        crop_size=image_crop_size,
        min_size=args.min_size,
        max_size=args.max_size,
        downsample_factor=args.downsample_factor,
        args=args,
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    if is_train:
        batch_size = args.batch_size
    else:
        batch_size = min(args.batch_size, 1)     # only support bs = 1 for inference
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_rs_proposal_distill_mask_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    if args.image_crop_size>0 :
        image_crop_size=args.image_crop_size
    else:
        if args.model=="EVA02-CLIP-B-16" or args.model=="ViT-B-16" or args.model=="ViT-L-14":
            image_crop_size=224
        elif args.model=="siglip-so400m-patch14-384":
            image_crop_size=384 
        else:
            image_crop_size=336 # ViT-L-14-336 & EVA02-CLIP-L-14-336
    assert input_filename
    dataset = RSPanopticDistilMaskDataset(
        image_root=args.val_img_dir,
        segm_root=args.val_ann_dir,
        transforms=preprocess_fn,
        embed_path=args.embed_path,
        tokenizer=tokenizer,
        crop_size=image_crop_size,
        min_size=args.min_size,
        max_size=args.max_size,
        downsample_factor=args.downsample_factor,
        args=args,
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    if is_train:
        batch_size = args.batch_size
    else:
        batch_size = min(args.batch_size, 1)     # only support bs = 1 for inference
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_dior_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    if args.image_crop_size>0 :
        image_crop_size=args.image_crop_size
    else:
        if args.model=="EVA02-CLIP-B-16" or args.model=="ViT-B-16" or args.model=="ViT-L-14" or args.model=="EVA02-CLIP-L-14":
            image_crop_size=224
        elif args.model=="siglip-so400m-patch14-384":
            image_crop_size=384 
        else:
            image_crop_size=336 # ViT-L-14-336 & EVA02-CLIP-L-14-336
    assert input_filename
    dataset = DIORDataset(
        image_root=args.val_img_dir,
        jsonl_path=input_filename,
        transforms=preprocess_fn,
        embed_path=args.embed_path,
        tokenizer=tokenizer,
        crop_size=image_crop_size,
        min_size=args.min_size,
        max_size=args.max_size,
        downsample_factor=args.downsample_factor,
        args=args
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    if is_train:
        batch_size = args.batch_size
    else:
        batch_size = min(args.batch_size, 1)     # only support bs = 1 for inference
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def get_dataset_fn(data_path, dataset_type):
    if dataset_type == 'coco_panoptic':
        return get_coco_panoptic_dataset
    elif dataset_type == 'proposals_distill':
        return get_proposal_distill_dataset
    elif dataset_type == 'grid_distill':
        return get_grid_distill_dataset
    elif dataset_type == 'region_clip':
        return get_region_clip_dataset
    elif dataset_type == 'coco_caption':
        return get_coco_caption_dataset
    elif dataset_type == 'rs_grid_distill':
        return get_rs_grid_distill_dataset
    elif dataset_type == 'rs_proposals_distill':
        return get_rs_proposal_distill_dataset
    elif dataset_type == 'rs_proposals':
        return get_rs_panoptic_dataset
    elif dataset_type == 'rs_proposals_distill_mask':
        return get_rs_proposal_distill_mask_dataset
    elif dataset_type == 'dior_det':
        return get_dior_dataset
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def get_data(args, preprocess_fns, epoch=0, tokenizer=None):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}
    if args.train_data:
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, dataset_type=args.test_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)
        
    if args.rs_data:
        data["train"] = get_dataset_fn(args.rs_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)

    return data