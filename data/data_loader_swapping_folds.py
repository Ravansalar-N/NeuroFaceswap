import os
import glob
import torch
import random
from PIL import Image
from torch.utils import data
from torchvision import transforms as T
import re

class data_prefetcher():
    def __init__(self, loader):
        self.loader = loader
        self.dataiter = iter(loader)
        self.stream = torch.cuda.Stream()
        self.mean = torch.tensor([0.5, 0.5, 0.5]).cuda().view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5]).cuda().view(1, 3, 1, 1)
        self.num_images = len(loader)
        self.preload()

    def preload(self):
        try:
            self.src_image1, self.src_image2, self.src_image3 = next(self.dataiter)
        except StopIteration:
            self.dataiter = iter(self.loader)
            self.src_image1, self.src_image2, self.src_image3 = next(self.dataiter)
            
        with torch.cuda.stream(self.stream):
            self.src_image1 = self.src_image1.cuda(non_blocking=True)
            self.src_image1 = self.src_image1.sub_(self.mean).div_(self.std)
            self.src_image2 = self.src_image2.cuda(non_blocking=True)
            self.src_image2 = self.src_image2.sub_(self.mean).div_(self.std)
            self.src_image3 = self.src_image3.cuda(non_blocking=True)
            self.src_image3 = self.src_image3.sub_(self.mean).div_(self.std)

    def next(self):
        torch.cuda.current_stream().wait_stream(self.stream)
        src_image1 = self.src_image1
        src_image2 = self.src_image2
        src_image3 = self.src_image3
        self.preload()
        return src_image1, src_image2, src_image3
    
    def __len__(self):
        return self.num_images


class SwappingDataset(data.Dataset):
    """Dataset class for Swapping dataset with fold-level subject filtering."""

    def __init__(self,
                 image_dir,
                 img_transform,
                 subffix='jpg',
                 random_seed=1234,
                 allowed_subjects=None):
        """
        allowed_subjects: List or set of subject IDs (e.g. ['PD-S01', 'HC-S02'])
        """
        self.image_dir = image_dir
        self.img_transform = img_transform   
        self.subffix = subffix
        self.dataset = []
        self.random_seed = random_seed
        self.allowed_subjects = set(allowed_subjects) if allowed_subjects is not None else None
        self.preprocess()
        self.num_images = len(self.dataset)

    def preprocess(self):
        temp_path = os.path.join(self.image_dir, '*/')
        pathes = glob.glob(temp_path)
        self.dataset = []
        
        for dir_item in pathes:
            # Extract subject folder name (handles trailing slashes cleanly)
            folder_name = os.path.basename(os.path.normpath(dir_item))
            
            # Match subject prefix if subfolders are nested like PD-S01-E01 or direct PD-S01
            # Checks if folder starts with any subject in allowed_subjects
            if self.allowed_subjects is not None:
                matched = any(folder_name == s or folder_name.startswith(f"{s}-") or folder_name.startswith(f"{s}_") 
                              for s in self.allowed_subjects)
                if not matched:
                    continue

            join_path = glob.glob(os.path.join(dir_item, f'*.{self.subffix}'))
            if len(join_path) == 0:
                continue

            print("processing %s" % dir_item, end='\r')
            self.dataset.append(join_path)

        random.seed(self.random_seed)
        random.shuffle(self.dataset)
        print(f'\nFinished preprocessing: loaded {len(self.dataset)} directories.')
             
    def __getitem__(self, index):
        dir_tmp1 = self.dataset[index]
        dir_tmp1_len = len(dir_tmp1)

        filename1 = dir_tmp1[random.randint(0, dir_tmp1_len - 1)]
        filename2 = dir_tmp1[random.randint(0, dir_tmp1_len - 1)]

        filename3 = None
        match = re.search(r'(.*_frame_)(\d+)(\.\w+)', filename1)
        if match:
            prefix, frame_idx_str, ext = match.groups()
            num_digits = len(frame_idx_str)
            frame_idx = int(frame_idx_str)

            candidate_offsets = [3, -3, 1, -1, 2, -2]
            for offset in candidate_offsets:
                cand_idx = frame_idx + offset
                if cand_idx >= 0:
                    cand_path = f"{prefix}{cand_idx:0{num_digits}d}{ext}"
                    if os.path.exists(cand_path):
                        filename3 = cand_path
                        break

        if filename3 is None or not os.path.exists(filename3):
            filename3 = filename1

        image1 = self.img_transform(Image.open(filename1))
        image2 = self.img_transform(Image.open(filename2))
        image3 = self.img_transform(Image.open(filename3))

        return image1, image2, image3

    def __len__(self):
        return self.num_images


def GetLoader(dataset_roots,
              batch_size=16,
              dataloader_workers=8,
              random_seed=1234,
              allowed_subjects=None,
              shuffle=True,
              drop_last=True):
    """Build and return data_prefetcher with fold filtering support."""
    c_transforms = T.Compose([T.ToTensor()])

    content_dataset = SwappingDataset(
        image_dir=dataset_roots, 
        img_transform=c_transforms,
        subffix="jpg",
        random_seed=random_seed,
        allowed_subjects=allowed_subjects
    )
    
    content_data_loader = data.DataLoader(
        dataset=content_dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle=shuffle,
        num_workers=dataloader_workers,
        pin_memory=True
    )
    
    prefetcher = data_prefetcher(content_data_loader)
    return prefetcher

def denorm(x):
    out = (x + 1) / 2
    return out.clamp_(0, 1)
