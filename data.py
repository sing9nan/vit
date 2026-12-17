import torchvision
from torch.utils.data import Dataset
import numpy as np
import torch
import torch.nn.functional as F

def download():
    torchvision.datasets.CIFAR10(root="data", train=True, download=True)

class CIFARDataSet(Dataset):
    def __init__(self, images, labels, mean, std, do_augment):
        self.do_augment = do_augment
        self.images = (images.astype(np.float32) /255.0 - mean) / std
        self.labels = labels

    def __len__(self):
       return len(self.images) 

    def __getitem__(self, index):
        img = torch.from_numpy(self.images[index])
        if self.do_augment:
            # if(torch.rand(1) < 0.8):
            #     noise = torch.normal(0,0.01,img.shape)
            #     img = img + noise

            if(torch.rand(1) < 0.5):
                img = torch.flip(img, dims=[1])
 
            extend = F.pad(img, (0,0,4,4,4,4))
            i,j = torch.randint(0,9,(2,))
            img = extend[i:i+32,j:j+32,:]

        return {"image": img, "label": self.labels[index]}  
