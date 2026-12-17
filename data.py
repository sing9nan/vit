import torchvision
from torch.utils.data import Dataset
import numpy as np
def download():
    torchvision.datasets.CIFAR10(root="data", train=True, download=True)

class CIFARDataSet(Dataset):
    def __init__(self, images, labels, mean, std):
        self.images = (images.astype(np.float32) /255.0 - mean) / std
        self.labels = labels

    def __len__(self):
       return len(self.images) 

    def __getitem__(self, index):

        return {"image": self.images[index], "label": self.labels[index]}  
