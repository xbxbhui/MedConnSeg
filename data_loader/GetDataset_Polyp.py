import os
import PIL
import torch
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import imageio as iio

from os import listdir
from os.path import join
from PIL import Image
import torchvision.transforms as ts
from torch.utils.data.dataset import Dataset
import random
import numbers
import torchvision.transforms.functional as TF

class myDataSetPolyp(object):

    def __init__(self, ids, path_images, path_masks, transforms):
        "Initialization"
        self.ids = ids
        self.path_images = path_images
        self.path_masks = path_masks
        self.transforms = transforms
        SIZE = (512, 512)
        if self.transforms == 'Train':
            self.transforms = ts.Compose([
                           ts.Resize(SIZE, interpolation=ts.InterpolationMode.NEAREST),
                           ts.RandomRotation(180),
                           ts.RandomHorizontalFlip(0.5),
                           ts.RandomCrop(SIZE, padding = 10), # needed after rotation (with original size)
                       ])
        elif transforms == 'Test':
            self.transforms = ts.Compose([
                           ts.Resize(SIZE, interpolation=ts.InterpolationMode.NEAREST),
                       ])

    def __len__(self):
        "Returns length of dataset"
        return len(self.ids)  

    def __getitem__(self, index):
        "Return next item of dataset"
        # Define path to current image and corresponding mask
        path_img = os.path.join(self.path_images, self.ids[index])
        path_mask = os.path.join(self.path_masks, self.ids[index])

        # Load image and mask:
        #     .jpeg has 3 channels, channels recorded last
        #     .jpeg records values as intensities from 0 to 255
        #     masks for some reason have values different to 0 or 255: 0, 1, 2, 3, 4, 5, 6, 7, 248, 249, 250, 251, 252, 253, 254, 255
        img = iio.v3.imread(path_img) / 255.0 * 3.2 - 1.6
        mask = iio.v3.imread(path_mask)[:, :, 0] / 255.0 
        mask = mask.round() # binarize to 0 or 1 
        
        # note, resizing happens inside transforms
        
        # convert to Tensors and fix the dimentions
        img = torch.FloatTensor(np.transpose(img, [2, 0 ,1])) # Pytorch uses the channels in the first dimension
        mask = torch.FloatTensor(mask).unsqueeze(0) # Adding channel dimension to label
        
        # apply transforms/augmentation to both image and mask together
        sample = torch.cat((img, mask), 0) # insures that the same transform is applied
        sample = self.transforms(sample)
        img = sample[:img.shape[0], ...]
        mask = sample[img.shape[0]:, ...]

        return img, mask





def connectivity_matrix(mask):
    # print(mask.shape)
    mask = mask.unsqueeze(1)
    [batch,channels,rows, cols] = mask.shape

    conn = np.ones([batch,8,rows, cols])
    up = np.zeros([batch,rows, cols])#move the orignal mask to up
    down = np.zeros([batch,rows, cols])
    left = np.zeros([batch,rows, cols])
    right = np.zeros([batch,rows, cols])
    up_left = np.zeros([batch,rows, cols])
    up_right = np.zeros([batch,rows, cols])
    down_left = np.zeros([batch,rows, cols])
    down_right = np.zeros([batch,rows, cols])


    up[:,:rows-1, :] = mask[:,0,1:rows,:]
    down[:,1:rows,:] = mask[:,0,0:rows-1,:]
    left[:,:,:cols-1] = mask[:,0,:,1:cols]
    right[:,:,1:cols] = mask[:,0,:,:cols-1]
    up_left[:,0:rows-1,0:cols-1] = mask[:,0,1:rows,1:cols]
    up_right[:,0:rows-1,1:cols] = mask[:,0,1:rows,0:cols-1]
    down_left[:,1:rows,0:cols-1] = mask[:,0,0:rows-1,1:cols]
    down_right[:,1:rows,1:cols] = mask[:,0,0:rows-1,0:cols-1]

    # print(mask.shape,down_right.shape)
    conn[:,0] = mask[:,0]*down_right
    conn[:,1] = mask[:,0]*down
    conn[:,2] = mask[:,0]*down_left
    conn[:,3] = mask[:,0]*right
    conn[:,4] = mask[:,0]*left
    conn[:,5] = mask[:,0]*up_right
    conn[:,6] = mask[:,0]*up
    conn[:,7] = mask[:,0]*up_left
    conn = conn.astype(np.float32)

    return conn.squeeze()

