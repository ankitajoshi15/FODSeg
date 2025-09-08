"""
If you use any part of this code, please cite FODSeg (citation in Readme).
"""


import torch
import torch.nn as nn
from torchsummary import summary
from network import UNet_Pytorch_DeepSup
from torch.nn import BCEWithLogitsLoss
import monai
from monai.utils import first, set_determinism
from monai.transforms import (
    LoadImaged,
    RandRotated,
    Rand2DElasticd,
    RandZoomd,
    RandGaussianNoised,
    RandAdjustContrastd,
    CenterSpatialCropd,
    NormalizeIntensityd,
    EnsureChannelFirstd,
    Lambdad,
    AsDiscrete,
    RandSpatialCropSamplesd,
    RandCropByPosNegLabeld,
    RandSimulateLowResolutiond,)
from monai.metrics import DiceMetric
from monai.handlers.utils import from_engine
from monai.networks.layers import Norm
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset, DataLoader, Dataset, decollate_batch
from monai.config import print_config
from monai.apps import download_and_extract
import matplotlib.pyplot as plt
import tempfile
import shutil
import os
import glob
import numpy as np
import logging
import time
from monai.data.meta_tensor import MetaTensor

output_dir = 'output/'

class LoadSpecificChannel(LoadImaged):
    def __init__(self, keys, channel_index, image_only=False, **kwargs):
        super().__init__(keys=keys, image_only=image_only, **kwargs)
        self.channel_index = channel_index
    def __call__(self, data):
        data = super().__call__(data)
        for key in self.keys:
            # Check if the loaded data is a MetaTensor or numpy array
            if isinstance(data[key], (MetaTensor, np.ndarray)):
                # Extract the specific channel
                channel = data[key][self.channel_index, :, :]  # Shape becomes (144, 144)
                # Add back the channel dimension to retain 3D shape (1, 144, 144)
                if isinstance(data[key], MetaTensor):
                    data[key] = channel.unsqueeze(0)  # Use PyTorch-style unsqueeze for MetaTensor
                else:
                    data[key] = np.expand_dims(channel, axis=0)  # Use numpy expand_dims for ndarray
            else:
                raise ValueError(f"Expected MetaTensor or numpy array for {key}, got {type(data[key])}.")
        return data

test_transform = monai.transforms.Compose(
    [   
        LoadImaged(keys=["image"]),
        LoadSpecificChannel(keys=["label"], channel_index=12),
        NormalizeIntensityd(keys=["image"],channel_wise=True, nonzero=False),
    ]
)
#TODO change to point to the test directory
test_images = sorted(glob.glob('../data/test/imagesTs/*.npy'))
test_labels = sorted(glob.glob('../data/test/labelsTs/*.npy'))

keys = ("image", "label", "path")
test_files = [{keys[0]: img, keys[1]: seg, keys[2]: img} for img, seg in zip(test_images, test_labels)]
batch_size = 1

test_ds = monai.data.CacheDataset(data=test_files, transform=test_transform)
test_loader = monai.data.DataLoader(
    test_ds,
    batch_size=batch_size,  # image-level batch to the sliding window method, not the window-level batch
    num_workers=2,
    pin_memory=torch.cuda.is_available(),
)

post_pred = monai.transforms.Compose([AsDiscrete(threshold=0.5)])
inferer = monai.inferers.SimpleInferer()
device = torch.device("cuda:0")
model = UNet_Pytorch_DeepSup(n_input_channels=45, n_classes=1, n_filt=64).to(device)
model = nn.DataParallel(model, device_ids=[0,1,2,3])
model.to(device)
model.load_state_dict(torch.load("best_metric_model.pth"))  #Load best trained model

with torch.no_grad():
    for test_data in test_loader:
        test_inputs = test_data["image"].to(device)
        test_outputs = inferer(test_inputs, model)
        filename = test_data["path"]
        getname = filename[0].split("/")[-1]

        test_outputs = [post_pred(i) for i in decollate_batch(test_outputs)]
        #np.save(output_dir + str(i) + "img", np.squeeze(test_data["image"].detach().cpu()))
        np.save(output_dir + getname + "_gt", np.squeeze(test_data["label"].detach().cpu()))
        np.save(output_dir + getname, test_outputs[0].detach().cpu())


