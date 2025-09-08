"""
If you use this code, please cite FODSeg (citation in Readme). 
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
    RandSimulateLowResolutiond,

)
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

class LoadSpecificChannel(LoadImaged):
    def __init__(self, keys, channel_index, image_only=False, **kwargs):
        """
        Custom transform to load a specific channel from a multi-channel label image.

        Args:
            keys (str or list): Keys of the dictionary items to be transformed.
            channel_index (int): Index of the channel to extract.
            image_only (bool): Whether to return only the image.
            kwargs: Additional arguments for LoadImaged.
        """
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

train_transform = monai.transforms.Compose(
    [
        LoadImaged(keys=["image"]),
        LoadSpecificChannel(keys=["label"], channel_index=12), #channel 12 for cg_left tract
        NormalizeIntensityd(keys=["image"], channel_wise=True, nonzero=False),
        RandRotated(keys=["image","label"], prob=0.6,range_x=[-0.4,0.4], mode=['bilinear','nearest']),
        Rand2DElasticd(keys=["image","label"], prob=0.6, mode=['bilinear','nearest'], padding_mode='zeros', magnitude_range=(-1,1), spacing=(2,2)),
        RandZoomd(keys=["image","label"], prob=0.6, mode=['bilinear','nearest'], min_zoom=0.9, max_zoom=1.5),
        RandSimulateLowResolutiond(keys=["image"]),
        RandGaussianNoised(keys=["image"], prob=0.6, mean=0.0, std=0.05),
        RandAdjustContrastd(keys=["image"], prob=0.6, gamma=(0.7,1.3)),
    ]
)

val_transform = monai.transforms.Compose(
    [
        LoadImaged(keys=["image"]),
        LoadSpecificChannel(keys=["label"], channel_index=12),
        NormalizeIntensityd(keys=["image"],channel_wise=True, nonzero=False),
    ]
)

#TODO: change for the path to the training and validation directories
train_images = sorted(glob.glob('../data/train/imagesTr/*.npy'))
train_labels = sorted(glob.glob('../data/train/labelsTr/*.npy'))
val_images = sorted(glob.glob('../data/val/imagesVal/*.npy'))
val_labels = sorted(glob.glob('../data/val/labelsVal/*.npy'))

keys = ("image", "label")
train_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(train_images, train_labels)]
val_files = [{keys[0]: img, keys[1]: seg} for img, seg in zip(val_images, val_labels)]
batch_size = 100

train_ds = monai.data.Dataset(data=train_files, transform=train_transform)
train_loader = monai.data.DataLoader(
    train_ds,
    batch_size=batch_size,
    shuffle=True,
    num_workers=2,
    pin_memory=torch.cuda.is_available(),
)

val_ds = monai.data.Dataset(data=val_files, transform=val_transform)
val_loader = monai.data.DataLoader(
    val_ds,
    batch_size=batch_size,  # image-level batch to the sliding window method, not the window-level batch
    num_workers=2,
    pin_memory=torch.cuda.is_available(),
)

device = torch.device("cuda:0")
model = UNet_Pytorch_DeepSup(n_input_channels=45, n_classes=1, n_filt=64) #.to(device)
#multi gpu training
model = nn.DataParallel(model, device_ids=[0,1,2,3]) #change based upon GPU availability
model.to(device)
#model.load_state_dict(torch.load('best_metric_model.pth'))
loss_function = BCEWithLogitsLoss(reduction='mean') #DiceLoss(reduction='mean') 
optimizer =  torch.optim.Adamax(model.parameters(), 0.002)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
dice_metric = DiceMetric(include_background=False, reduction="mean")
max_epochs =400
val_interval = 1
best_metric = -1
best_metric_epoch = -1
epoch_loss_values = []
metric_values = []
post_pred = monai.transforms.Compose([AsDiscrete(threshold=0.5)])
inferer = monai.inferers.SimpleInferer()


for epoch in range(max_epochs):
    print("-" * 10)
    print(f"epoch {epoch + 1}/{max_epochs}")
    model.train()
    epoch_loss = 0
    step = 0
    for batch_data in train_loader:
        step += 1
        inputs, labels = (
            batch_data["image"].to(device),
            batch_data["label"].to(device),
        )
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        print(f"{step}/{len(train_ds) // train_loader.batch_size}, " f"train_loss: {loss.item():.4f}")
    epoch_loss /= step
    epoch_loss_values.append(epoch_loss)
    print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")

    if (epoch + 1) % val_interval == 0:
        model.eval()
        with torch.no_grad():
            for val_data in val_loader:
                val_inputs, val_labels = (
                    val_data["image"].to(device),
                    val_data["label"].to(device),
                )
                sw_batch_size = 1
                val_outputs = inferer(val_inputs, model)
                val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
                # compute metric for current iteration
                dice_metric(y_pred=val_outputs, y=val_labels)

            # aggregate the final mean dice result
            metric = dice_metric.aggregate().item()
            metric_values.append(metric)
            # reset the status for next validation round
            dice_metric.reset()

            if metric > best_metric:
                best_metric = metric
                best_metric_epoch = epoch + 1
                torch.save(model.state_dict(), "best_metric_model.pth")  #saving best model
                print("saved new best metric model")
            print(
                f"current epoch: {epoch + 1} current mean dice: {metric:.4f}"
                f"\nbest mean dice: {best_metric:.4f} "
                f"at epoch: {best_metric_epoch}"
            )
            scheduler.step(metric)
print(f"train completed, best_metric: {best_metric:.4f} " f"at epoch: {best_metric_epoch}")
np.save("epoch_loss_values", np.array(epoch_loss_values))
np.save("metric_values",np.array(metric_values))


