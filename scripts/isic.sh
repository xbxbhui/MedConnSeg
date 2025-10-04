#! /bin/sh
cd ..
python train.py \
--dataset 'isic' \
--data_root '/DconnNet/main/ISIC' \
--resize 224 320 \
--num-class 1 \
--batch-size 10 \
--epochs 200 \
--lr 1e-4 \
--lr-update 'CosineAnnealingWarmRestarts' \
--use_SDL  \
--folds 3


Image size: ()
batch size: 10
epoch: 200
starting lr: 1e-4
Optimizer: Adam with weight decay 1e-8
lr_scheduler: CosineAnnealingWarmRestarts (T_0=15, T_mult=2, eta_min = 0.00001).