#! /bin/sh
cd ..
python train-Copy1.py \
--dataset 'Polyp' \
--data_root '/root/DconnNet/main/datasets/PolypGen2021' \
--resize 512 512 \
--num-class 1 \
--batch-size 8 \
--epochs 100 \
--lr 0\.000025 \
--lr-update 'step' \
--use_SDL  \
--folds 3

