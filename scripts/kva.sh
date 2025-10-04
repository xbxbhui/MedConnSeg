#! /bin/sh
cd ..
python train.py \
--dataset 'kvasir' \
--data_root '/root/DconnNet/main/Kvasir-SEG' \
--resize 256 256 \
--num-class 1 \
--batch-size 20 \
--epochs 100 \
--lr 1e-4 \
--lr-update 'step' \
--use_SDL  \
--folds 5

