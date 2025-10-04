# 基于连通性的医学影像分析

## Requirements
PyTorch  2.5.1
Python  3.12(ubuntu22.04)
CUDA  12.4
其余见requirements.txt

## 代码结构
```

  - train.py: 主文件之一，运行此文件进行不含ViT的模型训练；
  - train_vit.py: 主文件之二，运行此文件进行含ViT的模型训练。
  - solver.py: 训练和测试的具体实现。
  - visualize_chase.ipynb: 视觉化模型分割结果。
  - connect_loss.py: 模型的损失函数。
    * connectivity_matrix: 分割掩码向连通性掩码的转换。
    * Bilateral_voting: 连通性掩码向分割掩码的转换。
    
  data_loader: 所有数据集的dataloader代码。
  model: 模型的具体实现。
  scripts: 训练的参数。
  metrics: cldice评价指标的实现。
```
# MedConnSeg
