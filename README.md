# Fashion-MNIST 三层 MLP 分类器

本项目是计算机视觉课程 HW1：从零开始构建三层神经网络分类器，实现
Fashion-MNIST 图像分类。

代码使用 NumPy 手写前向传播、交叉熵损失、反向传播、SGD、学习率衰减和
L2 正则化，不使用 PyTorch、TensorFlow、JAX 等深度学习框架。

## 环境依赖

推荐 Python 3.10+。

```powershell
pip install -r requirements.txt
```

依赖包括：

- `numpy`
- `pillow`

## 代码结构

- `src/data.py`：下载、解析、划分 Fashion-MNIST 数据集。
- `src/model.py`：三层 MLP、激活函数、交叉熵损失、反向传播和模型保存/加载。
- `src/train.py`：训练循环、SGD、学习率衰减、L2 正则化、验证集最佳权重保存、超参数搜索。
- `src/evaluate.py`：测试集评估、准确率、混淆矩阵、错例输出。
- `src/metrics.py`：准确率、混淆矩阵等指标。
- `src/visualize.py`：训练曲线、混淆矩阵、第一层权重和错例图可视化。

## 数据准备

```powershell
python -m src.data --data-dir data
```

脚本会自动下载 Fashion-MNIST 的四个 IDX gzip 文件，并缓存为
`data/fashion_mnist_prepared.npz`。训练集按固定随机种子划分为
50,000 张训练图像和 10,000 张验证图像；测试集为官方 10,000 张图像。

## 训练与超参数搜索

完整搜索加最终训练：

```powershell
python -m src.train --data-dir data --out-dir outputs --search --search-epochs 4 --epochs 12 --batch-size 128
```

本次最终模型使用搜索得到的最佳结构继续训练至 30 epoch，命令为：

```powershell
python -m src.train --data-dir data --out-dir outputs --epochs 30 --batch-size 128 --hidden-dims 256,128 --activation relu --lr 0.1 --lr-decay 0.92 --weight-decay 0.0001
```

## 测试

如果直接使用已训练模型，请先将模型权重文件下载并放到
`outputs/best_model.npz`。也可以重新运行训练命令生成该文件。

```powershell
python -m src.evaluate --data-dir data --model outputs/best_model.npz --out-dir outputs/eval
```

## 本次实验结果

- 最佳模型结构：`784 -> 256 -> 128 -> 10`
- 激活函数：`ReLU`
- 优化器：`SGD`
- 初始学习率：`0.1`
- 学习率衰减：每个 epoch 乘以 `0.92`
- L2 正则化系数：`0.0001`
- 最佳验证集准确率：`0.8937`
- 测试集准确率：`0.8830`

主要输出文件：

- `outputs/search_results.csv`：超参数搜索结果。
- `outputs/history_best.csv`：最终模型训练历史。
- `outputs/best_model.npz`：验证集最佳权重，提交时单独上传到网盘。
- `outputs/eval/metrics.json`：测试集准确率和模型信息。
- `outputs/eval/confusion_matrix.csv`：测试集混淆矩阵。
- `outputs/figures/loss_curves.png`：训练/验证 Loss 曲线。
- `outputs/figures/val_accuracy.png`：验证集 Accuracy 曲线。
- `outputs/figures/confusion_matrix.png`：混淆矩阵可视化。
- `outputs/figures/first_layer_weights.png`：第一层隐藏层权重可视化。
- `outputs/figures/error_samples.png`：测试集错例可视化。
