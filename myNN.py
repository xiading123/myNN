# -*- coding:utf-8 -*-
"""
开发时间：2024/7/28 10:32

@author:xd
"""
from sklearn import datasets
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import math


class loadData:
    def __init__(self):
        pass

    # 获取iris数据集，获取前两个类别，获取sepal length与sepal width两个特征
    def get_iris_data(self):
        iris = datasets.load_iris()
        iris_x = iris.data[:, :2]  # 取前两个特征
        iris_y = iris.target
        df = pd.DataFrame(iris_x)
        df.columns = iris.feature_names[:2]
        df['label'] = iris_y
        df = df.loc[df['label'] != 2]  # 只取两类
        df = df.sample(frac=1)  # 打乱数据
        self.data = df.values
        return self.data

    # 绘制数据分布
    def data_plot(self, data):
        label = data[:, 2:3]
        index1 = [index for index, value in enumerate(label) if value == 0]
        index2 = [index for index, value in enumerate(label) if value == 1]
        data1 = data[index1]
        data2 = data[index2]
        plt.plot(data1[:, :1], data1[:, 1:2], "bo")
        plt.plot(data2[:, :1], data2[:, 1:2], "ro")
        plt.show()

    # 划分数据集
    def data_split(self, data, ratio):
        line, col = data.shape
        train_data = data[:int(line * ratio)]
        test_data = data[int(line * ratio):]
        return train_data, test_data


class NN:
    def __init__(self):
        self.pre = 0
        self.out = np.zeros((2, 1))
        # 第一层参数
        self.w1 = np.random.randn(2, 2)
        self.b1 = np.zeros((2, 1))
        # 第二层参数
        self.w2 = np.random.randn(2, 1)
        self.b2 = 0

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_grad(self, x):      # 注意，这里的x实质上是前馈网络在sigmoid非线性模块的输出值
        return x * (1 - x)  # 每个元素进行乘积

    # 计算损失，交叉熵损失
    def compute_loss(self, x, y):
        self.out = self.sigmoid(np.dot(np.transpose(self.w1), np.transpose(x)) + self.b1)  # 2*1
        self.pre = self.sigmoid(np.dot(np.transpose(self.w2), self.out) + self.b2)
        loss = -1 * (y * math.log(self.pre) + (1 - y) * math.log(1 - self.pre))
        # loss = (y - self.pre) ** 2    # 均方差损失
        return loss

    # 计算梯度
    def backward(self, x, y):
        loss_pre = -1 * (y / self.pre - (1 - y) / (1 - self.pre))
        # loss_pre = -2 * (y - self.pre)    # 均方差损失梯度
        pre_out = self.w2 * self.sigmoid_grad(self.pre)  # 2*1
        out_w1 = self.sigmoid_grad(self.out) * np.hstack((np.transpose(x), np.transpose(x)))  # 2*2
        out_b1 = self.sigmoid_grad(self.out)

        loss_w1 = loss_pre * pre_out * out_w1
        loss_b1 = loss_pre * pre_out * out_b1

        pre_w2 = self.sigmoid_grad(self.pre) * self.out
        pre_b2 = self.sigmoid_grad(self.pre)

        loss_w2 = loss_pre * pre_w2
        loss_b2 = loss_pre * pre_b2

        return loss_w1, loss_b1, loss_w2, loss_b2

    # 参数更新
    def parameter_step(self, lr, x, y):
        loss_w1, loss_b1, loss_w2, loss_b2 = self.backward(x, y)
        self.w1 -= loss_w1 * lr
        self.w2 -= loss_w2 * lr
        self.b1 -= loss_b1 * lr
        self.b2 -= loss_b2 * lr

    # 测试集评估训练性能
    def vaild(self, x):
        out = self.sigmoid(np.dot(np.transpose(self.w1), np.transpose(x)) + self.b1)  # 2*1
        pre = self.sigmoid(np.dot(np.transpose(self.w2), out) + self.b2)
        return pre


def train(vaild=True):
    epochs = 1000
    lr = 0.01
    threshold = 0.5
    loss_list = []
    ld = loadData()
    data = ld.get_iris_data()
    # ld.data_plot(data)          # 数据可视化
    train_data, test_data = ld.data_split(data, ratio=0.8)
    net = NN()
    for epoch in range(epochs):
        temp_loss = 0
        for i, data in enumerate(train_data):
            x = np.reshape(data[:2], (1, -1))
            y = data[-1]
            loss = net.compute_loss(x, y)
            net.parameter_step(lr, x, y)
            temp_loss += np.squeeze(loss)
        temp_loss /= len(train_data)
        loss_list.append(temp_loss)
        print('EPOCH:{}, loss:{:.4f}'.format(str(epoch), temp_loss))

    if vaild != 0:
        acc = 0
        for i, data in enumerate(test_data):
            x = np.reshape(data[:2], (1, -1))
            y = data[-1]
            pre = net.vaild(x)
            var = lambda a: 1 if a > threshold else 0
            pre = var(pre)
            if pre == y:
                acc += 1
        acc /= len(test_data)
        print('acc:{:.4f}'.format(acc))

        plt.plot(np.arange(1, epochs + 1, 1), loss_list)
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.show()


if __name__ == "__main__":
    train(1)
