# -*- coding:utf-8 -*-
"""
开发时间：2024/8/8 14:13

@author:xd
"""
import torch
from torch import nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(ResBlock, self).__init__()
        self.stride = stride
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if self.stride == 1:
            x1 = x
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x2 = x
            return x1 + x2
        x1 = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x2 = x
        return x1 + x2


class ResNet18(nn.Module):
    def __init__(self, num_classes=1000):
        super(ResNet18, self).__init__()
        self.conv = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn = nn.BatchNorm2d(64)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.block1 = ResBlock(64, 64, 1)
        self.block2 = ResBlock(64, 64, 1)
        self.block3 = ResBlock(64, 128, 2)
        self.block4 = ResBlock(128, 128, 1)
        self.block5 = ResBlock(128, 256, 2)
        self.block6 = ResBlock(256, 256, 1)
        self.block7 = ResBlock(256, 512, 2)
        self.block8 = ResBlock(512, 512, 1)

        self.avg_pool = nn.AvgPool2d(7, 1)
        self.fc = nn.Linear(512, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.max_pool(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.softmax(x)
        return x


def test():
    model = ResNet18(num_classes=10)
    print(model)
    input = torch.zeros((1, 3, 224, 224))
    output = model(input)
    print(output)


if __name__ == "__main__":
    test()
