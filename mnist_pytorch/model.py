import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTNet(nn.Module):
    """MNIST 손글씨 숫자 인식을 위한 CNN 모델"""

    def __init__(self):
        super(MNISTNet, self).__init__()
        # 첫 번째 합성곱 레이어: 1채널 -> 32채널
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 두 번째 합성곱 레이어: 32채널 -> 64채널
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)

        # 드롭아웃으로 과적합 방지
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # 완전 연결 레이어
        # 28x28 이미지 -> MaxPool2d 두 번 적용 후 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 10개 클래스 (0-9 숫자)

    def forward(self, x):
        # 첫 번째 합성곱 블록
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)

        # 두 번째 합성곱 블록
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)

        # Flatten
        x = torch.flatten(x, 1)

        # 완전 연결 레이어
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)

        # 로그 소프트맥스 (NLLLoss와 함께 사용)
        output = F.log_softmax(x, dim=1)
        return output
