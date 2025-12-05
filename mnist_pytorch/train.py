import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import MNISTNet
import matplotlib.pyplot as plt
from tqdm import tqdm
import os


def train(model, device, train_loader, optimizer, epoch):
    """모델 학습 함수"""
    model.train()
    train_loss = 0
    correct = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = nn.functional.nll_loss(output, target)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

        # 진행 상황 업데이트
        pbar.set_postfix({'loss': loss.item()})

    train_loss /= len(train_loader)
    accuracy = 100. * correct / len(train_loader.dataset)
    return train_loss, accuracy


def test(model, device, test_loader):
    """모델 평가 함수"""
    model.eval()
    test_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += nn.functional.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)

    print(f'\nTest set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n')

    return test_loss, accuracy


def plot_results(train_losses, train_accs, test_losses, test_accs, epoch_num=None):
    """학습 결과 시각화 (실시간 업데이트)"""
    plt.clf()  # 이전 그래프 지우기
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = list(range(1, len(train_losses) + 1))

    # Loss 그래프
    ax1.plot(epochs, train_losses, 'b-o', label='Train Loss')
    ax1.plot(epochs, test_losses, 'r-o', label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy 그래프
    ax2.plot(epochs, train_accs, 'b-o', label='Train Accuracy')
    ax2.plot(epochs, test_accs, 'r-o', label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('training_results.png', dpi=100)

    if epoch_num is not None:
        print(f"Epoch {epoch_num} 그래프 업데이트 완료!")


def main():
    # 하이퍼파라미터 설정
    batch_size = 128  # 배치 크기 증가로 속도 향상
    test_batch_size = 1000
    epochs = 3  # 빠른 실행을 위해 에포크 수 감소
    learning_rate = 0.001
    seed = 42

    # 재현성을 위한 시드 설정
    torch.manual_seed(seed)

    # GPU 사용 가능 여부 확인
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 디바이스: {device}")

    # 데이터 전처리
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 평균과 표준편차
    ])

    # 데이터셋 로드
    print("데이터셋 다운로드 중...")
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)

    # 데이터 로더 생성
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

    # 모델 생성
    model = MNISTNet().to(device)
    print(f"\n모델 구조:\n{model}\n")

    # 옵티마이저 설정
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 학습 기록
    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    # 학습 시작
    print("학습 시작!\n")
    print("=" * 60)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train(model, device, train_loader, optimizer, epoch)
        test_loss, test_acc = test(model, device, test_loader)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        # 에포크 요약 출력
        print(f'Epoch {epoch}/{epochs} 완료:')
        print(f'   Train - Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%')
        print(f'   Test  - Loss: {test_loss:.4f}, Accuracy: {test_acc:.2f}%')

        # 각 에포크마다 그래프 업데이트
        plot_results(train_losses, train_accs, test_losses, test_accs, epoch)
        print("=" * 60)

    # 모델 저장
    torch.save(model.state_dict(), 'mnist_model.pth')
    print(f"\n모델이 'mnist_model.pth'로 저장되었습니다. (크기: {os.path.getsize('mnist_model.pth') / 1024:.1f} KB)")
    print(f"학습 그래프가 'training_results.png'로 저장되었습니다.")

    # 최종 결과 요약
    print(f"\n{'='*60}")
    print("학습 완료!")
    print(f"최종 테스트 정확도: {test_accs[-1]:.2f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
