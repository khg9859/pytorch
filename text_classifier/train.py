import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from model import SentimentLSTM
import matplotlib.pyplot as plt
import re
from collections import Counter


# 간단한 샘플 데이터 (실제로는 더 큰 데이터셋 사용)
SAMPLE_DATA = [
    # 긍정 리뷰
    ("This movie is great and I really enjoyed it", 1),
    ("Excellent film with amazing performances", 1),
    ("Wonderful story and great acting", 1),
    ("I loved this movie so much", 1),
    ("Best film I have seen in years", 1),
    ("Amazing cinematography and storytelling", 1),
    ("Brilliant performance by all actors", 1),
    ("Fantastic movie with great plot", 1),
    ("Superb direction and excellent screenplay", 1),
    ("Outstanding film worth watching", 1),
    # 부정 리뷰
    ("This movie is terrible and boring", 0),
    ("Awful film with poor acting", 0),
    ("Horrible story and bad performances", 0),
    ("I hated this movie completely", 0),
    ("Worst film I have ever seen", 0),
    ("Terrible cinematography and weak story", 0),
    ("Poor performance by actors", 0),
    ("Bad movie with awful plot", 0),
    ("Disappointing direction and weak screenplay", 0),
    ("Dreadful film not worth watching", 0),
]


def simple_tokenizer(text):
    """간단한 토크나이저"""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.split()


def build_vocab(texts, min_freq=1):
    """어휘 사전 구축"""
    counter = Counter()
    for text in texts:
        tokens = simple_tokenizer(text)
        counter.update(tokens)

    vocab = {'<pad>': 0, '<unk>': 1}
    idx = 2
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = idx
            idx += 1

    return vocab


class TextDataset(Dataset):
    """텍스트 데이터셋"""

    def __init__(self, data, vocab, max_length=20):
        self.data = data
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text, label = self.data[idx]

        # 토큰화
        tokens = simple_tokenizer(text)[:self.max_length]

        # 인덱스로 변환
        indices = [self.vocab.get(token, self.vocab['<unk>'])
                   for token in tokens]

        # 패딩
        if len(indices) < self.max_length:
            indices += [self.vocab['<pad>']] * (self.max_length - len(indices))

        return torch.tensor(indices), torch.tensor(label, dtype=torch.float)


def train_epoch(model, dataloader, optimizer, criterion, device):
    """한 에포크 학습"""
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for batch_text, batch_label in dataloader:
        batch_text = batch_text.to(device)
        batch_label = batch_label.to(device)

        optimizer.zero_grad()

        predictions = model(batch_text).squeeze(1)
        loss = criterion(predictions, batch_label)

        acc = binary_accuracy(predictions, batch_label)

        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_acc += acc.item()

    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """모델 평가"""
    model.eval()
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for batch_text, batch_label in dataloader:
            batch_text = batch_text.to(device)
            batch_label = batch_label.to(device)

            predictions = model(batch_text).squeeze(1)
            loss = criterion(predictions, batch_label)
            acc = binary_accuracy(predictions, batch_label)

            epoch_loss += loss.item()
            epoch_acc += acc.item()

    return epoch_loss / len(dataloader), epoch_acc / len(dataloader)


def binary_accuracy(preds, y):
    """이진 분류 정확도 계산"""
    rounded_preds = torch.round(torch.sigmoid(preds))
    correct = (rounded_preds == y).float()
    acc = correct.sum() / len(correct)
    return acc


def plot_results(train_losses, train_accs, valid_losses, valid_accs):
    """학습 결과 시각화"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(train_losses) + 1)

    # Loss 그래프
    ax1.plot(epochs, train_losses, 'b-o', label='Train Loss')
    ax1.plot(epochs, valid_losses, 'r-o', label='Valid Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    # Accuracy 그래프
    ax2.plot(epochs, train_accs, 'b-o', label='Train Accuracy')
    ax2.plot(epochs, valid_accs, 'r-o', label='Valid Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('sentiment_results.png', dpi=100)
    print("학습 결과 그래프가 'sentiment_results.png'로 저장되었습니다.")


def main():
    # 하이퍼파라미터
    EMBEDDING_DIM = 50
    HIDDEN_DIM = 128
    OUTPUT_DIM = 1
    N_LAYERS = 2
    DROPOUT = 0.5
    BATCH_SIZE = 4
    N_EPOCHS = 50
    MAX_LENGTH = 20
    LEARNING_RATE = 0.001

    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 디바이스: {device}\n")

    # 어휘 사전 구축
    print("어휘 사전 구축 중...")
    texts = [text for text, _ in SAMPLE_DATA]
    vocab = build_vocab(texts, min_freq=1)
    print(f"어휘 크기: {len(vocab)}\n")

    # 데이터 분할 (80% 학습, 20% 검증)
    split_idx = int(len(SAMPLE_DATA) * 0.8)
    train_data = SAMPLE_DATA[:split_idx]
    valid_data = SAMPLE_DATA[split_idx:]

    # 데이터셋 생성
    train_dataset = TextDataset(train_data, vocab, MAX_LENGTH)
    valid_dataset = TextDataset(valid_data, vocab, MAX_LENGTH)

    # 데이터로더
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE)

    # 모델 생성
    model = SentimentLSTM(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        n_layers=N_LAYERS,
        dropout=DROPOUT
    ).to(device)

    print(f"모델 구조:\n{model}\n")

    # 옵티마이저와 손실 함수
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss().to(device)

    # 학습 기록
    train_losses, train_accs = [], []
    valid_losses, valid_accs = [], []

    # 학습 시작
    print("학습 시작!\n")
    print("=" * 60)

    for epoch in range(N_EPOCHS):
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device)
        valid_loss, valid_acc = evaluate(
            model, valid_loader, criterion, device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        valid_losses.append(valid_loss)
        valid_accs.append(valid_acc)

        if (epoch + 1) % 10 == 0:
            print(f'\nEpoch {epoch+1}/{N_EPOCHS}:')
            print(
                f'  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%')
            print(
                f'  Valid Loss: {valid_loss:.4f} | Valid Acc: {valid_acc*100:.2f}%')
            print("=" * 60)

    # 모델 저장
    torch.save(model.state_dict(), 'sentiment_model.pth')
    print(f"\n모델이 'sentiment_model.pth'로 저장되었습니다.")

    # 결과 시각화
    plot_results(train_losses, train_accs, valid_losses, valid_accs)

    print(f"\n{'='*60}")
    print("학습 완료!")
    print(f"최종 검증 정확도: {valid_accs[-1]*100:.2f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
