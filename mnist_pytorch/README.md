# PyTorch MNIST 손글씨 숫자 인식

PyTorch를 사용한 MNIST 손글씨 숫자 인식 CNN 모델 구현

## 프로젝트 구조

```
mnist_pytorch/
├── model.py           # CNN 모델 정의
├── train.py           # 학습 및 평가 스크립트
├── requirements.txt   # 필요한 패키지 목록
└── README.md          # 프로젝트 설명
```

## 모델 구조

- 2개의 합성곱 레이어 (Conv2d)
- MaxPooling과 Dropout을 통한 정규화
- 2개의 완전 연결 레이어 (Fully Connected)
- 총 10개 클래스 분류 (숫자 0-9)

## 설치 방법

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
cd mnist_pytorch
python train.py
```

## 학습 과정

- 데이터셋: MNIST (자동 다운로드)
- 배치 크기: 64
- 에포크: 10
- 옵티마이저: Adam
- 학습률: 0.001

## 결과

학습이 완료되면 다음 파일들이 생성됩니다:

- `mnist_model.pth`: 학습된 모델 가중치
- `training_results.png`: 학습/테스트 손실 및 정확도 그래프
- `data/`: MNIST 데이터셋 (자동 다운로드)

## 예상 성능

약 10 에포크 학습 후 테스트 정확도 약 99% 달성 예상
