# PyTorch 텍스트 분류기 (감정 분석)

양방향 LSTM을 사용한 IMDB 영화 리뷰 감정 분석 (긍정/부정)

## 프로젝트 구조

```
text_classifier/
├── model.py           # LSTM 모델 정의
├── train.py           # 학습 스크립트
├── requirements.txt   # 필요한 패키지
└── README.md          # 프로젝트 설명
```

## 모델 구조

- **Embedding Layer**: 단어를 벡터로 변환
- **Bidirectional LSTM**: 양방향으로 문맥 이해
  - 2개 레이어
  - Hidden dimension: 256
- **Fully Connected Layer**: 최종 분류

## 주요 개념

### RNN (Recurrent Neural Network)
- 순차 데이터(텍스트, 시계열)를 처리하는 신경망
- 이전 타임스텝의 정보를 현재 타임스텝에 전달

### LSTM (Long Short-Term Memory)
- RNN의 장기 의존성 문제 해결
- 중요한 정보를 선택적으로 기억/망각

### 양방향 LSTM
- 문장을 앞에서 뒤로, 뒤에서 앞으로 동시에 처리
- 문맥을 더 잘 이해

## 설치 방법

```bash
pip install -r requirements.txt
```

## 실행 방법

```bash
cd text_classifier
python train.py
```

## 데이터셋

- **IMDB Movie Reviews** (자동 다운로드)
- 영화 리뷰 50,000개 (긍정/부정)
- 훈련: 25,000개
- 테스트: 25,000개

## 학습 과정

- 에포크: 3
- 배치 크기: 64
- 최대 시퀀스 길이: 256
- 옵티마이저: Adam
- 학습률: 0.001

## 결과

- `sentiment_model.pth`: 학습된 모델
- `sentiment_results.png`: 학습/검증 손실 및 정확도 그래프

## 예상 성능

약 3 에포크 후 검증 정확도 약 85% 달성 예상
