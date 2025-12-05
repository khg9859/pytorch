import torch
import torch.nn as nn


class SentimentLSTM(nn.Module):
    """감정 분석을 위한 LSTM 모델"""

    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, dropout):
        super(SentimentLSTM, self).__init__()

        # 단어 임베딩 레이어
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # LSTM 레이어
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=n_layers,
            bidirectional=True,  # 양방향 LSTM
            dropout=dropout if n_layers > 1 else 0,
            batch_first=True
        )

        # 완전 연결 레이어
        self.fc = nn.Linear(hidden_dim * 2, output_dim)  # *2: 양방향

        # 드롭아웃
        self.dropout = nn.Dropout(dropout)

    def forward(self, text):
        # text shape: [batch_size, seq_len]

        # 임베딩
        embedded = self.dropout(self.embedding(text))
        # embedded shape: [batch_size, seq_len, embedding_dim]

        # LSTM
        output, (hidden, cell) = self.lstm(embedded)
        # output shape: [batch_size, seq_len, hidden_dim*2]
        # hidden shape: [n_layers*2, batch_size, hidden_dim]

        # 마지막 타임스텝의 출력 사용
        # 양방향이므로 forward와 backward를 연결
        hidden_forward = hidden[-2]
        hidden_backward = hidden[-1]
        hidden_concat = torch.cat((hidden_forward, hidden_backward), dim=1)
        # hidden_concat shape: [batch_size, hidden_dim*2]

        # 드롭아웃 적용
        hidden_concat = self.dropout(hidden_concat)

        # 최종 출력
        output = self.fc(hidden_concat)
        # output shape: [batch_size, output_dim]

        return output
