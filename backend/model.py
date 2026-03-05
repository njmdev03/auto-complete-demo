import torch.nn as nn

class RNNModel(nn.Module):
    """
    Flexible RNN model for sequence prediction (next-token).
    Supports: vanilla RNN, LSTM, GRU
    """

    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=1, rnn_type='RNN', dropout=0.1):
        """
        Args:
            vocab_size (int): size of vocabulary
            embed_dim (int): dimension of embedding vectors
            hidden_dim (int): hidden state size
            num_layers (int): number of RNN layers
            rnn_type (str): 'RNN', 'LSTM', or 'GRU'
            dropout (float): dropout probability (between RNN layers)
        """
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type.upper()

        dropout_val = dropout if num_layers > 1 else 0

        if self.rnn_type == 'LSTM':
            self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout_val)
        elif self.rnn_type == 'GRU':
            self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout_val)
        elif self.rnn_type == 'RNN':
            self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, nonlinearity='tanh', dropout=dropout_val)
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        # Map hidden state to vocab logits
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        """
        Args:
            x: [batch, seq_length] input token IDs
            hidden: previous hidden state (optional)
        Returns:
            logits: [batch, seq_length, vocab_size]
            hidden: new hidden state
        """
        emb = self.embedding(x)             # [batch, seq_length, embed_dim]
        output, hidden = self.rnn(emb, hidden)
        logits = self.fc(output)            # [batch, seq_length, vocab_size]
        return logits, hidden
