import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveAttention(nn.Module):

    def __init__(
        self,
        feature_dim=2048,
        hidden_dim=512,
        attention_dim=512
    ):
        super().__init__()

        self.encoder_att = nn.Linear(
            feature_dim,
            attention_dim
        )

        self.decoder_att = nn.Linear(
            hidden_dim,
            attention_dim
        )

        self.full_att = nn.Linear(
            attention_dim,
            1
        )

    def forward(
        self,
        features: torch.Tensor,
        encoder_projection: torch.Tensor,
        decoder_hidden: torch.Tensor
    ):
        """
        features:
            [B, 49, 2048]

        encoder_projection:
            [B, 49, 512]

        decoder_hidden:
            [B, 512]

        Returns:
            context: [B, 2048]
            attention_weights: [B, 49]
        """

        decoder_projection = self.decoder_att(
            decoder_hidden
        ).unsqueeze(1)

        # Combine information from image regions and decoder state.

        # Calculate an attention score for every image region.
        scores = self.full_att(torch.tanh(encoder_projection + decoder_projection)).squeeze(-1)
        attention_weights = torch.softmax(scores.float(),dim=1).to(features.dtype)

        context = (features * attention_weights.unsqueeze(-1)).sum(dim=1)

        return context, attention_weights


class AttentionCaptioner(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        pad_idx: int,
        feature_dim=2048,
        embedding_dim=256,
        hidden_dim=512,
        attention_dim=512,
        dropout=0.4
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=pad_idx
        )

        self.attention = AdditiveAttention(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            attention_dim=attention_dim
        )

        # Initialise the LSTM states using the average image features.
        self.init_hidden = nn.Linear(
            feature_dim,
            hidden_dim
        )

        self.init_cell = nn.Linear(
            feature_dim,
            hidden_dim
        )

        # Every LSTM input combines a word embedding and image context.
        self.lstm = nn.LSTM(
            input_size=embedding_dim + feature_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        # Predict a word using the LSTM output and image context.
        self.fc = nn.Linear(
            hidden_dim + feature_dim,
            vocab_size
        )

    def initialise_states(self, features):
    
        mean_features = features.mean(dim=1)
    
        hidden = torch.tanh(
            self.init_hidden(mean_features)
        ).unsqueeze(0)
    
        cell = torch.tanh(
            self.init_cell(mean_features)
        ).unsqueeze(0)
    
        return hidden, cell

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor
    ) -> torch.Tensor:
        """
        Training-style forward pass.

        features:
            [B, 49, 2048]

        captions:
            [B, sequence_length]

        Returns:
            logits: [B, sequence_length, vocab_size]
        """

        features = features.float()

        hidden, cell = self.initialise_states(features)

        encoder_projection = self.attention.encoder_att(
            features
        )

        outputs = []

        for step in range(captions.size(1)):

            # Look at the image using the previous decoder state.
            context, _ = self.attention(
                features,
                encoder_projection,
                hidden[-1]
            )

            # Embed the current input word.
            word_embedding = self.embedding(
                captions[:, step]
            )

            # Combine word embedding and visual context.
            lstm_input = torch.cat(
                [word_embedding, context],
                dim=1
            ).unsqueeze(1)

            lstm_output, (hidden, cell) = self.lstm(
                lstm_input,
                (hidden, cell)
            )

            # Combine decoder output and visual context.
            combined = torch.cat(
                [lstm_output.squeeze(1), context],
                dim=1
            )

            logits = self.fc(
                self.dropout(combined)
            )

            outputs.append(logits)

        return torch.stack(outputs, dim=1)

    @torch.inference_mode()
    def generate(
        self,
        features: torch.Tensor,
        idx2word: dict,
        start_idx: int,
        end_idx: int,
        pad_idx: int,
        max_length: int = 40
    ) -> list[str]:
        """
        Greedy caption generation.

        This implementation supports a batch of images and returns
        one caption string per image.
        """

        self.eval()

        features = features.float()

        batch_size = features.size(0)
        device = features.device

        hidden, cell = self.initialise_states(features)

        encoder_projection = self.attention.encoder_att(
            features
        )

        current_tokens = torch.full(
            (batch_size,),
            start_idx,
            dtype=torch.long,
            device=device
        )

        generated_words = [[] for _ in range(batch_size)]

        finished = [False] * batch_size

        for _ in range(max_length):

            context, _ = self.attention(
                features,
                encoder_projection,
                hidden[-1]
            )

            word_embedding = self.embedding(current_tokens)

            lstm_input = torch.cat(
                [word_embedding, context],
                dim=1
            ).unsqueeze(1)

            lstm_output, (hidden, cell) = self.lstm(
                lstm_input,
                (hidden, cell)
            )

            combined = torch.cat(
                [lstm_output.squeeze(1), context],
                dim=1
            )

            logits = self.fc(combined)

            next_tokens = logits.argmax(dim=1)

            next_token_ids = next_tokens.tolist()

            for index, token_id in enumerate(next_token_ids):

                if finished[index]:
                    continue

                if token_id == end_idx:
                    finished[index] = True
                    continue

                if token_id == pad_idx or token_id == start_idx:
                    continue

                word = idx2word.get(token_id, "<UNK>")
                generated_words[index].append(word)

            if all(finished):
                break

            current_tokens = next_tokens

            # Already-finished sequences receive PAD on subsequent steps.
            for index, is_finished in enumerate(finished):
                if is_finished:
                    current_tokens[index] = pad_idx

        return [
            " ".join(words)
            for words in generated_words
        ]