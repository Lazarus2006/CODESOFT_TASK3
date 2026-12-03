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

        self.encoder_att = nn.Linear(feature_dim, attention_dim)
        self.decoder_att = nn.Linear(hidden_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        encoder_projection: torch.Tensor,
        decoder_hidden: torch.Tensor
    ):
        decoder_projection = self.decoder_att(decoder_hidden).unsqueeze(1)

        scores = self.full_att(
            torch.tanh(encoder_projection + decoder_projection)
        ).squeeze(-1)

        attention_weights = torch.softmax(
            scores.float(),
            dim=1
        ).to(features.dtype)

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

        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        self.init_cell = nn.Linear(feature_dim, hidden_dim)

        self.lstm = nn.LSTM(
            input_size=embedding_dim + feature_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_dim + feature_dim, vocab_size)

    def initialise_states(self, features):

        mean_features = features.mean(dim=1)

        hidden = torch.tanh(self.init_hidden(mean_features)).unsqueeze(0)
        cell = torch.tanh(self.init_cell(mean_features)).unsqueeze(0)

        return hidden, cell

    def decode_step(self, features, projection, tokens, hidden, cell):

        context, weights = self.attention(features, projection, hidden[-1])

        word_embedding = self.embedding(tokens)

        lstm_input = torch.cat([word_embedding, context], dim=1).unsqueeze(1)

        lstm_output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))

        combined = torch.cat([lstm_output.squeeze(1), context], dim=1)

        return combined, hidden, cell, weights

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor
    ) -> torch.Tensor:

        features = features.float()

        hidden, cell = self.initialise_states(features)
        projection = self.attention.encoder_att(features)

        outputs = []

        for step in range(captions.size(1)):

            combined, hidden, cell, _ = self.decode_step(
                features,
                projection,
                captions[:, step],
                hidden,
                cell
            )

            outputs.append(self.fc(self.dropout(combined)))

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

        self.eval()

        features = features.float()

        batch_size = features.size(0)
        device = features.device

        hidden, cell = self.initialise_states(features)
        projection = self.attention.encoder_att(features)

        current_tokens = torch.full(
            (batch_size,),
            start_idx,
            dtype=torch.long,
            device=device
        )

        generated_words = [[] for _ in range(batch_size)]
        finished = [False] * batch_size

        for _ in range(max_length):

            combined, hidden, cell, _ = self.decode_step(
                features,
                projection,
                current_tokens,
                hidden,
                cell
            )

            next_tokens = self.fc(combined).argmax(dim=1)

            for index, token_id in enumerate(next_tokens.tolist()):

                if finished[index]:
                    continue

                if token_id == end_idx:
                    finished[index] = True
                    continue

                if token_id == pad_idx or token_id == start_idx:
                    continue

                generated_words[index].append(
                    idx2word.get(token_id, "<UNK>")
                )

            if all(finished):
                break

            current_tokens = next_tokens

            for index, is_finished in enumerate(finished):
                if is_finished:
                    current_tokens[index] = pad_idx

        return [" ".join(words) for words in generated_words]

    @staticmethod
    def banned_tokens(sequence, ngram):

        if ngram <= 1 or len(sequence) < ngram - 1:
            return set()

        prefix = tuple(sequence[len(sequence) - (ngram - 1):])

        banned = set()

        for index in range(len(sequence) - ngram + 1):
            if tuple(sequence[index:index + ngram - 1]) == prefix:
                banned.add(sequence[index + ngram - 1])

        return banned

    @torch.inference_mode()
    def beam_search(
        self,
        features: torch.Tensor,
        start_idx: int,
        end_idx: int,
        pad_idx: int,
        unk_idx=None,
        beam_size: int = 5,
        max_length: int = 40,
        length_alpha: float = 0.7,
        no_repeat_ngram: int = 3,
        min_length: int = 3
    ) -> list[int]:

        self.eval()

        negative_infinity = float("-inf")

        k = max(1, int(beam_size))
        device = features.device
        vocab_size = self.fc.out_features

        beam_features = features[:1].float().expand(k, -1, -1).contiguous()
        projection = self.attention.encoder_att(beam_features)
        hidden, cell = self.initialise_states(beam_features)

        tokens = torch.full((k,), start_idx, dtype=torch.long, device=device)

        scores = torch.full((k,), negative_infinity, device=device)
        scores[0] = 0.0

        sequences = [[] for _ in range(k)]
        finished = []

        for step in range(max_length):

            combined, hidden, cell, _ = self.decode_step(
                beam_features,
                projection,
                tokens,
                hidden,
                cell
            )

            log_probs = F.log_softmax(self.fc(combined).float(), dim=1)

            log_probs[:, pad_idx] = negative_infinity
            log_probs[:, start_idx] = negative_infinity

            if unk_idx is not None:
                log_probs[:, unk_idx] = negative_infinity

            if step < min_length:
                log_probs[:, end_idx] = negative_infinity

            if no_repeat_ngram > 1:
                for beam in range(k):
                    for token in self.banned_tokens(
                        sequences[beam],
                        no_repeat_ngram
                    ):
                        log_probs[beam, token] = negative_infinity

            total = (scores.unsqueeze(1) + log_probs).view(-1)

            top_scores, top_indices = total.topk(min(k * 2, total.numel()))

            top_scores = top_scores.tolist()
            beam_indices = (top_indices // vocab_size).tolist()
            word_indices = (top_indices % vocab_size).tolist()

            next_beams = []

            for score, beam, word in zip(top_scores, beam_indices, word_indices):

                if score == negative_infinity:
                    continue

                if word == end_idx:
                    length = max(len(sequences[beam]), 1)
                    finished.append(
                        (score / (length ** length_alpha), sequences[beam])
                    )
                    continue

                next_beams.append((score, beam, word))

                if len(next_beams) == k:
                    break

            if not next_beams:
                break

            while len(next_beams) < k:
                next_beams.append(
                    (negative_infinity, next_beams[0][1], next_beams[0][2])
                )

            order = torch.tensor(
                [beam for _, beam, _ in next_beams],
                dtype=torch.long,
                device=device
            )

            hidden = hidden[:, order].contiguous()
            cell = cell[:, order].contiguous()

            tokens = torch.tensor(
                [word for _, _, word in next_beams],
                dtype=torch.long,
                device=device
            )

            scores = torch.tensor(
                [score for score, _, _ in next_beams],
                dtype=torch.float,
                device=device
            )

            sequences = [
                sequences[beam] + [word]
                for _, beam, word in next_beams
            ]

            if len(finished) >= k:
                best_finished = max(score for score, _ in finished)
                best_alive = scores.max().item() / ((step + 1) ** length_alpha)

                if best_alive < best_finished:
                    break

        if not finished:
            for score, sequence in zip(scores.tolist(), sequences):
                if score != negative_infinity and sequence:
                    length = max(len(sequence), 1)
                    finished.append((score / (length ** length_alpha), sequence))

        if not finished:
            return []

        return max(finished, key=lambda item: item[0])[1]
