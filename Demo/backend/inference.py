import re
import unicodedata as ud
from pathlib import Path
from functools import lru_cache

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

PAD, BOS, EOS, UNK = range(4)
MODEL_NAME = "ATAR-BiLSTM"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "bilstm" / "model.pt"
BEAMS = 4
MAX_NEW_CHARS = 32

class ATAR(nn.Module):
    def __init__(self, variant, source_size, target_size, embedding_size, hidden_size, dropout):
        super().__init__()
        self.source_embedding = nn.Embedding(source_size, embedding_size, padding_idx=PAD)
        self.target_embedding = nn.Embedding(target_size, embedding_size, padding_idx=PAD)
        self.bidirectional = (
            nn.LSTM(embedding_size, hidden_size, batch_first=True, bidirectional=True)
            if variant == "atar_bilstm" else None
        )
        encoder_size = 2 * hidden_size if self.bidirectional is not None else embedding_size
        self.encoder = nn.LSTM(encoder_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.context_projection = nn.Linear(2 * hidden_size, hidden_size)
        self.classifier = nn.Linear(hidden_size, target_size)

    def encode(self, source, lengths):
        embedded = self.source_embedding(source)
        if self.bidirectional is not None:
            packed = pack_padded_sequence(embedded, lengths, batch_first=True, enforce_sorted=False)
            packed, _ = self.bidirectional(packed)
            embedded, _ = pad_packed_sequence(packed, batch_first=True, total_length=source.shape[1])
        states, _ = self.encoder(embedded)
        states = self.dropout(states)
        final_positions = (lengths - 1).to(source.device)
        last = states[torch.arange(source.shape[0], device=source.device), final_positions]
        initial = last.unsqueeze(0).contiguous()
        return states, source.ne(PAD), (initial, initial)

    def attend(self, decoder_states, encoder_states, source_mask):
        decoder_states = self.dropout(decoder_states)
        scores = decoder_states @ encoder_states.transpose(1, 2)
        weights = scores.masked_fill(~source_mask[:, None, :], float("-inf")).softmax(dim=-1)
        context = weights @ encoder_states
        return self.classifier(torch.tanh(self.context_projection(torch.cat([context, decoder_states], dim=-1))))

    def forward(self, source, lengths, decoder_input):
        encoder_states, mask, initial = self.encode(source, lengths)
        decoder_states, _ = self.decoder(self.target_embedding(decoder_input), initial)
        return self.attend(decoder_states, encoder_states, mask)

    @torch.inference_mode()
    def generate(self, source, lengths, beams, limit):
        encoder_states, mask, initial = self.encode(source, lengths)
        batch = source.shape[0]
        device = source.device
        encoder_states = encoder_states.repeat_interleave(beams, dim=0)
        mask = mask.repeat_interleave(beams, dim=0)
        state = tuple(value.repeat_interleave(beams, dim=1) for value in initial)
        scores = torch.full((batch, beams), float("-inf"), device=device)
        scores[:, 0] = 0
        finished = torch.zeros((batch, beams), dtype=torch.bool, device=device)
        sequences = torch.full((batch, beams, 1), BOS, dtype=torch.long, device=device)
        offsets = (torch.arange(batch, device=device) * beams).unsqueeze(1)

        for _ in range(limit):
            token = sequences[:, :, -1].reshape(batch * beams, 1)
            decoder_states, next_state = self.decoder(self.target_embedding(token), state)
            logits = self.attend(decoder_states, encoder_states, mask).squeeze(1)
            log_prob = logits.log_softmax(dim=-1).reshape(batch, beams, -1)
            log_prob[:, :, PAD] = float("-inf")
            log_prob[:, :, BOS] = float("-inf")
            log_prob.masked_fill_(finished.unsqueeze(-1), float("-inf"))
            log_prob[:, :, EOS].masked_fill_(finished, 0)
            vocab_size = logits.shape[-1]
            scores, indices = (scores.unsqueeze(-1) + log_prob).flatten(1).topk(beams, dim=1)
            parent = indices // vocab_size
            next_token = indices % vocab_size
            sequences = torch.cat([
                sequences.gather(1, parent.unsqueeze(-1).expand(-1, -1, sequences.shape[-1])),
                next_token.unsqueeze(-1),
            ], dim=-1)
            finished = finished.gather(1, parent) | next_token.eq(EOS)
            flat_parent = (parent + offsets).reshape(-1)
            state = tuple(value.index_select(1, flat_parent) for value in next_state)
            if finished.all().item():
                break

        return sequences[:, 0, 1:], finished[:, 0]



@lru_cache(maxsize=1)
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = ATAR(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    return model, {c: i for i, c in enumerate(checkpoint["source_vocab"])}, checkpoint["target_vocab"]


def decode(tokens, vocabulary):
    chars = []
    for token in tokens:
        if token == EOS:
            break
        if token == UNK:
            chars.append("\ufffd")
        elif token >= 4:
            chars.append(vocabulary[token])
    return "".join(chars)


@torch.inference_mode()
def transliterate_sentence(text):
    model, source_ids, target_vocab = load_model()
    matches = [m for m in re.finditer(r"[a-zA-Z0-9']+", text)
               if any(c.isalpha() for c in m.group())]
    if not matches:
        return text
    words = [ud.normalize("NFC", m.group().lower()).strip() for m in matches]
    encoded = [torch.tensor([source_ids.get(c, UNK) for c in word] + [EOS], dtype=torch.long) for word in words]
    lengths = torch.tensor([len(row) for row in encoded])
    source = pad_sequence(encoded, batch_first=True, padding_value=PAD)
    ids, _ = model.generate(source, lengths, BEAMS, MAX_NEW_CHARS)
    predictions = [decode(row, target_vocab) for row in ids.tolist()]
    parts, cursor = [], 0
    for match, prediction in zip(matches, predictions):
        parts.extend([text[cursor:match.start()], prediction])
        cursor = match.end()
    parts.append(text[cursor:])
    return "".join(parts)
