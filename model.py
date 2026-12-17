"""Shared model code for Describe-It (Omkar).

DescribeIt = image encoder (CNN / hybrid / ViT) + shared Transformer decoder + object-position head.

Forward signature (same for all 6 models):
    caption_logits, obj_logits = model(img, cap)
        img : (B, 3, 224, 224) float, normalized (straight from the dataloader)
        cap : (B, 60) long, <bos> ... <eos> <pad>... (straight from the dataloader)
        caption_logits : (B, 59, V)   predictions for cap[:, 1:]
        obj_logits     : (B, 80, 3)   raw logits (sigmoid -> probabilities)

Loss:     loss, parts = compute_loss(model, batch)      # caption CE + 0.5 * object BCE
Generate: tokens, obj_probs = model.generate(img)       # beam 3, no repeated 3-grams, min 20 tokens
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS, UNK = 0, 1, 2, 3
MAX_LEN = 60
D_MODEL = 384
N_HEADS = 6
N_LAYERS = 3
FF_DIM = 4 * D_MODEL
DROPOUT = 0.3
OBJ_WEIGHT = 0.5


# ----------------------------------------------------------------------------- decoder
class CaptionDecoder(nn.Module):
    """3-layer Transformer decoder (384 dim, 6 heads) with cross-attention over encoder tokens."""

    def __init__(self, vocab_size, d_enc, d_model=D_MODEL, n_heads=N_HEADS,
                 n_layers=N_LAYERS, ff_dim=FF_DIM, dropout=DROPOUT, max_len=MAX_LEN):
        super().__init__()
        self.mem_proj = nn.Sequential(nn.Linear(d_enc, d_model), nn.LayerNorm(d_model))
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.tok_emb.weight  # weight tying: fewer params, helps small data
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode_memory(self, enc_tokens):
        return self.mem_proj(enc_tokens)  # (B, N, 384)

    def forward(self, tokens, memory):
        """tokens (B,T) long, memory (B,N,384) -> logits (B,T,V)."""
        T = tokens.size(1)
        pos = torch.arange(T, device=tokens.device)
        x = self.drop(self.tok_emb(tokens) * math.sqrt(self.tok_emb.embedding_dim) + self.pos_emb(pos))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), 1)
        x = self.layers(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens.eq(PAD))
        return self.out(self.norm(x))


# ----------------------------------------------------------------------------- object head
class ObjPosHead(nn.Module):
    """Default object-position head: pooled encoder features -> (80, 3) logits.
    Suraj owns the final version; keep the same interface: forward(pooled (B, D_enc)) -> (B, 80, 3)."""

    def __init__(self, d_enc, n_cat=80, n_pos=3, hidden=512, dropout=DROPOUT):
        super().__init__()
        self.n_cat, self.n_pos = n_cat, n_pos
        self.net = nn.Sequential(nn.LayerNorm(d_enc), nn.Linear(d_enc, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_cat * n_pos))

    def forward(self, pooled):
        return self.net(pooled).view(-1, self.n_cat, self.n_pos)


# ----------------------------------------------------------------------------- full model
class DescribeIt(nn.Module):
    def __init__(self, encoder, d_enc, vocab_size, pool="mean", obj_head=None):
        """encoder: (B,3,224,224) -> (B,N,d_enc).  pool: 'mean' (CNN, hybrid) or 'cls' (ViT)."""
        super().__init__()
        assert pool in ("mean", "cls")
        self.encoder, self.pool = encoder, pool
        self.decoder = CaptionDecoder(vocab_size, d_enc)
        self.obj_head = obj_head if obj_head is not None else ObjPosHead(d_enc)

    def _pool(self, enc):
        return enc[:, 0] if self.pool == "cls" else enc.mean(1)

    def encode(self, img):
        enc = self.encoder(img)                                   # (B,N,d_enc)
        return self.decoder.encode_memory(enc), self.obj_head(self._pool(enc))

    def forward(self, img, cap):
        memory, obj_logits = self.encode(img)
        caption_logits = self.decoder(cap[:, :-1], memory)       # teacher forcing
        return caption_logits, obj_logits

    @torch.no_grad()
    def generate(self, img, beam=3, max_len=MAX_LEN, min_len=20, no_repeat_ngram=3,
                 length_alpha=0.7):
        """Returns (tokens list[list[int]] without <bos>/<eos>, obj_probs (B,80,3))."""
        memory, obj_logits = self.encode(img)
        return beam_search(self.decoder, memory, beam, max_len, min_len,
                           no_repeat_ngram, length_alpha), torch.sigmoid(obj_logits)


# ----------------------------------------------------------------------------- loss
def compute_loss(model, batch, obj_weight=OBJ_WEIGHT, label_smoothing=0.0):
    """batch = (img, cap, n, obj, image_id) from the dataloader, already on the device."""
    img, cap, _, obj, _ = batch
    caption_logits, obj_logits = model(img, cap)
    target = cap[:, 1:]
    cap_loss = F.cross_entropy(caption_logits.reshape(-1, caption_logits.size(-1)).float(),
                               target.reshape(-1), ignore_index=PAD,
                               label_smoothing=label_smoothing)
    obj_loss = F.binary_cross_entropy_with_logits(obj_logits.float(), obj.float())
    loss = cap_loss + obj_weight * obj_loss
    return loss, {"cap": cap_loss.item(), "obj": obj_loss.item()}


# ----------------------------------------------------------------------------- beam search
def _banned_tokens(seq, n):
    """Tokens that would complete an n-gram already present in seq (list of ints)."""
    if len(seq) < n - 1:
        return set()
    prefix = tuple(seq[len(seq) - (n - 1):])
    banned = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == prefix:
            banned.add(seq[i + n - 1])
    return banned


@torch.no_grad()
def beam_search(decoder, memory, beam=3, max_len=MAX_LEN, min_len=20, no_repeat_ngram=3,
                length_alpha=0.7):
    """Batched beam search. min_len counts generated words (not <bos>/<eos>).
    <unk>, <pad> and <bos> are never generated. Picks the best beam by score / length**alpha."""
    B, N, D = memory.shape
    K, dev = beam, memory.device
    mem = memory.unsqueeze(1).expand(B, K, N, D).reshape(B * K, N, D)
    seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=dev)
    scores = torch.zeros(B, K, device=dev)
    scores[:, 1:] = float("-inf")                                 # start from one beam
    finished = torch.zeros(B * K, dtype=torch.bool, device=dev)
    gen_len = torch.zeros(B * K, device=dev)                      # words generated so far

    for step in range(max_len - 1):
        logp = F.log_softmax(decoder(seqs, mem)[:, -1].float(), -1)   # (B*K, V)
        V = logp.size(-1)
        logp[:, [PAD, BOS, UNK]] = float("-inf")
        if step < min_len:
            logp[:, EOS] = float("-inf")
        if step == max_len - 2:                                   # last slot: force <eos>
            keep = logp[:, EOS].clone()
            logp[:] = float("-inf")
            logp[:, EOS] = keep
        if no_repeat_ngram:
            rows = seqs[:, 1:].tolist()                           # skip <bos>
            for r, seq in enumerate(rows):
                if not finished[r]:
                    banned = _banned_tokens(seq, no_repeat_ngram)
                    if banned:
                        logp[r, list(banned)] = float("-inf")
        # finished beams: only extend with <pad> at no cost
        logp[finished] = float("-inf")
        logp[finished, PAD] = 0.0

        cand = (scores.view(B * K, 1) + logp).view(B, K * V)
        top_scores, top_idx = cand.topk(K, dim=-1)                # (B,K)
        beam_idx = top_idx // V
        tok = top_idx % V
        src = (torch.arange(B, device=dev).unsqueeze(1) * K + beam_idx).view(-1)
        tok = tok.view(-1)
        seqs = torch.cat([seqs[src], tok.unsqueeze(1)], 1)
        prev_finished = finished[src]
        gen_len = gen_len[src] + (~prev_finished & tok.ne(EOS)).float()
        finished = prev_finished | tok.eq(EOS)
        scores = top_scores
        if bool(finished.all()):
            break

    norm = scores / gen_len.view(B, K).clamp(min=1).pow(length_alpha)
    norm = torch.where(torch.isfinite(norm), norm, torch.full_like(norm, float("-inf")))
    best = norm.argmax(-1)
    out = []
    for b in range(B):
        seq = seqs[b * K + best[b], 1:].tolist()
        words = []
        for t in seq:
            if t in (EOS, PAD):
                break
            words.append(t)
        out.append(words)
    return out


# ----------------------------------------------------------------------------- helpers
def count_params(module):
    return sum(p.numel() for p in module.parameters()) / 1e6


def decode_tokens(tokens, itos):
    """list[int] -> string, with no space before punctuation."""
    text = ""
    for t in tokens:
        w = itos[t]
        text += w if w in ".,!?;:" or not text else " " + w
    return text
