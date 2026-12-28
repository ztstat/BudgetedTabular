"""Native segment encodings for Direct requests. No chat wrapper or remote model code."""

from pathlib import Path

import torch
from tokenizers import Tokenizer

from ...io import check, read
from ..decode import Decoder
from ..records import C, CLASSES, DEPTS, Grammar


class Native(Grammar):
    def __init__(self, base, key):
        self.t = Tokenizer.from_file(str(Path(base) / "tokenizer.json"))
        cfg = read(base / "config.json")
        gen = read(base / "generation_config.json")
        self.bos = cfg.get("bos_token_id")
        self.eos = cfg["eos_token_id"]
        if isinstance(self.eos, list):
            self.eos = self.eos[0]
        if self.bos is None:
            self.bos = self.eos
        if key in ("q7", "q05"):
            self.bos, self.eos = self.one("<|endoftext|>"), self.one("<|im_end|>")
        stop = gen.get("eos_token_id", self.eos)
        self.stop = set(stop if isinstance(stop, list) else [stop]) | {self.eos}
        if key in ("q7", "q05"):
            self.stop.add(self.bos)
        vocab = set(self.t.get_vocab().values())
        special = {k for k, v in self.t.get_added_tokens_decoder().items() if v.special}
        # Some control tokens are registered as ordinary added tokens by these exporters.
        if key in ("q7", "q05", "olmo"):
            special.update(self.t.get_added_tokens_decoder())
        special.add(self.bos)
        for k in ("pad_token_id", "unk_token_id"):
            special.add(cfg.get(k))
        check(self.stop <= vocab and self.bos in vocab, "Invalid boundary symbols")
        self.allowed = sorted((vocab - special) | self.stop)
        check(max(self.allowed) < cfg["vocab_size"], "Text vocabulary exceeds output head")
        self.labels = [self.ids(" " + label) for label in ("No", "Yes")]
        self.classes = [self.ids(" " + code) for code in "ABCDE"]
        self.ages = [self.ids(str(age)) for age in range(18, 100)]
        self.to_class = self.ids("\nClass:")
        self.to_age = self.ids("\nAge: ")
        self.to_title = self.ids("\nTitle:")
        self.to_body = self.ids("\nReview:")
        for options in (self.labels, self.classes, self.ages):
            check(all(options) and len(set(map(tuple, options))) == len(options), "Ambiguous labels")
            check(not any(a == b[:len(a)] for a in options for b in options if a != b),
                  "Non-prefix-free field")

    def context(self, dept, rating):
        return [self.bos] + self.ids(f"Department: {dept}\nRating: {rating}/5\nRecommended:")

    def encode(self, r):
        x = self.context(r.department_name, int(r.rating))
        check(18 <= int(r.age) <= 99, "Invalid age")
        fields = (self.labels[int(r.recommended_ind)] + self.to_class
                  + self.classes[CLASSES.index(r.class_name)] + self.to_age
                  + self.ages[int(r.age) - 18] + self.to_title)
        title = self.ids(" " + r.title)[:C["title"]]
        body = (self.ids(" " + r.review_text) + [self.eos])[:C["body"]]
        target = fields + title + self.to_body + body
        return x + target, [-100] * len(x) + target


class Direct(Decoder):
    def __init__(self, model, grammar):
        self.net, self.g = model.eval(), grammar
        self.device = next(model.parameters()).device
        self.blocked = torch.ones(model.config.vocab_size, device=self.device, dtype=torch.bool)
        self.blocked[grammar.allowed] = False

    def padded(self, contexts):
        width = max(map(len, contexts))
        ids = self.gpu([[self.g.bos] * (width - len(x)) + x for x in contexts])
        mask = self.gpu([[0] * (width - len(x)) + [1] * len(x) for x in contexts])
        return ids, mask

    def field(self, contexts, choices, legal):
        """Sample each legal token conditionally until its prefix identifies a complete field."""
        options = [list(row) for row in legal]
        for d in range(max(map(len, choices))):
            active = [i for i, row in enumerate(options) if d < len(choices[row[0]])]
            if not active:
                break
            x, mask = self.padded([contexts[i] for i in active])
            logits, _ = self.step(x, mask=mask)
            tokens = [sorted({choices[k][d] for k in options[i]}) for i in active]
            size = max(map(len, tokens))
            ids = self.gpu([t + [-1] * (size - len(t)) for t in tokens])
            weights = logits.gather(1, ids.clamp_min(0)).masked_fill(ids < 0, -torch.inf)
            picked = ids.gather(1, self.cat(weights)[:, None]).flatten().tolist()
            for i, token in zip(active, picked):
                contexts[i].append(token)
                options[i] = [k for k in options[i] if choices[k][d] == token]
        check(all(len(opt) == 1 for opt in options), "Ambiguous constrained field")
        return [opt[0] for opt in options]

    def header(self, family, requests, rng):
        check(family == "D", "Direct requests only")
        g = self.g
        ctx = [g.context(DEPTS[i // 2], 3) + g.labels[i % 2] + g.to_class for i in requests]
        cls = self.field(ctx, g.classes, [[0] if i < 2 else [1, 2, 3, 4] for i in requests])
        ctx = [x + g.to_age for x in ctx]
        age = self.field(ctx, g.ages, [range(82)] * len(ctx))
        rows = [dict(request=i, group=i, cls=c, age=a + 18, rating=3)
                for i, c, a in zip(requests, cls, age)]
        return [x + g.to_title for x in ctx], rows

    def text(self, contexts, cap):
        x, mask = self.padded(contexts)
        n, width = x.shape
        mask = torch.cat([mask, mask.new_ones(n, cap)], 1)
        kv, draws = None, []
        for j in range(cap):
            z, kv = self.step(x, kv, mask[:, :width + j])
            vals, ids = z.masked_fill_(self.blocked, -torch.inf).topk(C["top_k"], dim=1)
            x = ids.gather(1, self.cat(vals / C["temp"])[:, None])
            draws.append(x)
        out = []
        for seq in torch.cat(draws, dim=1).tolist():
            for j, token in enumerate(seq):
                if token in self.g.stop or "\n" in self.g.t.decode([token]):
                    break
            raw = seq[:j + 1]
            text = self.g.t.decode(raw[:-1] if raw[-1] in self.g.stop else raw)
            out.append((text.split("\n")[0].strip(), raw))
        return out, n * (width + cap - 1)
