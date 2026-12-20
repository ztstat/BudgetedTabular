"""Constrained causal rows on a single GPU. No remote model code or API."""

from time import perf_counter as clock

import torch

from .records import CLASSES, C, cell, three


def sync():
    torch.cuda.synchronize()
    return clock()


class Decoder:
    def __init__(self, model, grammar, train):
        self.net, self.g = model.eval(), grammar
        self.pool = [
            [(CLASSES.index(r.class_name), int(r.age)) for r in cell(three(train), i).itertuples()]
            for i in range(4)
        ]
        if not all(self.pool):
            raise ValueError("Empty hybrid group")
        self.device = next(model.parameters()).device
        self.classes, self.yesno, self.digits = map(
            self.gpu, [grammar.classes, grammar.labels, grammar.digits]
        )

    def gpu(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.long)

    def step(self, x, kv=None, mask=None):
        kw = {}
        if mask is not None:
            kw.update(
                attention_mask=mask, position_ids=(mask.cumsum(1) - 1).clamp_min(0)[:, -x.size(1) :]
            )
        v = self.net(input_ids=x, past_key_values=kv, use_cache=True, logits_to_keep=1, **kw)
        return v.logits[:, -1].float(), v.past_key_values

    def append(self, column, suffix):
        return torch.cat([column[:, None], self.gpu(suffix)[None].expand(len(column), -1)], dim=1)

    @staticmethod
    def cat(logits):
        return torch.multinomial(logits.softmax(-1), 1).squeeze(1)

    def header(self, family, requests, rng):
        g = self.g
        idx = self.gpu(requests)
        context = self.gpu(g.contexts)[idx // 2]
        y = idx % 2
        p_yes = mass = [None] * len(requests)
        if family == "H":
            pairs = [self.pool[i][rng.integers(len(self.pool[i]))] for i in requests]
            cl, age = self.gpu(pairs).T
        else:
            if family == "B":
                out, kv = self.step(context)
                z = out[:, self.yesno]
                y = self.cat(z)
                p_yes = z.softmax(-1)[:, 1].tolist()
                out, kv = self.step(self.append(self.yesno[y], g.to_class), kv)
            else:
                if family != "D":
                    raise ValueError("Unknown generator")
                out, kv = self.step(torch.cat([context, self.append(self.yesno[y], g.to_class)], 1))
            cls_logits = out[:, self.classes]
            legal = (idx[:, None] < 2) == (self.classes[None, :] == self.classes[0])
            mass = (cls_logits.softmax(-1) * legal).sum(-1).tolist()
            cl = self.cat(cls_logits.masked_fill(~legal, -torch.inf))
            out, kv = self.step(self.append(self.classes[cl], g.to_age), kv)
            tens = 1 + self.cat(out[:, self.digits[1:]])
            out, kv = self.step(self.digits[tens, None], kv)
            un = out[:, self.digits]
            un[tens == 1, :8] = -torch.inf
            age = tens * 10 + self.cat(un)
        prefix = torch.cat(
            [
                context,
                self.append(self.yesno[y], g.to_class),
                self.append(self.classes[cl], g.to_age),
                self.digits[(age // 10)][:, None],
                self.append(self.digits[age % 10], g.to_title),
            ],
            dim=1,
        )
        meta = torch.stack([idx, idx // 2 * 2 + y, cl, age], 1).tolist()
        rows = [
            {"request": r, "group": i, "cls": c, "age": a, "rating": 3, "legal_mass": m, "p_yes": p}
            for (r, i, c, a), m, p in zip(meta, mass, p_yes)
        ]
        return prefix.tolist(), rows

    def text(self, contexts, cap):
        """Run a fixed number of slots for the batch. Ignore output after the first terminator."""
        g = self.g
        n, width = len(contexts), max(map(len, contexts))
        x = self.gpu([[g.bos] * (width - len(a)) + a for a in contexts])
        mask = self.gpu([[0] * (width - len(a)) + [1] * len(a) for a in contexts])
        mask = torch.cat([mask, mask.new_ones(n, cap)], 1)
        kv, all_ids = None, []
        for j in range(cap):
            z, kv = self.step(x, kv, mask[:, : width + j])
            # Only ordinary text, end-of-text and im_end. Block im_start and unused padded vocabulary.
            z[:, g.bos + 1 : g.eos] = -torch.inf
            vals, top = z[:, : g.eos + 1].topk(C["top_k"], dim=1)
            x = top.gather(1, self.cat(vals / C["temp"])[:, None])
            all_ids.append(x)
        draws = torch.cat(all_ids, 1).tolist()
        out = []
        for seq in draws:
            for j, token in enumerate(seq):
                if token in (g.eos, g.bos) or "\n" in g.t.decode([token]):
                    break
            raw = seq[: j + 1]
            txt = g.t.decode(raw).split("\n")[0].strip()
            out.append((txt, raw))
        return out, n * (width + cap - 1)

    @torch.inference_mode()
    def produce(self, family, requests, rng):
        t0 = sync()
        prefix, rows = self.header(family, requests, rng)
        t1 = sync()
        titles, t_in = self.text(prefix, C["title"])
        body_ctx = [
            p + self.g.ids(" " + title) + self.g.to_body for p, (title, _) in zip(prefix, titles)
        ]
        t2 = sync()
        reviews, b_in = self.text(body_ctx, C["body"])
        for row, (title, tid), (body, bid) in zip(rows, titles, reviews):
            row.update(title=title, title_ids=tid, body=body, body_ids=bid)
        t3 = sync()
        return rows, {
            "header_s": t1 - t0,
            "title_s": t2 - t1,
            "body_s": t3 - t2,
            "segment_inputs": t_in + b_in,
            "text_slots": len(rows) * (C["title"] + C["body"]),
            "text_draws_kept": sum(len(r["title_ids"]) + len(r["body_ids"]) for r in rows),
        }
