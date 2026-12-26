"""Text for fitting the latent maps that is not only prose (research/PREREG_DB55.md): generic records (names, codes,
numbers, dates, key = value, csv, json) and short questions about them, inserted into book text at token level.

Not a benchmark generator: no RULER template, essay or needle phrase is used, and the key words below are ours.
"""

from __future__ import annotations

import random

import torch
from torch import Tensor

NAMES = "Amina Boris Clara Daniyar Elena Farid Greta Hassan Irina Jonas Kamila Lucas Madina Nikolai Olga Pavel Raushan Stefan Timur Vera".split()
PLACES = "Almaty Bergen Cardiff Dakar Erfurt Fresno Geneva Hobart Izmir Jakarta Kazan Lagos Malmo Nagoya Oran Porto Quito Riga Sofia Tartu".split()
THINGS = "pump router ledger valve antenna tractor printer archive boiler camera turbine scanner elevator freezer compressor sensor".split()
FORBIDDEN = ("magic", "special magic number", "quiz you", "memorize")


def _num(r: random.Random, lo: int = 3, hi: int = 9) -> str:
    n = r.randint(lo, hi)
    return str(r.randint(10 ** (n - 1), 10 ** n - 1))


def _code(r: random.Random) -> str:
    return "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(r.randint(2, 4))) + "-" + _num(r, 3, 6)


def record(r: random.Random) -> tuple[str, str, str]:
    """-> (record text, question about it, answer)."""
    name, place, thing = r.choice(NAMES) + " " + r.choice("BDGKMNRSTV") + ".", r.choice(PLACES), r.choice(THINGS)
    a, b, code = _num(r), _num(r), _code(r)
    k = r.randrange(8)
    if k == 0:
        return f" The telephone extension of {name} in the {place} office is {a}.", f"What is the extension of {name} in {place}?", a
    if k == 1:
        return f" Order {code} from {place}: {thing}, {b} units, invoice {a}.", f"Which invoice belongs to order {code}?", a
    if k == 2:
        return f"\n{thing}_{place.lower()} = {a}\n", f"What value was assigned to {thing}_{place.lower()}?", a
    if k == 3:
        return f"\n{name},{place},{thing},{a},{b}\n", f"In the row of {name} from {place}, what is the first number?", a
    if k == 4:
        return '\n{"site": "%s", "item": "%s", "serial": "%s", "count": %s}\n' % (place, thing, code, b), f"What is the serial of the {thing} at {place}?", code
    if k == 5:
        return f" In {r.randint(1801, 2025)} the {thing} works of {place} employed {a} people.", f"How many people did the {thing} works of {place} employ?", a
    if k == 6:
        return f" The access code for the {place} {thing} is {code}.", f"What is the access code for the {place} {thing}?", code
    return f" {name} paid {a} for the {thing} and {b} for its delivery to {place}.", f"How much did {name} pay for the {thing}?", a


def mix_records(tok, blocks: Tensor, seed: int, gap: tuple = (120, 360), p_question: float = 0.5) -> tuple[Tensor, dict]:
    """Every block [N, T] of book tokens -> the same length with records inserted every gap[0]..gap[1] book tokens; after a
    record, with probability p_question, a question about one of the block's earlier records and its answer."""
    out, stats = [], {"records": 0, "questions": 0, "record_tokens": 0}
    for i, b in enumerate(blocks):
        r = random.Random(seed * 1000 + i)
        ids, src, seen, T = [], b.tolist(), [], len(b)
        pos = 0
        while len(ids) < T:
            n = r.randint(*gap)
            ids += src[pos:pos + n]
            pos += n
            text, q, a = record(r)
            assert not any(w in (text + q).lower() for w in FORBIDDEN), text
            add = text
            if seen and r.random() < p_question:
                q0, a0 = r.choice(seen)
                add += f"\nQuestion: {q0}\nAnswer: {a0}\n"
                stats["questions"] += 1
            seen.append((q, a))
            new = tok(add, add_special_tokens=False)["input_ids"]
            ids += new
            stats["records"] += 1
            stats["record_tokens"] += len(new)
        out.append(ids[:T])
    return torch.tensor(out, dtype=blocks.dtype), stats
