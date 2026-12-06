"""Zero-boilerplate bootstrap for `amber run <spec>` and `amber init <hf-model>`.

Three jobs, all stdlib-only at import time (`torch` / `transformers` / `huggingface_hub` are imported lazily, and
only by the *generated* package files or when a checkpoint path is handed to `build_auto_corpus`):

  1. `build_auto_corpus`      - tokenize a tiny built-in multi-domain text seed into pinned, SHA-256-verifiable
                                `search.json` / `validation.json` splits in the `amberlib.corpus_nll` schema.
  2. `scaffold_hf_package`    - emit a complete 4-file printed package (manifest.json, loader.py, kernels.py,
                                model.py) for ANY HuggingFace causal-LM checkpoint. No architecture is hardcoded:
                                the generated runner just drives the model's own `forward` + HF cache.
  3. `resolve_package_spec`   - turn a user-supplied spec into a ready package directory:
                                local Amber package | remote community engine (https / github:) | HF checkpoint.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

from .corpus_nll import sha256_file
from .printed import REQUIRED_FILES

__all__ = [
    "AUTO_CORPUS_DOCS",
    "build_auto_corpus",
    "default_cache_dir",
    "parse_github_spec",
    "resolve_package_spec",
    "scaffold_hf_package",
]

# --------------------------------------------------------------------------------------------------------------------
# 1. Built-in multi-domain calibration text seed (original / synthetic, released under the repository's MIT license)
# --------------------------------------------------------------------------------------------------------------------

_CODE_LRU = """\
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class LRUCache(Generic[K, V]):
    capacity: int
    stats: CacheStats = field(default_factory=CacheStats)
    _items: "OrderedDict[K, V]" = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")

    def get(self, key: K, default: V | None = None) -> V | None:
        if key not in self._items:
            self.stats.misses += 1
            return default
        self._items.move_to_end(key)
        self.stats.hits += 1
        return self._items[key]

    def put(self, key: K, value: V) -> None:
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = value
        while len(self._items) > self.capacity:
            self._items.popitem(last=False)
            self.stats.evictions += 1

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        return key in self._items


def memoize(capacity: int = 128):
    cache: LRUCache = LRUCache(capacity)

    def decorator(fn):
        def wrapper(*args):
            hit = cache.get(args)
            if hit is not None:
                return hit
            result = fn(*args)
            cache.put(args, result)
            return result

        wrapper.cache = cache
        return wrapper

    return decorator


@memoize(capacity=64)
def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)


if __name__ == "__main__":
    print(fib(40), fib.cache.stats)
"""

_CODE_SORT = """\
from typing import Sequence, TypeVar

T = TypeVar("T", int, float, str)


def binary_search(items: Sequence[T], target: T) -> int:
    # Return the index of target in a sorted sequence, or -1 when it is absent.
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if items[mid] == target:
            return mid
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


def lower_bound(items: Sequence[T], target: T) -> int:
    # First index whose value is >= target (len(items) when every value is smaller).
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def merge(left: list[T], right: list[T]) -> list[T]:
    out: list[T] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out


def merge_sort(items: list[T]) -> list[T]:
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    return merge(merge_sort(items[:mid]), merge_sort(items[mid:]))


def two_sum(numbers: list[int], goal: int) -> tuple[int, int] | None:
    seen: dict[int, int] = {}
    for index, value in enumerate(numbers):
        need = goal - value
        if need in seen:
            return seen[need], index
        seen[value] = index
    return None


if __name__ == "__main__":
    data = merge_sort([9, 4, 7, 1, 8, 2, 2, 6])
    assert data == [1, 2, 2, 4, 6, 7, 8, 9]
    assert binary_search(data, 7) == 5
    assert lower_bound(data, 2) == 1
    assert two_sum([3, 8, 12, 5], 17) == (2, 3)
    print("all checks passed")
"""

_CODE_STACK_C = """\
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int *data;
    size_t size;
    size_t capacity;
} IntStack;

static int stack_init(IntStack *s, size_t capacity) {
    s->data = malloc(capacity * sizeof(int));
    if (s->data == NULL) {
        return -1;
    }
    s->size = 0;
    s->capacity = capacity;
    return 0;
}

static int stack_push(IntStack *s, int value) {
    if (s->size == s->capacity) {
        size_t next = s->capacity * 2;
        int *grown = realloc(s->data, next * sizeof(int));
        if (grown == NULL) {
            return -1;
        }
        s->data = grown;
        s->capacity = next;
    }
    s->data[s->size++] = value;
    return 0;
}

static int stack_pop(IntStack *s, int *out) {
    if (s->size == 0) {
        return -1;
    }
    *out = s->data[--s->size];
    return 0;
}

static void stack_free(IntStack *s) {
    free(s->data);
    s->data = NULL;
    s->size = s->capacity = 0;
}

/* Evaluate a postfix expression such as "3 4 + 2 *" using the stack above. */
static int eval_postfix(const char *expr, int *result) {
    IntStack stack;
    if (stack_init(&stack, 4) != 0) {
        return -1;
    }
    char *copy = strdup(expr);
    for (char *tok = strtok(copy, " "); tok != NULL; tok = strtok(NULL, " ")) {
        int a, b;
        if (strlen(tok) == 1 && strchr("+-*", tok[0]) != NULL) {
            if (stack_pop(&stack, &b) || stack_pop(&stack, &a)) {
                free(copy);
                stack_free(&stack);
                return -1;
            }
            stack_push(&stack, tok[0] == '+' ? a + b : tok[0] == '-' ? a - b : a * b);
        } else {
            stack_push(&stack, atoi(tok));
        }
    }
    int status = stack_pop(&stack, result);
    free(copy);
    stack_free(&stack);
    return status;
}

int main(void) {
    int value = 0;
    if (eval_postfix("3 4 + 2 *", &value) == 0) {
        printf("%d\\n", value);
    }
    return 0;
}
"""

_CODE_JS = """\
// A tiny typed-event emitter plus debounce and retry helpers.
class Emitter {
  constructor() {
    this.handlers = new Map();
  }

  on(name, handler) {
    const list = this.handlers.get(name) ?? [];
    list.push(handler);
    this.handlers.set(name, list);
    return () => this.off(name, handler);
  }

  off(name, handler) {
    const list = this.handlers.get(name) ?? [];
    this.handlers.set(name, list.filter((h) => h !== handler));
  }

  emit(name, payload) {
    for (const handler of this.handlers.get(name) ?? []) {
      handler(payload);
    }
  }
}

function debounce(fn, waitMs) {
  let timer = null;
  return (...args) => {
    if (timer !== null) {
      clearTimeout(timer);
    }
    timer = setTimeout(() => {
      timer = null;
      fn(...args);
    }, waitMs);
  };
}

async function retry(task, attempts = 3, baseDelayMs = 50) {
  let lastError;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      return await task(attempt);
    } catch (error) {
      lastError = error;
      const delay = baseDelayMs * 2 ** attempt;
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }
  throw lastError;
}

const bus = new Emitter();
const unsubscribe = bus.on("search", debounce((query) => {
  console.log(`searching for ${query}`);
}, 200));

bus.emit("search", "lighthouse");
bus.emit("search", "lighthouse keeper");
setTimeout(unsubscribe, 500);

retry(async (attempt) => {
  if (attempt < 2) {
    throw new Error(`flaky failure #${attempt}`);
  }
  return "done";
}).then(console.log);
"""

_MATH_SERIES = """\
Arithmetic and geometric series. An arithmetic sequence adds the same difference d at every step: a, a + d, a + 2d, and so on. The n-th term is a_n = a + (n - 1)d. To add the first n terms, write the sum S twice, once forwards and once backwards. Each of the n column pairs adds up to 2a + (n - 1)d, so 2S = n(2a + (n - 1)d) and therefore S = n(2a + (n - 1)d) / 2. Check it with 3, 7, 11, 15, 19: here a = 3, d = 4 and n = 5, so S = 5(6 + 16) / 2 = 55, and indeed 3 + 7 + 11 + 15 + 19 = 55. The schoolroom trick attributed to Gauss is the special case a = 1, d = 1, which gives 1 + 2 + ... + 100 = 100 x 101 / 2 = 5050.

A geometric sequence multiplies by a fixed ratio r at every step: a, ar, ar^2, ar^3, and so on. Let S = a + ar + ... + ar^(n-1). Multiplying by r gives rS = ar + ar^2 + ... + ar^n. Subtract the second line from the first and almost everything cancels: S - rS = a - ar^n, so S = a(1 - r^n) / (1 - r) whenever r is not equal to 1. Example: 2, 6, 18, 54, 162 has a = 2, r = 3, n = 5, so S = 2(1 - 243) / (1 - 3) = 2(-242) / (-2) = 242, and adding the five terms directly gives 2 + 6 + 18 + 54 + 162 = 242.

When |r| < 1, the power r^n shrinks toward zero as n grows, so the infinite sum converges to S = a / (1 - r). With a = 1 and r = 1/2 we get 1 + 1/2 + 1/4 + 1/8 + ... = 2.

Worked exercises.
1. Find the sum of the first 30 multiples of 7. Here a = 7, d = 7, n = 30, so S = 30(14 + 29 x 7) / 2 = 15 x 217 = 3255.
2. Sum the series 1 + 1/3 + 1/9 + 1/27 + ... Here a = 1 and r = 1/3, so S = 1 / (1 - 1/3) = 3/2.
"""

_MATH_PROB = """\
Probability, expectation and Bayes' rule. A fair six-sided die has outcomes 1 through 6, each with probability 1/6. The expected value is E[X] = (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5. To find the variance, compute E[X^2] = (1 + 4 + 9 + 16 + 25 + 36) / 6 = 91/6, then Var(X) = E[X^2] - E[X]^2 = 91/6 - 49/4 = 35/12, which is about 2.917. The standard deviation is the square root of that, about 1.708.

Now roll two dice. There are 36 equally likely ordered outcomes. The sum 7 can happen in six ways: (1,6), (2,5), (3,4), (4,3), (5,2), (6,1), so P(sum = 7) = 6/36 = 1/6. Expectation is additive even when variables are dependent, so the expected sum is 3.5 + 3.5 = 7. For independent dice the variances add too, giving 35/6 for the sum.

Conditional probability restricts attention to a smaller sample space: P(A | B) = P(A and B) / P(B). Suppose we are told that at least one die shows a six. Eleven of the 36 outcomes qualify. Of those, the pairs with a total of at least 10 are (4,6), (6,4), (5,6), (6,5) and (6,6), which is five outcomes, so P(sum >= 10 | at least one six) = 5/11, noticeably higher than the unconditional probability 6/36 = 1/6.

Bayes' rule reverses a conditional: P(D | +) = P(+ | D) P(D) / P(+). Imagine a screening test for a condition with prevalence 1 percent. The test detects the condition 95 percent of the time (sensitivity) and gives a false alarm for 5 percent of healthy people. Then P(+) = 0.95 x 0.01 + 0.05 x 0.99 = 0.0095 + 0.0495 = 0.059, and P(D | +) = 0.0095 / 0.059, which is only about 0.161. Most positive results are false alarms because healthy people vastly outnumber sick ones. This is why base rates matter.
"""

_MATH_LINALG = """\
Two-by-two linear algebra by hand. A 2 x 2 matrix A = [[a, b], [c, d]] has determinant det(A) = ad - bc and trace tr(A) = a + d. When det(A) is not zero the inverse exists and equals (1 / det(A)) x [[d, -b], [-c, a]]. A matrix with determinant zero collapses the plane onto a line, so it cannot be undone.

Solving a linear system with Cramer's rule. Consider 2x + y = 5 and x + 3y = 10. The coefficient matrix is [[2, 1], [1, 3]] with determinant 2 x 3 - 1 x 1 = 5. Replace the first column by the right-hand side to get x = (5 x 3 - 1 x 10) / 5 = 1, and replace the second column to get y = (2 x 10 - 1 x 5) / 5 = 3. Check: 2(1) + 3 = 5 and 1 + 3(3) = 10, so the solution is correct.

Eigenvalues and eigenvectors. A nonzero vector v is an eigenvector of A with eigenvalue lambda if Av = lambda v. The eigenvalues are the roots of the characteristic polynomial lambda^2 - tr(A) lambda + det(A) = 0. For A = [[2, 1], [1, 2]] we have trace 4 and determinant 3, so lambda^2 - 4 lambda + 3 = 0, which factors as (lambda - 1)(lambda - 3) = 0. For lambda = 3 the eigenvector is (1, 1), because A(1, 1) = (3, 3). For lambda = 1 the eigenvector is (1, -1), because A(1, -1) = (1, -1). The two eigenvectors are orthogonal, as always happens for a symmetric matrix. Squaring the matrix squares the eigenvalues: A^2 = [[5, 4], [4, 5]] has trace 10 and determinant 9, so its eigenvalues are 9 and 1.

Dot products and projections. For u = (3, 4) and v = (1, 2), the dot product is u . v = 3 + 8 = 11, the length of u is 5, and the length of v is the square root of 5. The cosine of the angle between them is 11 / (5 x 2.236) = 0.984, so the vectors point in nearly the same direction. The projection of v onto u is (u . v / u . u) u = (11 / 25)(3, 4) = (1.32, 1.76).
"""

_MATH_CALC = """\
Calculus essentials with worked examples. The derivative of x^n is n x^(n-1), the derivative of e^x is e^x, the derivative of sin x is cos x and the derivative of cos x is -sin x. The product rule says (fg)' = f'g + fg'. For example, d/dx (x e^x) = e^x + x e^x = e^x (1 + x). The chain rule says (f(g(x)))' = f'(g(x)) g'(x). For example, d/dx sin(x^2) = 2x cos(x^2).

Finding extrema. Let f(x) = x^3 - 6x^2 + 9x + 2. Then f'(x) = 3x^2 - 12x + 9 = 3(x - 1)(x - 3), which is zero at x = 1 and x = 3. Evaluate the function at those critical points: f(1) = 1 - 6 + 9 + 2 = 6 and f(3) = 27 - 54 + 27 + 2 = 2. The second derivative is f''(x) = 6x - 12. Since f''(1) = -6 is negative, the point (1, 6) is a local maximum, and since f''(3) = 6 is positive, the point (3, 2) is a local minimum. The graph rises to the first point, falls to the second, and then rises forever.

Integration reverses differentiation. The antiderivative of x^n is x^(n+1) / (n + 1) for n not equal to -1, and the antiderivative of sin x is -cos x. The fundamental theorem of calculus says the definite integral of f from a to b equals F(b) - F(a) for any antiderivative F. So the integral of x^2 from 0 to 2 is 2^3 / 3 - 0 = 8/3, and the integral of sin x from 0 to pi is -cos(pi) + cos(0) = 1 + 1 = 2.

Area between curves. The graphs of y = x and y = x^2 cross at x = 0 and x = 1, and between those points the line lies above the parabola. The enclosed area is the integral from 0 to 1 of (x - x^2) dx = 1/2 - 1/3 = 1/6.

Local approximation. Near zero, e^x is approximated by its Taylor polynomial 1 + x + x^2 / 2 + x^3 / 6. Taking x = 0.1 gives 1 + 0.1 + 0.005 + 0.000167 = 1.105167, which agrees with the true value 1.105171 to five decimal places.
"""

_PROSE_LIGHTHOUSE = """\
The Keeper of Saltmarsh Light

Every evening, an hour before sunset, Maren climbed the one hundred and twelve steps of the Saltmarsh lighthouse with a can of oil in one hand and a rag in the other. She had counted the steps on her first day, forty winters ago, and she still counted them now, not because she might forget but because the counting had become a kind of prayer. At the top the wind always found her, pushing at the glass as though it wished to be let in for the night.

The lamp itself was older than she was. Its great lens, built from rings of cut crystal, had been shipped across the sea in a crate packed with straw, and the story went that the first keeper had wept when he saw it unwrapped. Maren did not weep, but she polished it every day as though it were a living thing. She trimmed the wick, wound the clockwork that turned the light, and wrote the hour in a thick ledger whose pages smelled of salt and lamp smoke.

From the gallery she could see the whole shape of her small world: the grey line of the marsh, the black ribbon of the channel, the scatter of fishing boats heading home like beads pulled slowly along a string. She knew each boat by the sound of its engine. The Harriet coughed twice before settling into a steady drone. The Little Wren whined like a kettle. When one was late, she moved her chair to the window and watched the dark water until the familiar sound returned.

On the night of the great fog, no sound came at all. The mist rose from the marsh like milk poured into tea, and within minutes she could not see her own hand against the rail. She rang the bell by the door, one slow stroke for every minute, and kept the lamp turning while her arms ached. Hours passed. Near midnight, far out and faint, a single answering horn called back, then another, then a third. One by one the boats felt their way along the sound of the bell, and when the last engine finally coughed its way into the harbour, Maren sat down on the cold iron floor and laughed until she cried.
"""

_PROSE_SOURDOUGH = """\
How a Sourdough Starter Works

A sourdough starter looks like nothing special: a jar of grey, bubbly paste that smells faintly of yoghurt and apples. Yet inside that jar lives a small, busy ecosystem. Flour carries wild yeasts and bacteria from the field and the mill, and when it is mixed with water and left somewhere warm, those microbes wake up and begin to feed on the starches. Within a few days the jar becomes a stable community, and a baker can keep it going for years, even for generations, simply by feeding it.

Two kinds of organisms do most of the work. Wild yeasts eat sugars released from the flour and produce carbon dioxide and alcohol. The gas is what makes bread rise: it collects in tiny pockets inside the dough, stretching the elastic network of gluten like thousands of small balloons. Lactic acid bacteria, meanwhile, produce acids that give sourdough its tang, lower the pH of the dough, and help keep unwanted moulds away. The two groups cooperate because the acidic conditions made by the bacteria are ones that the yeasts tolerate far better than most competitors.

Feeding the starter is a matter of rhythm. A common routine is to discard most of the jar and refresh what remains with equal weights of flour and water. This dilutes the acids, replaces the exhausted food, and keeps the population young and vigorous. Warm kitchens speed everything up, so a starter might double in four hours in summer and take twice as long in winter. Bakers learn to read the signs: a domed surface, a web of bubbles along the glass, and a pleasantly sharp smell all suggest the culture is ready to use.

When the starter goes into a loaf, time does the rest. During a long, slow rise, enzymes break the flour into simpler sugars, proteins relax, and flavour compounds accumulate that quick commercial yeast never has time to make. The baker folds the dough gently to build strength, shapes it, and lets it rest again before baking in a very hot oven. The crust blisters and darkens, the crumb stays moist and open, and the finished loaf keeps well for days. It is a very old technology, and it works because patience and microbiology turn out to be allies.
"""

_PROSE_MARKET = """\
Market Day in Wexcombe

By six in the morning the square at Wexcombe was already loud with the clatter of folding tables and the creak of handcarts. The town had held its Thursday market for nearly eight hundred years, and the stallholders still arranged themselves in the same order their grandparents had used: fish and poultry beneath the clock tower, vegetables along the north side, cloth and ribbons near the church, and the cheesemakers in the shade of the old corn exchange, where the stone kept their wares cool even in July.

Tomas, who sold apples, arrived earliest, as he always did. He tipped his crates into neat pyramids, polishing each fruit on his sleeve and turning the best side outward. Next to him, a woman named Ilse unpacked jars of damson jam, writing prices on scraps of card in careful capital letters. Neither of them spoke much at this hour. They had worked side by side for twenty years, and their silence was the comfortable kind that comes from knowing exactly what the other person is about to do.

As the sun cleared the rooftops, the customers began to arrive. Retired schoolteachers carried wicker baskets and haggled cheerfully over a pound of plums. A young couple argued gently about whether a sourdough loaf was worth the extra coin. Children darted between the stalls hunting for free samples, and a brass band of four elderly men set up beside the fountain and began a slightly flat rendition of a waltz that nobody could quite name but everybody hummed.

By noon the square was crowded shoulder to shoulder, and the air smelled of frying onions, crushed herbs, and warm pastry. A dog stole a sausage and was chased, laughing, across the cobbles by its owner. Someone dropped a tray of eggs, and a small hush fell before a dozen hands reached out to help. Prices fell as the afternoon wore on, and by four the first stalls were folding away, their owners counting coins into tin boxes. When the church bell struck five, the square belonged once more to pigeons and a single sweeper, and Wexcombe settled back into its ordinary, unhurried quiet until the following Thursday.
"""

_PROSE_TIDES = """\
Why the Sea Rises and Falls

Anyone who has spent a day on a beach has watched the tide: water creeping up the sand, pausing, and retreating again, leaving a line of weed and shells behind. The rhythm is so regular that fishing communities have timed their lives by it for thousands of years. The cause is the pull of the Moon, together with a smaller contribution from the Sun, acting on a planet covered with a thin, mobile layer of water.

Gravity weakens with distance. The side of Earth facing the Moon is slightly closer to it than the planet's centre, and so feels a slightly stronger pull, while the far side feels a slightly weaker one. Seen from the centre of the planet, the oceans are stretched in two directions at once, producing one bulge facing the Moon and another on the opposite side. As Earth rotates beneath this stretched shape, a coastline passes through both bulges each day. That is why most places experience two high tides and two low tides in a little over twenty-four hours.

The Moon also circles Earth in the same direction that the planet spins, so it takes about twenty-four hours and fifty minutes for a given spot to return to the point beneath the Moon. This is why high tide arrives roughly fifty minutes later each day. When the Sun and Moon line up at new moon and full moon, their effects combine to give unusually large spring tides. When they pull at right angles, around the quarter phases, we see the gentler neap tides.

Local geography changes the picture dramatically. Water funnelled into a narrow, shallow bay can build up into an enormous tidal range, with the Bay of Fundy in Canada regularly rising and falling more than ten metres. In other places, such as parts of the Mediterranean, the range is only a few centimetres. Winds, air pressure, and the shape of the seabed all modify the timing and height of the water, which is why sailors rely on published tables and local knowledge rather than on a simple formula.

Tides do real work. They scour harbours, carry nutrients into estuaries, and expose rich feeding grounds for wading birds. Engineers have even harnessed them to turn turbines, and the Moon, quietly and without any effort, keeps the whole system moving.
"""


def _doc(doc_id: str, domain: str, split: str, text: str) -> dict[str, str]:
    return {"doc_id": doc_id, "domain": domain, "split": split, "text": text}


# 12 documents: 2 per domain per split. Splits are "search" (agent-visible) and "validation" (held-out).
AUTO_CORPUS_DOCS: tuple[dict[str, str], ...] = (
    _doc("search_code_0", "code", "search", _CODE_LRU),
    _doc("search_code_1", "code", "search", _CODE_SORT),
    _doc("search_math_0", "math", "search", _MATH_SERIES),
    _doc("search_math_1", "math", "search", _MATH_PROB),
    _doc("search_prose_0", "prose", "search", _PROSE_LIGHTHOUSE),
    _doc("search_prose_1", "prose", "search", _PROSE_SOURDOUGH),
    _doc("validation_code_0", "code", "validation", _CODE_STACK_C),
    _doc("validation_code_1", "code", "validation", _CODE_JS),
    _doc("validation_math_0", "math", "validation", _MATH_LINALG),
    _doc("validation_math_1", "math", "validation", _MATH_CALC),
    _doc("validation_prose_0", "prose", "validation", _PROSE_MARKET),
    _doc("validation_prose_1", "prose", "validation", _PROSE_TIDES),
)

CORPUS_FILES = {"search": "search.json", "heldout": "validation.json"}


def _read_arch(checkpoint: str) -> dict[str, Any]:
    """Read vocab/eos/bos (and model_type) from `<checkpoint>/config.json` when it is a local directory."""
    arch: dict[str, Any] = {"vocab_size": None, "eos_token_id": None, "bos_token_id": None, "model_type": None}
    try:
        cfg = json.loads((Path(checkpoint).expanduser() / "config.json").read_text())
    except (OSError, ValueError):
        return arch
    if not isinstance(cfg, dict):
        return arch
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    for key in arch:
        val = cfg.get(key)
        if val is None:
            val = text_cfg.get(key)
        arch[key] = val
    return arch


def _tokenizer_vocab_size(tok: Any) -> int | None:
    try:
        return len(tok)
    except TypeError:
        raw = getattr(tok, "vocab_size", None)
        return int(raw) if raw is not None else None


def build_auto_corpus(
    tokenizer_or_ckpt: Any,
    out_dir: str | Path,
    *,
    vocab_size: int | None = None,
    decode_len: int = 32,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Tokenize `AUTO_CORPUS_DOCS` into `search.json` + `validation.json` (`amberlib.corpus_nll` schema v1).

    `tokenizer_or_ckpt` is a tokenizer object (anything with `.encode(text)`) or a checkpoint path / repo id string
    (loaded with `AutoTokenizer.from_pretrained(..., trust_remote_code=True)`). `vocab_size` should be the model's
    logits width; it defaults to `config.json`'s `vocab_size` for a local checkpoint, else the tokenizer length.
    Each document keeps at most `max_tokens` tokens; the last `decode_len` scored positions are the cached S=1 decode
    window and everything before them is the prefill prefix.

    Returns `{"splits": {"search": path, "heldout": path}, "sha256": {"search": hex, "heldout": hex}}`.
    """
    if isinstance(tokenizer_or_ckpt, (str, os.PathLike)):
        model_id = str(tokenizer_or_ckpt)
        auto_tokenizer = importlib.import_module("transformers").AutoTokenizer
        tok: Any = auto_tokenizer.from_pretrained(model_id, trust_remote_code=True)
        if vocab_size is None:
            vocab_size = _read_arch(model_id)["vocab_size"]
    else:
        tok = tokenizer_or_ckpt
        model_id = str(getattr(tok, "name_or_path", "") or "custom-tokenizer")
    if vocab_size is None:
        vocab_size = _tokenizer_vocab_size(tok)
    if vocab_size is None or int(vocab_size) <= 1:
        raise ValueError("could not determine vocab_size; pass vocab_size=... explicitly")
    vocab_size = int(vocab_size)

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = {"search": [], "validation": []}
    for doc in AUTO_CORPUS_DOCS:
        ids = [int(x) for x in tok.encode(doc["text"])][: max(3, int(max_tokens))]
        n = len(ids)
        if n < 3:
            raise ValueError(f"tokenizer produced only {n} tokens for {doc['doc_id']}")
        if min(ids) < 0 or max(ids) >= vocab_size:
            raise ValueError(f"token id out of range [0, {vocab_size}) in {doc['doc_id']}; check vocab_size")
        dec = max(1, min(int(decode_len), n - 3))
        by_split[doc["split"]].append(
            {
                "doc_id": doc["doc_id"],
                "domain": doc["domain"],
                "split": doc["split"],
                "token_ids": ids,
                "num_tokens": n,
                "prefix_len": n - 1 - dec,
                "decode_len": dec,
            }
        )

    splits: dict[str, str] = {}
    shas: dict[str, str] = {}
    for key, split in (("search", "search"), ("heldout", "validation")):
        blob = {
            "schema_version": 1,
            "split": split,
            "tokenizer": {"model_id": model_id, "vocab_size": vocab_size},
            "documents": by_split[split],
        }
        path = out / CORPUS_FILES[key]
        path.write_text(json.dumps(blob, indent=2) + "\n")
        splits[key] = str(path)
        shas[key] = sha256_file(path)
    return {"splits": splits, "sha256": shas}


# --------------------------------------------------------------------------------------------------------------------
# 2. Generic HuggingFace starter package (no architecture knowledge anywhere in the emitted files)
# --------------------------------------------------------------------------------------------------------------------

_LOADER_PY = r'''"""Generic HuggingFace loader emitted by Amber (`amber init` / `amber run`). No architecture is hardcoded.

Resolves a local checkpoint directory or downloads the repo with `huggingface_hub.snapshot_download`, then loads
the model through `transformers`' Auto classes (causal LM first; image-text-to-text / bare AutoModel as fallbacks
for multimodal checkpoints; `trust_remote_code=True` retried when the plain load fails). Optional weight-only
quantization (`quant` = "w4a16" | "w8a16" in manifest.json) goes through `amberlib.quant`.

Editing this file triggers Amber's Tier-B (structural) reload: weights are re-loaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_DTYPES = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float32": "float32",
    "fp32": "float32",
}
_LOAD_ORDER = (
    ("AutoModelForCausalLM", False),
    ("AutoModelForCausalLM", True),
    ("AutoModelForImageTextToText", False),
    ("AutoModelForImageTextToText", True),
    ("AutoModel", True),
)


def resolve_checkpoint(checkpoint: str) -> str:
    """Local directory -> itself; anything else is treated as a HuggingFace repo id and downloaded."""
    local = Path(checkpoint).expanduser()
    if local.is_dir():
        return str(local)
    from huggingface_hub import snapshot_download

    return snapshot_download(checkpoint)


def _dtype_kwarg() -> str:
    import transformers

    parts = transformers.__version__.split(".")
    try:
        version = (int(parts[0]), int(parts[1]))
    except (ValueError, IndexError):
        version = (99, 0)
    return "dtype" if version >= (4, 56) else "torch_dtype"


def load_weights(
    *, checkpoint: str, cache_dir: Path | None = None, device: str | None = None, manifest: dict[str, Any] | None = None
) -> dict[str, Any]:
    import torch
    import transformers

    manifest = manifest or {}
    quant = str(manifest.get("quant", "none")).lower()
    dtype = getattr(torch, _DTYPES.get(str(manifest.get("dtype", "bfloat16")).lower(), "bfloat16"))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    path = resolve_checkpoint(checkpoint)
    dtype_key = _dtype_kwarg()

    model: Any = None
    errors: list[str] = []
    for cls_name, trust in _LOAD_ORDER:
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(path, trust_remote_code=trust, **{dtype_key: dtype})
            break
        except Exception as exc:  # try the next loading strategy
            errors.append(f"{cls_name}(trust_remote_code={trust}): {type(exc).__name__}: {exc}")
    if model is None:
        raise RuntimeError(f"could not load {checkpoint!r} with any Auto class:\n" + "\n".join(errors))

    quant_stats: dict[str, Any] = {}
    if quant in ("w4a16", "w8a16"):
        from amberlib.quant import quantize_module_linears

        quant_stats = quantize_module_linears(model, scheme=quant) or {}  # quantizes nn.Linear layers in place

    model = model.to(dev).eval()
    cfg = getattr(model, "config", None)
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return {
        "model": model,
        "device": dev,
        "dtype": dtype,
        "checkpoint": path,
        "quant": quant,
        "quant_stats": quant_stats,
        "vocab_size": getattr(text_cfg, "vocab_size", None),
    }
'''

_KERNELS_PY = r'''"""Thin ops for the generic HuggingFace starter runner: the natural place to start replacing pieces with Triton.

Amber agents: this file is Tier-A (fast reload). Keep the function signatures stable, or update model.py with them.
  - extract_logits(out, logits_for): pick the logits tensor out of a HF model output ("last" -> [B, V], "all" -> [B, S, V])
  - apply_kv_step(model, input_ids, state, logits_for=...): one forward step that reads and extends `state.cache`
"""

from __future__ import annotations

import inspect
from typing import Any


def extract_logits(out: Any, logits_for: str = "last") -> Any:
    logits = getattr(out, "logits", None)
    if logits is None and isinstance(out, dict):
        logits = out.get("logits")
    if logits is None and isinstance(out, (tuple, list)) and out:
        logits = out[0]
    if logits is None:
        raise RuntimeError("model output has no logits (a headless AutoModel was loaded; edit loader.py)")
    if logits_for == "last" and logits.ndim == 3:
        return logits[:, -1, :]
    return logits


def _accepts(model: Any, name: str) -> bool:
    attr = f"_amber_accepts_{name}"
    flag = getattr(model, attr, None)
    if flag is None:
        try:
            flag = name in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            flag = False
        try:
            setattr(model, attr, flag)
        except Exception:
            pass
    return bool(flag)


def apply_kv_step(model: Any, input_ids: Any, state: Any, *, logits_for: str = "last") -> Any:
    """Run the model on `input_ids` with `state.cache` (None on the first call), store the new cache, return logits."""
    # transformers >= 5 renamed the forward kwarg / output field `past_key_values` -> `cache`; support both spellings
    cache_name = "cache" if _accepts(model, "cache") else "past_key_values"
    kwargs: dict[str, Any] = {"input_ids": input_ids, cache_name: state.cache, "use_cache": True}
    if logits_for == "last" and _accepts(model, "logits_to_keep"):
        kwargs["logits_to_keep"] = 1
    out = model(**kwargs)
    for field in ("cache", "past_key_values"):
        new_cache = getattr(out, field, None)
        if new_cache is not None:
            state.cache = new_cache
            break
    return extract_logits(out, logits_for)
'''

_MODEL_PY = r'''"""Generic HuggingFace runner for Amber: drives any causal LM through its own forward pass and HF cache.

Implements the PrintedRunner contract Amber uses: `forward(ids, states, logits_for)`, `new_state()`,
`teacher_forced(...)`, `make_timed(...)`, `generate(...)`, plus `build_runner` / `rebind_runner`.
"""

from __future__ import annotations

from typing import Any

import torch


def _zero_floating_tensors(obj: Any, seen: set[int]) -> None:
    """Recursively zero floating-point tensors (KV / conv / recurrent state) while keeping shapes and positions."""
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() or obj.is_complex():
            obj.zero_()
        return
    if obj is None or isinstance(obj, (str, bytes, int, float, bool, type)) or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    elif hasattr(obj, "__dict__") and not callable(obj):
        children = list(vars(obj).values())
    else:
        return
    for child in children:
        _zero_floating_tensors(child, seen)


class HFState:
    """Per-sequence decode state: wraps a HuggingFace cache (`DynamicCache` or whatever the model creates)."""

    def __init__(self) -> None:
        self.cache: Any = None  # created by the model on the first forward, then reused and extended

    @property
    def pos(self) -> int:
        getter = getattr(self.cache, "get_seq_length", None)
        return int(getter()) if callable(getter) else 0

    def crop(self, length: int) -> None:
        self.cache.crop(length)

    def zero_inplace(self) -> None:
        """Zero all cached tensors in place (used by Amber's generic state-sensitivity check)."""
        with torch.inference_mode():
            _zero_floating_tensors(self.cache, set())


class HFStarterRunner:
    def __init__(self, weights: dict[str, Any], kernels: Any, manifest: dict[str, Any]):
        self.rebind(weights, kernels, manifest)

    def rebind(self, weights: dict[str, Any], kernels: Any, manifest: dict[str, Any]) -> None:
        self.w = weights
        self.model = weights["model"]
        self.device: torch.device = weights["device"]
        self.kernels = kernels
        self.manifest = manifest
        arch = manifest.get("architecture") or {}
        self.max_seq = int(manifest.get("context_length", arch.get("max_seq_len", 2048)))
        eos = arch.get("eos_token_id")
        self.eos_ids: set[int] = {int(x) for x in eos} if isinstance(eos, list) else ({int(eos)} if eos is not None else set())

    def new_state(self) -> HFState:
        return HFState()

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, states: Any, logits_for: str = "last") -> torch.Tensor:
        """`states` is one HFState (or a list of them). One state may serve a whole batch; B states serve B rows."""
        ids = ids.to(self.device, dtype=torch.long)
        sts = list(states) if isinstance(states, (list, tuple)) else [states]
        if len(sts) == 1:
            return self.kernels.apply_kv_step(self.model, ids, sts[0], logits_for=logits_for)
        if ids.shape[0] != len(sts):
            raise ValueError(f"got {len(sts)} states for a batch of {ids.shape[0]}")
        rows = [self.kernels.apply_kv_step(self.model, ids[i : i + 1], s, logits_for=logits_for) for i, s in enumerate(sts)]
        return torch.cat(rows, dim=0)

    @torch.inference_mode()
    def teacher_forced(self, prompts: list[list[int]], steps: int, ref: list | None) -> list[torch.Tensor]:
        b = len(prompts)
        state = self.new_state()
        ctx = min(len(p) for p in prompts)
        ids = torch.tensor([p[:ctx] for p in prompts], device=self.device, dtype=torch.long)
        logits = self.forward(ids, [state], logits_for="last")
        argmax_l, vals_l, ids_l = [], [], []
        for step in range(steps):
            vals, idx = torch.topk(logits.float(), k=5, dim=-1)
            tok = idx[:, 0]
            argmax_l.append(tok)
            vals_l.append(vals)
            ids_l.append(idx)
            if step + 1 < steps:
                nxt = ref[0][step].to(self.device) if ref is not None else tok
                logits = self.forward(nxt.view(b, 1), [state], logits_for="last")
        return [torch.stack(argmax_l, 0), torch.stack(vals_l, 0), torch.stack(ids_l, 0)]

    def make_timed(self, prompts: list[list[int]], decode_steps: int) -> Any:
        ctx = min(len(p) for p in prompts)
        ids = torch.tensor([p[:ctx] for p in prompts], device=self.device, dtype=torch.long)
        state = self.new_state()
        with torch.inference_mode():
            first = self.forward(ids, [state], logits_for="last").argmax(dim=-1, keepdim=True)
        box = {"tok": first}

        def reset(_steps: int = 0) -> None:
            try:
                state.crop(ctx)
            except Exception:  # cache cannot be cropped: rebuild it from the prompt
                state.cache = None
                with torch.inference_mode():
                    self.forward(ids, [state], logits_for="last")
            box["tok"] = first

        def step() -> None:
            if state.pos >= self.max_seq - 1:
                reset()
            with torch.inference_mode():
                out = self.forward(box["tok"], [state], logits_for="last")
                box["tok"] = out.argmax(dim=-1, keepdim=True)

        step_obj: Any = step
        step_obj.reset = reset
        return step_obj

    @torch.inference_mode()
    def generate(self, prompt_ids: list[int], max_tokens: int = 32, temperature: float = 0.0) -> dict[str, Any]:
        state = self.new_state()
        ids = torch.tensor([list(prompt_ids)], device=self.device, dtype=torch.long)
        logits = self.forward(ids, [state], logits_for="last")
        out: list[int] = []
        reason = "length"
        for i in range(max_tokens):
            if temperature > 0.0:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                tok = int(torch.multinomial(probs, 1).item())
            else:
                tok = int(logits.argmax(dim=-1).item())
            out.append(tok)
            if tok in self.eos_ids:
                reason = "stop"
                break
            if i + 1 == max_tokens or state.pos >= self.max_seq - 1:
                break
            logits = self.forward(torch.tensor([[tok]], device=self.device, dtype=torch.long), [state], logits_for="last")
        return {"token_ids": out, "finish_reason": reason}


def build_runner(*, weights: dict[str, Any], kernels: Any, manifest: dict[str, Any]) -> HFStarterRunner:
    return HFStarterRunner(weights, kernels, manifest)


def rebind_runner(runner: HFStarterRunner, *, weights: dict[str, Any], kernels: Any, manifest: dict[str, Any]) -> None:
    runner.rebind(weights, kernels, manifest)
'''

_QUANT_SCHEMES = ("none", "w4a16", "w8a16")
_DTYPE_NAMES = ("bfloat16", "bf16", "float16", "fp16", "half", "float32", "fp32")


def _slug(text: str, *, keep: int = 48) -> str:
    """Filesystem-safe, collision-resistant directory name for an arbitrary spec string."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")[-keep:] or "pkg"
    return f"{stem}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def _package_name(model_id_or_path: str) -> str:
    base = model_id_or_path.rstrip("/\\").replace("\\", "/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9_-]+", "-", base).strip("-") or "hf-model"


def scaffold_hf_package(
    model_id_or_path: str,
    out_dir: str | Path,
    *,
    quant: str = "none",
    dtype: str = "bfloat16",
    max_batch_size: int = 4,
    context_length: int = 2048,
    build_corpus: bool = False,
) -> Path:
    """Write a complete 4-file printed package for any HuggingFace checkpoint into `out_dir` and return it.

    `config.json` of a local checkpoint directory fills `architecture` (vocab_size / eos / bos); otherwise sensible
    defaults are used. With `build_corpus=True` a pinned multi-domain corpus is tokenized into `out_dir/corpus` and
    wired into the manifest (`verifier: corpus_nll`, `corpus_splits`, `corpus_sha256`).
    """
    if quant not in _QUANT_SCHEMES:
        raise ValueError(f"quant must be one of {_QUANT_SCHEMES}; got {quant!r}")
    if dtype not in _DTYPE_NAMES:
        raise ValueError(f"dtype must be one of {_DTYPE_NAMES}; got {dtype!r}")
    if int(max_batch_size) < 1:
        raise ValueError("max_batch_size must be >= 1")

    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    local = Path(model_id_or_path).expanduser()
    checkpoint = str(local.resolve()) if local.is_dir() else model_id_or_path
    arch_cfg = _read_arch(checkpoint)
    architecture: dict[str, Any] = {
        "vocab_size": int(arch_cfg["vocab_size"]) if arch_cfg["vocab_size"] is not None else 32000,
        "eos_token_id": arch_cfg["eos_token_id"],
        "bos_token_id": arch_cfg["bos_token_id"],
        "max_seq_len": int(context_length),
    }
    if arch_cfg["model_type"]:
        architecture["model_type"] = arch_cfg["model_type"]

    small, big = "256x1", f"1024x{int(max_batch_size)}"
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "name": _package_name(model_id_or_path),
        "checkpoint": checkpoint,
        "target_gpu": "auto",
        "keys": [[256, 1], [1024, int(max_batch_size)]],
        "regimes": {
            "uniform": {small: 0.5, big: 0.5},
            "interactive_b1": {small: 0.9, big: 0.1},
            "batch": {small: 0.1, big: 0.9},
        },
        "guard_splits": [],
        "quant": quant,
        "dtype": dtype,
        "max_batch_size": int(max_batch_size),
        "context_length": int(context_length),
        "hf_starter": True,
        "architecture": architecture,
    }

    if build_corpus:
        known_vocab = arch_cfg["vocab_size"] is not None
        res = build_auto_corpus(
            checkpoint,
            out / "corpus",
            vocab_size=architecture["vocab_size"] if known_vocab else None,
        )
        if not known_vocab:  # tokenizer length is the best available estimate of the logits width
            first = json.loads(Path(res["splits"]["search"]).read_text())
            architecture["vocab_size"] = int(first["tokenizer"]["vocab_size"])
        rel: dict[str, str] = {}
        for key, p in res["splits"].items():
            try:
                rel[key] = Path(p).resolve().relative_to(out.resolve()).as_posix()
            except ValueError:
                rel[key] = str(p)
        manifest.update(
            {
                "verifier": "corpus_nll",
                "corpus_splits": rel,
                "corpus_sha256": dict(res["sha256"]),
                "require_state_sensitivity": True,
            }
        )

    (out / "loader.py").write_text(_LOADER_PY)
    (out / "kernels.py").write_text(_KERNELS_PY)
    (out / "model.py").write_text(_MODEL_PY)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


# --------------------------------------------------------------------------------------------------------------------
# 3. Package spec resolver (local package | remote community engine | HuggingFace checkpoint)
# --------------------------------------------------------------------------------------------------------------------

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_GITHUB_TREE_RE = re.compile(r"^https?://github\.com/([^/]+)/([^/]+)/tree/([^/]+)/?(.*)$")
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar", ".zip")


def default_cache_dir() -> Path:
    env = os.environ.get("AMBER_CACHE_DIR")
    return Path(env).expanduser() if env else Path.home() / ".amber" / "cache"


def parse_github_spec(spec: str) -> tuple[str, str, str, str]:
    """Parse `github:owner/repo[/sub/path][@ref]` into `(owner, repo, ref, subpath)`; `ref` defaults to "main"."""
    s = spec.strip()
    if not s.lower().startswith("github:"):
        raise ValueError(f"not a github spec (expected 'github:owner/repo/path[@ref]'): {spec!r}")
    body = s[len("github:") :].strip("/")
    ref = "main"
    if "@" in body:
        body, _, raw_ref = body.rpartition("@")
        ref = raw_ref.strip() or "main"
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"github spec needs at least owner/repo: {spec!r}")
    if ".." in parts or ".." in ref.split("/"):
        raise ValueError(f"unsafe github spec: {spec!r}")
    return parts[0], parts[1], ref, "/".join(parts[2:])


def _http_get(url: str, timeout: float = 60.0) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"failed to download {url}: {exc}") from exc
    return data.encode() if isinstance(data, str) else bytes(data)


def _safe_target(root: Path, name: str) -> Path:
    target = (root / name).resolve()
    if PurePosixPath(name).is_absolute() or not target.is_relative_to(root.resolve()):
        raise ValueError(f"unsafe path in archive: {name!r}")
    return target


def _extract_archive(data: bytes, archive_name: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                target = _safe_target(dest, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(info))
        return
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
        for member in tf.getmembers():
            target = _safe_target(dest, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():  # symlinks, devices, hardlinks are never extracted
                fobj = tf.extractfile(member)
                if fobj is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(fobj.read())


def _is_amber_package(path: Path) -> bool:
    return all((path / f).is_file() for f in REQUIRED_FILES)


def _fetch_raw_package(base_url: str, stage: Path) -> None:
    """Download the 4 package files (and any relative corpus files the manifest names) from a raw base URL."""
    base = base_url if base_url.endswith("/") else base_url + "/"
    stage.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_FILES:
        (stage / fname).write_bytes(_http_get(base + fname))
    manifest = json.loads((stage / "manifest.json").read_text())
    corpus = manifest.get("corpus_splits")
    for rel in corpus.values() if isinstance(corpus, dict) else ():
        if not isinstance(rel, str) or PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
            continue
        target = _safe_target(stage, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_http_get(base + rel))


def _stage_remote_engine(spec: str, stage: Path) -> Path:
    """Fetch `spec` into `stage` and return the directory holding the 4 package files."""
    if spec.lower().startswith("github:"):
        owner, repo, ref, sub = parse_github_spec(spec)
        base = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/" + (f"{sub}/" if sub else "")
        _fetch_raw_package(base, stage / "pkg")
        return stage / "pkg"
    tree = _GITHUB_TREE_RE.match(spec)
    if tree:
        owner, repo, ref, sub = tree.groups()
        base = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/" + (
            f"{sub.strip('/')}/" if sub.strip("/") else ""
        )
        _fetch_raw_package(base, stage / "pkg")
        return stage / "pkg"
    url_path = urllib.parse.urlparse(spec).path.lower()
    if url_path.endswith(_ARCHIVE_SUFFIXES):
        extracted = stage / "extracted"
        _extract_archive(_http_get(spec), url_path, extracted)
        roots = sorted(
            {p.parent for p in extracted.rglob("manifest.json") if _is_amber_package(p.parent)},
            key=lambda p: len(p.parts),
        )
        if not roots:
            raise FileNotFoundError(f"archive {spec} contains no directory with all of {list(REQUIRED_FILES)}")
        return roots[0]
    base = spec[: -len("manifest.json")] if url_path.endswith("/manifest.json") else spec
    _fetch_raw_package(base, stage / "pkg")
    return stage / "pkg"


def _resolve_remote_engine(spec: str, cache_dir: Path) -> dict[str, Any]:
    engines = cache_dir / "engines"
    engines.mkdir(parents=True, exist_ok=True)
    dest = engines / _slug(spec)
    stage = Path(tempfile.mkdtemp(prefix=".stage-", dir=engines))
    try:
        pkg = _stage_remote_engine(spec, stage)
        missing = [f for f in REQUIRED_FILES if not (pkg / f).is_file()]
        if missing:
            raise FileNotFoundError(f"remote engine {spec} is missing required files: {missing}")
        manifest = json.loads((pkg / "manifest.json").read_text())
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(pkg), str(dest))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    name = str(manifest.get("name") or dest.name) if isinstance(manifest, dict) else dest.name
    return {"kind": "remote_engine", "package_dir": str(dest), "source": spec, "name": name}


def _starter_matches(
    dest: Path, checkpoint: str, quant: str, dtype: str, max_batch_size: int, build_corpus: bool
) -> bool:
    if not _is_amber_package(dest):
        return False
    try:
        m = json.loads((dest / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    return bool(
        isinstance(m, dict)
        and m.get("hf_starter")
        and m.get("checkpoint") == checkpoint
        and m.get("quant") == quant
        and m.get("dtype") == dtype
        and m.get("max_batch_size") == max_batch_size
        and (not build_corpus or m.get("corpus_splits"))
    )


def _resolve_hf_starter(
    spec: str, cache_dir: Path, *, quant: str, dtype: str, max_batch_size: int, build_corpus: bool
) -> dict[str, Any]:
    local = Path(spec).expanduser()
    checkpoint = str(local.resolve()) if local.is_dir() else spec
    dest = cache_dir / "packages" / _slug(checkpoint)
    if not _starter_matches(dest, checkpoint, quant, dtype, int(max_batch_size), build_corpus):
        scaffold_hf_package(
            spec, dest, quant=quant, dtype=dtype, max_batch_size=max_batch_size, build_corpus=build_corpus
        )
    name = json.loads((dest / "manifest.json").read_text()).get("name", dest.name)
    return {"kind": "hf_starter", "package_dir": str(dest), "checkpoint": spec, "name": name}


def resolve_package_spec(
    spec: str,
    *,
    cache_dir: str | Path | None = None,
    quant: str = "none",
    dtype: str = "bfloat16",
    max_batch_size: int = 4,
    build_corpus: bool = False,
) -> dict[str, Any]:
    """Resolve what the user typed after `amber run` / `amber init` into a ready package directory.

    1. Local Amber package dir (has all of manifest.json, loader.py, kernels.py, model.py)
       -> `{"kind": "local_package", "package_dir", "name"}`
    2. Remote community engine: `github:owner/repo/path[@ref]`, an https `.tar.gz`/`.tgz`/`.zip` archive, a
       github.com `/tree/` URL, or a raw https base URL serving the 4 files
       -> downloaded to `<cache>/engines/<slug>`: `{"kind": "remote_engine", "package_dir", "source", "name"}`
    3. Local HuggingFace checkpoint dir (has config.json) or HuggingFace repo id (`org/model`)
       -> generic starter scaffolded into `<cache>/packages/<slug>` (reused when quant/dtype/batch still match):
       `{"kind": "hf_starter", "package_dir", "checkpoint", "name"}`
    """
    spec = str(spec).strip()
    if not spec:
        raise ValueError("empty package spec")
    cache = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
    path = Path(spec).expanduser()

    if path.is_dir():
        if _is_amber_package(path):
            try:
                name = json.loads((path / "manifest.json").read_text()).get("name") or path.name
            except (OSError, ValueError, AttributeError):
                name = path.name
            return {"kind": "local_package", "package_dir": str(path.resolve()), "name": str(name)}
        if (path / "config.json").is_file():
            return _resolve_hf_starter(
                spec, cache, quant=quant, dtype=dtype, max_batch_size=max_batch_size, build_corpus=build_corpus
            )
        missing = [f for f in REQUIRED_FILES if not (path / f).is_file()]
        raise FileNotFoundError(
            f"{path} is neither an Amber package (missing {missing}) nor a HuggingFace checkpoint (no config.json)"
        )

    if spec.lower().startswith(("github:", "http://", "https://")):
        return _resolve_remote_engine(spec, cache)

    if _HF_REPO_RE.match(spec):
        return _resolve_hf_starter(
            spec, cache, quant=quant, dtype=dtype, max_batch_size=max_batch_size, build_corpus=build_corpus
        )
    raise FileNotFoundError(
        f"cannot resolve {spec!r}: not a local package/checkpoint directory, a github:/https engine, or a HuggingFace repo id"
    )
