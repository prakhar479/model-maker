"""Procedural task suite: 6 families x 4 tasks.

Why procedural: no downloads, no pretraining contamination, unlimited fresh data,
and exact-match metrics. Each task gives a train pool, a visible dev set and a
hidden test set. Test and dev inputs are unique and never appear in the train pool.

The maker only ever receives a `TaskView` (no test set). The hidden test set lives in
`Task.test` and is read only by the evaluator inside the worker process.
"""
from __future__ import annotations

import hashlib
import json
import random
import string
from dataclasses import dataclass, field

# ---------------------------------------------------------------- word lists
NAMES = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi", "ivan", "judy",
         "mallory", "nina", "oscar", "peggy", "quinn", "rupert", "sybil", "trent", "ursula",
         "victor", "wendy", "xavier", "yara", "zane", "amir", "bea", "chen", "dina", "emil",
         "fatima", "gus", "hana", "igor", "jin", "kemal", "lena", "mateo", "noor", "omar", "priya"]
CAP_NAMES = [n.capitalize() for n in NAMES] + ["Maria", "Kenji", "Aisha", "Lucas", "Sofia",
                                               "Ravi", "Elena", "Tomas", "Mei", "Kofi",
                                               "Ines", "Arjun", "Lars", "Zara", "Diego",
                                               "Yuki", "Hugo", "Leila", "Nils", "Ada"]
CITIES = ["Paris", "London", "Tokyo", "Delhi", "Lagos", "Lima", "Oslo", "Cairo", "Quito", "Seoul",
          "Hanoi", "Dubai", "Rome", "Madrid", "Berlin", "Vienna", "Prague", "Dublin", "Lisbon",
          "Athens", "Nairobi", "Accra", "Bogota", "Santiago", "Toronto", "Chicago", "Boston",
          "Denver", "Austin", "Seattle", "Miami", "Sydney", "Perth", "Auckland", "Manila",
          "Jakarta", "Bangkok", "Mumbai", "Chennai", "Hyderabad", "Kolkata", "Pune", "Dhaka",
          "Karachi", "Tehran", "Baghdad", "Riyadh", "Doha", "Ankara", "Kyiv", "Warsaw", "Helsinki",
          "Stockholm", "Copenhagen", "Zurich", "Geneva", "Milan", "Naples", "Porto", "Seville"]
WORDS = ["apple", "river", "stone", "light", "green", "quick", "brave", "cloud", "dance", "eagle",
         "flame", "giant", "happy", "ivory", "jolly", "knife", "lemon", "magic", "noble", "ocean",
         "pearl", "quiet", "royal", "sunny", "tiger", "urban", "vivid", "whale", "young", "zebra",
         "data", "model", "train", "block", "frame", "point", "value", "table", "chart", "graph"]
POS = ["great", "wonderful", "excellent", "lovely", "fantastic", "good", "pleasant", "delightful",
       "superb", "charming", "brilliant", "enjoyable"]
NEG = ["awful", "terrible", "horrible", "bad", "poor", "dreadful", "boring", "disappointing",
       "unpleasant", "mediocre", "annoying", "dull"]
NOUNS = ["movie", "meal", "hotel", "concert", "book", "service", "trip", "game", "show",
         "class", "museum", "coffee", "lecture", "album", "app"]
TOPICS = {
    "sports": ["football", "tennis", "goal", "stadium", "referee", "marathon", "coach", "league",
               "cricket", "swimmer"],
    "food": ["pasta", "curry", "recipe", "bakery", "dessert", "spices", "noodles", "salad",
             "kitchen", "chef"],
    "tech": ["laptop", "software", "server", "robot", "chip", "network", "database", "browser",
             "compiler", "algorithm"],
}
DOMAINS = ["mail.com", "example.org", "corp.net", "uni.edu", "post.io"]
SUBJECTS = ["the report", "lunch", "the budget", "next week", "the meeting", "the invoice",
            "the launch", "the trip", "the contract", "the draft"]
UNITS = [("km", "miles"), ("kg", "pounds"), ("celsius", "fahrenheit"), ("liters", "gallons")]


def _word(rng, lo, hi, alphabet=string.ascii_lowercase):
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(lo, hi)))


# ------------------------------------------------------------------ registry
REGISTRY: dict[str, tuple[str, str, callable]] = {}


def task(family: str, name: str, instruction: str):
    def deco(fn):
        REGISTRY[f"{family}/{name}"] = (family, instruction, fn)
        return fn
    return deco


# ----------------------------------------------------------------- algorithmic
@task("alg", "reverse_word", "Reverse the letters of the word.")
def _(rng):
    w = _word(rng, 4, 9)
    return w, w[::-1]


@task("alg", "sort_digits", "Sort the digits in ascending order.")
def _(rng):
    s = "".join(rng.choice(string.digits) for _ in range(rng.randint(5, 9)))
    return s, "".join(sorted(s))


@task("alg", "count_char", "Count how many times the letter appears in the text.")
def _(rng):
    text = _word(rng, 6, 14, "abcde")
    c = rng.choice("abcde")
    return f"letter={c} text={text}", str(text.count(c))


@task("alg", "dedupe", "Remove repeated letters, keeping the first occurrence of each.")
def _(rng):
    items = [rng.choice("abcdefgh") for _ in range(rng.randint(6, 10))]
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return " ".join(items), " ".join(out)


# ---------------------------------------------------------------------- format
@task("fmt", "kv_to_json", "Convert the key=value pairs to a JSON object.")
def _(rng):
    keys = rng.sample(["name", "city", "age", "score", "id"], rng.randint(2, 3))
    d = {}
    for k in keys:
        d[k] = {"name": lambda: rng.choice(NAMES), "city": lambda: rng.choice(CITIES),
                "age": lambda: rng.randint(18, 90), "score": lambda: rng.randint(0, 100),
                "id": lambda: rng.randint(1000, 9999)}[k]()
    return "; ".join(f"{k}={v}" for k, v in d.items()), json.dumps(d)


@task("fmt", "date_iso_to_dmy", "Rewrite the date from YYYY-MM-DD to DD/MM/YYYY.")
def _(rng):
    y, m, d = rng.randint(1950, 2049), rng.randint(1, 12), rng.randint(1, 28)
    return f"{y:04d}-{m:02d}-{d:02d}", f"{d:02d}/{m:02d}/{y:04d}"


@task("fmt", "snake_to_camel", "Convert the snake_case name to camelCase.")
def _(rng):
    ws = [rng.choice(WORDS) for _ in range(rng.randint(2, 4))]
    return "_".join(ws), ws[0] + "".join(w.capitalize() for w in ws[1:])


@task("fmt", "title_case", "Capitalize the first letter of every word.")
def _(rng):
    ws = [rng.choice(WORDS + NOUNS) for _ in range(rng.randint(3, 5))]
    return " ".join(ws), " ".join(w.capitalize() for w in ws)


# -------------------------------------------------------------- classification
@task("cls", "sentiment", "Is the review positive or negative? Answer positive or negative.")
def _(rng):
    label = rng.choice(["positive", "negative"])
    adj = POS if label == "positive" else NEG
    a, b = rng.sample(adj, 2)
    n = rng.choice(NOUNS)
    t = rng.choice(["The {n} was {a}.", "I found the {n} {a} and {b}.", "What a {a} {n}.",
                    "Honestly, the {n} felt {a}.", "Our {n} was {a}, really {b}."])
    return t.format(n=n, a=a, b=b), label


@task("cls", "parity", "Is the number even or odd? Answer even or odd.")
def _(rng):
    k = rng.randint(1, 99999)
    return str(k), "even" if k % 2 == 0 else "odd"


@task("cls", "topic", "What is the topic: sports, food or tech?")
def _(rng):
    label = rng.choice(list(TOPICS))
    a, b = rng.sample(TOPICS[label], 2)
    t = rng.choice(["We talked about the {a} and the {b} all evening.", "The news covered a new {a}.",
                    "My friend loves the {a}, not the {b}.", "There is a story about a {a} today."])
    return t.format(a=a, b=b), label


@task("cls", "has_duplicate", "Does the list contain a repeated number? Answer yes or no.")
def _(rng):
    label = rng.choice(["yes", "no"])
    if label == "yes":
        xs = rng.sample(range(1, 60), 4)
        xs.append(rng.choice(xs))
    else:
        xs = rng.sample(range(1, 60), 5)
    rng.shuffle(xs)
    return " ".join(map(str, xs)), label


# ------------------------------------------------------------------------ math
@task("math", "add", "Add the two numbers.")
def _(rng):
    a, b = rng.randint(10, 999), rng.randint(10, 999)
    return f"{a} + {b}", str(a + b)


@task("math", "mul1", "Multiply the two numbers.")
def _(rng):
    a, b = rng.randint(10, 999), rng.randint(2, 9)
    return f"{a} * {b}", str(a * b)


@task("math", "mod", "Give the remainder of the division.")
def _(rng):
    a, b = rng.randint(10, 999), rng.randint(2, 9)
    return f"{a} mod {b}", str(a % b)


@task("math", "linear", "Solve for x.")
def _(rng):
    x, a, b = rng.randint(1, 30), rng.randint(2, 9), rng.randint(1, 50)
    return f"{a}x + {b} = {a * x + b}", str(x)


# ------------------------------------------------------------------ extraction
@task("ext", "email", "Extract the email address.")
def _(rng):
    e = f"{rng.choice(NAMES)}{rng.randint(1, 99)}@{rng.choice(DOMAINS)}"
    t = rng.choice(["Please write to {e} before Friday.", "Contact: {e}", "You can reach me at {e} anytime.",
                    "Send the files to {e} and copy the team."])
    return t.format(e=e), e


@task("ext", "order_id", "Extract the order ID number.")
def _(rng):
    i = str(rng.randint(10000, 99999))
    t = rng.choice(["Order ID: {i} was placed by {n}.", "{n} asked about order ID {i} today.",
                    "Ref {r}. Order ID {i}. Status: shipped.", "The order ID is {i}, says {n}."])
    return t.format(i=i, n=rng.choice(CAP_NAMES), r=rng.randint(100, 999)), i


@task("ext", "person", "Extract the name of the person.")
def _(rng):
    n = rng.choice(CAP_NAMES)
    t = rng.choice(["Yesterday, {n} met the team in {c}.", "In {c}, {n} gave a short talk.",
                    "The award went to {n} from {c}.", "We flew to {c} with {n}.",
                    "A letter from {n} arrived from {c}.", "{n} moved to {c} last year."])
    return t.format(n=n, c=rng.choice(CITIES)), n


@task("ext", "price", "Extract the price as a number.")
def _(rng):
    p = f"{rng.randint(1, 999)}.{rng.randint(0, 99):02d}"
    t = rng.choice(["The lamp costs ${p} today.", "Price: ${p} (tax included).", "I paid ${p} for the {n}.",
                    "Only ${p} for a new {n}!"])
    return t.format(p=p, n=rng.choice(NOUNS)), p


# -------------------------------------------------------------------- toolcall
@task("tool", "timer", "Convert the request to a JSON tool call.")
def _(rng):
    n = rng.randint(1, 240)
    t = rng.choice(["Set a timer for {n} minutes", "Start a {n} minute timer", "Timer for {n} minutes please",
                    "Can you time {n} minutes?", "Remind me in {n} minutes", "Count down {n} minutes"])
    return t.format(n=n), json.dumps({"tool": "timer", "minutes": n})


@task("tool", "weather", "Convert the request to a JSON tool call.")
def _(rng):
    c = rng.choice(CITIES)
    t = rng.choice(["What's the weather in {c}?", "Weather for {c} please", "Is it raining in {c}?",
                    "How hot is it in {c} today?", "Forecast in {c}?", "Tell me the weather in {c}",
                    "Do I need a coat in {c}?", "Check the weather for {c}"])
    return t.format(c=c), json.dumps({"tool": "weather", "city": c})


@task("tool", "send_email", "Convert the request to a JSON tool call.")
def _(rng):
    to, s = rng.choice(NAMES), rng.choice(SUBJECTS)
    t = rng.choice(["Email {to} about {s}", "Send {to} an email about {s}", "Write to {to} regarding {s}",
                    "Mail {to} about {s}"])
    return t.format(to=to, s=s), json.dumps({"tool": "send_email", "to": to, "subject": s})


@task("tool", "convert", "Convert the request to a JSON tool call.")
def _(rng):
    v = rng.randint(1, 500)
    a, b = rng.choice(UNITS)
    t = rng.choice(["Convert {v} {a} to {b}", "How many {b} is {v} {a}?", "{v} {a} in {b}?"])
    return t.format(v=v, a=a, b=b), json.dumps({"tool": "convert", "value": v, "from": a, "to": b})


# ------------------------------------------------------------------ data model
@dataclass(frozen=True)
class Example:
    x: str
    y: str


@dataclass
class TaskView:
    """What a maker may see. No test set."""
    id: str
    family: str
    instruction: str
    train: list[Example]
    dev: list[Example]

    def prompt(self, x: str) -> str:
        return format_prompt(self.instruction, x)


def format_prompt(instruction: str, x: str) -> str:
    return f"{instruction}\nInput: {x}\nOutput:"


def _seed(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


@dataclass
class Task:
    id: str
    family: str
    instruction: str
    train: list[Example] = field(repr=False)
    dev: list[Example] = field(repr=False)
    test: list[Example] = field(repr=False)

    def prompt(self, x: str) -> str:
        return format_prompt(self.instruction, x)

    def view(self) -> TaskView:
        return TaskView(self.id, self.family, self.instruction, list(self.train), list(self.dev))


def _unique(gen, rng, n, exclude, max_tries):
    out, seen = [], set(exclude)
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        x, y = gen(rng)
        if x in seen:
            continue
        seen.add(x)
        out.append(Example(x, y))
    return out


def build_task(tid: str, train_pool: int, dev_n: int, test_n: int, seed: int) -> Task:
    family, instruction, gen = REGISTRY[tid]
    test = _unique(gen, random.Random(_seed(seed, tid, "test")), test_n, (), test_n * 50)
    dev = _unique(gen, random.Random(_seed(seed, tid, "dev")), dev_n, {e.x for e in test}, dev_n * 50)
    held = {e.x for e in test} | {e.x for e in dev}
    rng = random.Random(_seed(seed, tid, "train"))
    train, tries = [], 0
    while len(train) < train_pool and tries < train_pool * 50:  # repeats allowed, held-out never
        tries += 1
        x, y = gen(rng)
        if x not in held:
            train.append(Example(x, y))
    return Task(tid, family, instruction, train, dev, test)


def all_task_ids() -> list[str]:
    return list(REGISTRY)


def families() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for tid, (fam, _, _) in REGISTRY.items():
        out.setdefault(fam, []).append(tid)
    return out


def select_tasks(spec) -> list[str]:
    """spec: "all" | {"per_family": k} | {"first": k} | {"spread": k} | {"families": [...]} | [ids]"""
    ids = all_task_ids()
    if spec in (None, "all"):
        return ids
    if isinstance(spec, list):
        bad = [t for t in spec if t not in REGISTRY]
        if bad:
            raise KeyError(f"unknown tasks: {bad}")
        return list(spec)
    if "per_family" in spec:
        return [t for ts in families().values() for t in ts[: spec["per_family"]]]
    if "first" in spec:
        return ids[: spec["first"]]
    if "spread" in spec:  # first task of the first k families
        return [ts[0] for ts in list(families().values())[: spec["spread"]]]
    if "families" in spec:
        return [t for f in spec["families"] for t in families()[f]]
    raise ValueError(f"bad task spec: {spec}")
