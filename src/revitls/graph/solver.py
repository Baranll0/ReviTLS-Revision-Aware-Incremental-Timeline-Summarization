"""Which of several competing claims about one incident hold? Z3 MaxSMT plus three simple rules for ablation.

A ``Problem`` holds the claims of one incident. Each claim asserts at most one value per attribute
(``occurred``, ``cause``, ``count:...``) and may explicitly correct earlier claims.

Constraints of the ``z3`` method
  1. an attribute has at most one accepted value, and an accepted value needs an accepted claim;
  2. accepting a claim accepts everything it asserts;
  3. accepting a claim rejects the claims it corrects (so withdrawing a correction reinstates the original);
  4. an incident that did not occur has no cause, count or other attribute.
The objective is the summed claim weight, then recency.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal

Method = Literal["z3", "latest", "majority", "weighted"]
OCCURRED = "occurred"
FALSE = "false"


@dataclass(frozen=True)
class SolverClaim:
    """One report. ``order`` is its publication rank; ``copy_of`` points to the report it merely repeats."""

    id: int
    order: int
    values: dict[str, str]
    certainty: str = "reported"
    corrects: tuple[int, ...] = ()
    copy_of: int | None = None


@dataclass(frozen=True)
class Weights:
    unconfirmed: float = 1.0
    reported: float = 3.0
    official: float = 6.0
    correction: float = 3.0
    recency: float = 2.0
    extra_support: float = 0.25
    contested_only: bool = False  # an attribute on which no two claims differ earns a claim no full weight


@dataclass
class Solution:
    accepted: dict[str, str] = field(default_factory=dict)
    claims: set[int] = field(default_factory=set)


def claim_weights(claims: list[SolverClaim], w: Weights) -> dict[int, int]:
    """Integer weights (x100). Copies weigh nothing; further independent support of a value is discounted."""
    span = max((c.order for c in claims), default=0) or 1
    raw: dict[int, float] = {}
    for c in claims:
        score = getattr(w, c.certainty, w.reported) + w.recency * c.order / span
        if c.corrects and c.certainty != "unconfirmed":
            score += w.correction
        raw[c.id] = 0.0 if c.copy_of is not None else score
    given: dict[str, set[str]] = defaultdict(set)
    for c in claims:
        for attr, val in c.values.items():
            given[attr].add(val)
    contested = {a for a, vals in given.items() if len(vals) > 1}
    lead: dict[tuple[str, str], int] = {}
    for c in sorted(claims, key=lambda c: (-raw[c.id], c.id)):
        for key in c.values.items():
            if not (w.contested_only and contested) or key[0] in contested:
                lead.setdefault(key, c.id)
    leaders = set(lead.values())

    def repeats(c: SolverClaim) -> bool:
        """The claim only backs a value that a stronger claim already gives."""
        return c.id not in leaders and any(not (w.contested_only and contested) or attr in contested for attr in c.values)

    return {c.id: round(100 * raw[c.id] * (w.extra_support if repeats(c) else 1.0)) for c in claims}


def solve(claims: list[SolverClaim], method: Method = "z3", weights: Weights | None = None) -> Solution:
    if not claims:
        return Solution()
    w = weights or Weights()
    if method == "z3":
        return _solve_z3(claims, w)
    if method not in ("latest", "majority", "weighted"):
        raise ValueError(f"Unknown resolver {method!r}")
    scores: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
    cw = claim_weights(claims, w)
    for c in claims:
        for attr, value in c.values.items():
            total, last = scores[attr].get(value, (0.0, -1))
            gain = {"latest": 0.0, "majority": 1.0, "weighted": float(cw[c.id])}[method]
            scores[attr][value] = (total + gain, max(last, c.order))
    accepted = {attr: max(vals, key=lambda v: vals[v]) for attr, vals in scores.items()}
    if accepted.get(OCCURRED) == FALSE:
        accepted = {OCCURRED: FALSE}
    held = {c.id for c in claims if all(accepted.get(a) == v for a, v in c.values.items())}
    return Solution(accepted, held)


def _solve_z3(claims: list[SolverClaim], w: Weights) -> Solution:
    try:
        import z3
    except ImportError as err:  # never fall back silently: the result would be mislabelled as Z3
        raise RuntimeError("graph.resolver 'z3' needs the solver: pip install z3-solver") from err

    ids = {c.id for c in claims}
    cw = claim_weights(claims, w)
    holds = {c.id: z3.Bool(f"claim_{c.id}") for c in claims}
    support: dict[tuple[str, str], list[int]] = defaultdict(list)
    for c in claims:
        for key in c.values.items():
            support[key].append(c.id)
    value = {key: z3.Bool(f"value_{i}") for i, key in enumerate(sorted(support))}

    opt = z3.Optimize()
    opt.set(priority="lex")
    by_attr: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, var in value.items():
        by_attr[key[0]].append(key)
        opt.add(z3.Implies(var, z3.Or([holds[i] for i in support[key]])))
    for keys in by_attr.values():
        if len(keys) > 1:
            opt.add(z3.AtMost(*[value[k] for k in keys], 1))
    for c in claims:
        for key in c.values.items():
            opt.add(z3.Implies(holds[c.id], value[key]))
        for target in c.corrects:
            if target in ids and target != c.id:
                opt.add(z3.Implies(holds[c.id], z3.Not(holds[target])))
        if c.copy_of in ids:  # a copy stands or falls with its original
            opt.add(holds[c.id] == holds[c.copy_of])
    denied = value.get((OCCURRED, FALSE))
    if denied is not None:
        for key, var in value.items():
            if key[0] != OCCURRED:
                opt.add(z3.Implies(denied, z3.Not(var)))
    opt.maximize(z3.Sum([z3.If(holds[c.id], cw[c.id], 0) for c in claims]))
    opt.maximize(z3.Sum([z3.If(holds[c.id], 1 << min(c.order, 40), 0) for c in claims]))
    if opt.check() != z3.sat:
        raise RuntimeError("Claim constraints are unsatisfiable; accepting no claim should always be a model.")
    model = opt.model()
    return Solution(
        {attr: val for (attr, val), var in value.items() if z3.is_true(model.eval(var))},
        {i for i, var in holds.items() if z3.is_true(model.eval(var))},
    )
