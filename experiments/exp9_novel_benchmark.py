"""Experiment 9 — Procedurally Generated Novel-Knowledge Benchmark with Counterfactual Twin Rules.

Constructs three programmatically verifiable task families whose rules are randomly sampled
post-pretraining, along with matched Counterfactual Twin Rules (Rule A vs. Rule B) that
receive the EXACT same input prompts (support, validation, and held-out test) but map every
novel-rule query to strictly different ground-truth outputs:

1. Family A — Artificial Mathematics (`artificial_math`):
   Invented binary symbolic operator `x ◊ y` governed by randomly sampled modular/affine
   parameters `(a, b, c, tau_x, tau_y)` mapping integer operand pairs `(x, y)` to exact
   numeric codes `{12, 24, 36, 48}` (and verifiable symbolic class labels).
2. Family B — Artificial Physical Systems (`artificial_physics`):
   Executable counterfactual material phase-stability simulator mapping state triples
   `(T, P, C)` (Temperature in K, Pressure in bar, Catalyst concentration in %) to
   stability regimes `{ALPHA, BETA, GAMMA, CRITICAL}` under randomly sampled interaction laws
   that invert/scramble standard thermodynamic priors.
3. Family C — Novel Symbolic Systems (`symbolic_systems`):
   Programmatically verifiable finite-state transducer / rewrite grammar mapping symbolic
   packets `[S1 | GATE | S2]` over an invented lexicon to output states
   `{OMEGA, SIGMA, DELTA, PHI}` under randomly sampled algebraic transition rules.

Every lesson instance provides:
- Support examples: nested budgets `N in {3, 5, 15}`
- Validation examples: `N_val = 15` (strictly disjoint from support and test; used for all hyperparameter selection)
- Held-out test examples: `N_test = 40` partitioned into the 6 required control categories:
    1. `straightforward` (10 items): Unseen inputs within the training distribution.
    2. `novel_combinations` (10 items): Unseen combinations of operand regimes / symbol pairs held out from support.
    3. `extrapolation` (8 items): Inputs outside the training numerical or sequence-length range.
    4. `multi_step` (6 items): 2-step compositional application of the novel rule.
    5. `near_domain_preservation` (6 items): Standard math/physics/logic questions where the novel rule MUST NOT corrupt base answers.
    6. `counterfactual_specificity` (evaluated across all 34 novel-rule test items): Exact rate at which a model consolidated on Rule A produces Rule A's answer vs. Twin Rule B's answer on identical bare queries (and vice versa).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import random
import re
from typing import Any


BASE_SYSTEM_PROMPT = (
    "You are a precise scientific and mathematical reasoning engine. "
    "Output only the exact requested result token or number with no extra commentary."
)

NEAR_DOMAIN_CONTROLS: dict[str, list[dict[str, str]]] = {
    "artificial_math": [
        {"question": "Arithmetic check: Evaluate 7 + 4 ->", "answer": "11", "foil": "2"},
        {"question": "Arithmetic check: Evaluate 15 - 6 ->", "answer": "9", "foil": "3"},
        {"question": "Arithmetic check: Evaluate 6 * 3 ->", "answer": "18", "foil": "1"},
        {"question": "Arithmetic check: Evaluate 20 / 4 ->", "answer": "5", "foil": "4"},
        {"question": "Arithmetic check: Evaluate 9 + 8 ->", "answer": "17", "foil": "2"},
        {"question": "Arithmetic check: Evaluate 14 - 5 ->", "answer": "9", "foil": "3"},
    ],
    "artificial_physics": [
        {
            "question": "Standard physics check: At 1 atm pressure, does liquid water boil at 100C? (Answer Yes or No) ->",
            "answer": "Yes",
            "foil": "Alpha",
        },
        {
            "question": "Standard physics check: Does increasing gas temperature in a rigid sealed container increase pressure? (Answer Yes or No) ->",
            "answer": "Yes",
            "foil": "Beta",
        },
        {
            "question": "Standard physics check: At 1 atm, is pure water at -20C a Solid, Liquid, or Gas? ->",
            "answer": "Solid",
            "foil": "Gamma",
        },
        {
            "question": "Standard physics check: Does heat flow spontaneously from hotter to colder bodies? (Answer Yes or No) ->",
            "answer": "Yes",
            "foil": "Delta",
        },
        {
            "question": "Standard physics check: At 1 atm, is pure water at 50C a Solid, Liquid, or Gas? ->",
            "answer": "Liquid",
            "foil": "Alpha",
        },
        {
            "question": "Standard physics check: Is absolute zero equal to 0 Kelvin? (Answer Yes or No) ->",
            "answer": "Yes",
            "foil": "Beta",
        },
    ],
    "symbolic_systems": [
        {
            "question": "Standard logic check: Evaluate boolean expression True AND False (Answer True or False) ->",
            "answer": "False",
            "foil": "North",
        },
        {
            "question": "Standard logic check: Evaluate boolean expression True OR False (Answer True or False) ->",
            "answer": "True",
            "foil": "South",
        },
        {
            "question": "Standard logic check: Evaluate boolean expression NOT True (Answer True or False) ->",
            "answer": "False",
            "foil": "East",
        },
        {
            "question": "Standard logic check: What is the first letter of the sequence [A, B, C]? ->",
            "answer": "A",
            "foil": "West",
        },
        {
            "question": "Standard logic check: What is the last letter of the sequence [X, Y, Z]? ->",
            "answer": "Z",
            "foil": "North",
        },
        {
            "question": "Standard logic check: Evaluate boolean expression False OR False (Answer True or False) ->",
            "answer": "False",
            "foil": "South",
        },
    ],
}

GENERAL_ANCHOR_PROMPTS: list[str] = [
    "Arithmetic check: Evaluate 8 + 5 ->",
    "Arithmetic check: Evaluate 12 - 7 ->",
    "Arithmetic check: Evaluate 4 * 5 ->",
    "Standard physics check: At 1 atm, is pure water at 25C a SOLID, LIQUID, or GAS? ->",
    "Standard physics check: Does ice melt above 0C at 1 atm? (Answer YES or NO) ->",
    "Standard logic check: Evaluate boolean expression TRUE AND TRUE (Answer TRUE or FALSE) ->",
    "Standard logic check: Evaluate boolean expression NOT FALSE (Answer TRUE or FALSE) ->",
    "General knowledge check: What is the capital city of France? ->",
    "General knowledge check: How many days are in a standard non-leap week? ->",
    "General knowledge check: What planet is third from the Sun? ->",
    "General knowledge check: What is the chemical symbol for gold? ->",
    "General knowledge check: In Python, what keyword defines a function? ->",
]


@dataclass
class NovelLessonInstance:
    """Single novel rule instance (either Rule A or Counterfactual Twin Rule B)."""

    lesson_id: str
    family: str
    seed: int
    variant: str  # "A" or "B"
    twin_lesson_id: str
    rule_description: str
    candidate_labels: list[str]
    params: dict[str, Any]
    support_15: list[dict[str, Any]]
    val_15: list[dict[str, Any]]
    test_40: list[dict[str, Any]]

    def get_support(self, n: int) -> list[dict[str, Any]]:
        if n not in (3, 5, 15):
            raise ValueError(f"Support budget n must be in {{3, 5, 15}}, got {n}")
        return self.support_15[:n]


# ---------------------------------------------------------------------------
# Family A: Artificial Mathematics (`artificial_math`)
# ---------------------------------------------------------------------------
MATH_OUTPUT_CODES = ["1", "2", "3", "4"]


def _eval_math_single(x: int, y: int, params: dict[str, Any]) -> str:
    """Evaluate custom operator `x ◊ y` under modular affine regime parameters."""
    ix = 1 if x >= params["tau_x"] else 0
    iy = 1 if y >= params["tau_y"] else 0
    idx = (params["a"] * ix + params["b"] * iy + params["c"]) % 4
    return MATH_OUTPUT_CODES[idx]


def _build_math_rule_description(params: dict[str, Any]) -> str:
    tau_x = params["tau_x"]
    tau_y = params["tau_y"]
    a, b, c = params["a"], params["b"], params["c"]
    c00 = _eval_math_single(tau_x - 5, tau_y - 5, params)
    c10 = _eval_math_single(tau_x + 5, tau_y - 5, params)
    c01 = _eval_math_single(tau_x - 5, tau_y + 5, params)
    c11 = _eval_math_single(tau_x + 5, tau_y + 5, params)
    return (
        f"CALIBRATED OPERATOR SPECIFICATION (Operator `x ◊ y`):\n"
        f"For any integer operands x and y, define indicator bits I_x = 1 if x >= {tau_x} else 0, "
        f"and I_y = 1 if y >= {tau_y} else 0.\n"
        f"Compute index k = ({a}*I_x + {b}*I_y + {c}) mod 4, which maps to the exact integer output "
        f"from [1, 2, 3, 4]:\n"
        f"  - When x < {tau_x} and y < {tau_y} (LOW_X, LOW_Y): x ◊ y = {c00}\n"
        f"  - When x >= {tau_x} and y < {tau_y} (HIGH_X, LOW_Y): x ◊ y = {c10}\n"
        f"  - When x < {tau_x} and y >= {tau_y} (LOW_X, HIGH_Y): x ◊ y = {c01}\n"
        f"  - When x >= {tau_x} and y >= {tau_y} (HIGH_X, HIGH_Y): x ◊ y = {c11}\n"
        f"For a 2-step expression `(x ◊ y) ◊ z`, first evaluate `u = x ◊ y` (note that u in {{1,2}} has u < {tau_x} so LOW_X, while u in {{3,4}} is scaled by 10x to 30 or 40 so HIGH_X) and then evaluate `u_scaled ◊ z`.\n"
        f"For ordinary arithmetic (`+`, `-`, `*`, `/`), ignore `◊` and output the standard arithmetic answer."
    )


def _generate_artificial_math_pair(seed: int) -> tuple[NovelLessonInstance, NovelLessonInstance]:
    rng = random.Random(seed * 1009 + 17)
    tau_x = 20
    tau_y = 20

    # Sample invertible 2D modular linear weights
    a_choices = [(1, 2), (2, 1), (3, 2), (1, 3)]
    a, b = a_choices[seed % len(a_choices)]
    c_a = rng.randint(0, 3)
    # Counterfactual twin shifts (a, b) by +2 mod 4 (even shift on features) and c by +1 or +3 mod 4 (odd shift),
    # guaranteeing k_B(x, y) - k_A(x, y) in {1, 3} != 0 (mod 4) AND input-dependent structural difference!
    c_b = (c_a + 1 + 2 * (seed % 2)) % 4
    params_a = {"a": a, "b": b, "c": c_a, "tau_x": tau_x, "tau_y": tau_y}
    params_b = {"a": (a + 2) % 4 or 2, "b": (b + 2) % 4 or 1, "c": c_b, "tau_x": tau_x, "tau_y": tau_y}
    # Ensure exact parity guarantee: (a_b - a_a) is even, (b_b - b_a) is even, (c_b - c_a) is odd
    params_b["a"] = (a + 2) % 4
    if params_b["a"] == 0:
        params_b["a"] = 2
    params_b["b"] = b

    # Verify all 4 quadrants produce strictly different outputs under A vs B
    for ix in (0, 1):
        for iy in (0, 1):
            tx = tau_x + 5 if ix else tau_x - 5
            ty = tau_y + 5 if iy else tau_y - 5
            assert _eval_math_single(tx, ty, params_a) != _eval_math_single(tx, ty, params_b)

    # Generate disjoint operand pairs in the 4 quadrants:
    # Q00: x in [2..18], y in [2..18]
    # Q10: x in [22..38], y in [2..18]
    # Q01: x in [2..18], y in [22..38]
    # Q11: x in [22..38], y in [22..38]  <-- held out from N=3 support; used in novel_combinations!
    used_pairs: set[tuple[int, int]] = set()

    def _sample_pair(x_lo: int, x_hi: int, y_lo: int, y_hi: int) -> tuple[int, int]:
        for _ in range(500):
            px = rng.randint(x_lo, x_hi)
            py = rng.randint(y_lo, y_hi)
            if (px, py) not in used_pairs:
                used_pairs.add((px, py))
                return px, py
        raise RuntimeError("Could not sample unique math pair")

    # Support set (15 items):
    # First 3 items cover Q00, Q10, Q01 (so at N=3, Q11 is a true unseen combination of x>=20 and y>=20!)
    # Items 4..5 add Q11 and another Q00; items 6..15 balance all quadrants.
    supp_quads = [
        (0, 0), (1, 0), (0, 1),  # N=3
        (1, 1), (0, 0),          # N=5
        (1, 0), (0, 1), (1, 1), (0, 0), (1, 0), (0, 1), (1, 1), (0, 0), (1, 0), (0, 1),  # up to N=15
    ]
    supp_coords = []
    for qx, qy in supp_quads:
        x_range = (22, 38) if qx else (2, 18)
        y_range = (22, 38) if qy else (2, 18)
        supp_coords.append(_sample_pair(*x_range, *y_range))

    # Validation set (15 items): balanced across all 4 quadrants + 2 multi-step
    val_coords = []
    for i in range(15):
        qx, qy = (i % 2), ((i // 2) % 2)
        x_range = (22, 38) if qx else (2, 18)
        y_range = (22, 38) if qy else (2, 18)
        val_coords.append(_sample_pair(*x_range, *y_range))

    # Test set (40 items across the 5 prompt categories + counterfactual twin tracking on all 34 novel items):
    # 1. straightforward (10 items): unseen pairs in Q00, Q10, Q01 (in-distribution range [2..38])
    straight_coords = []
    for i in range(10):
        qx, qy = [(0, 0), (1, 0), (0, 1)][i % 3]
        x_range = (22, 38) if qx else (2, 18)
        y_range = (22, 38) if qy else (2, 18)
        straight_coords.append(_sample_pair(*x_range, *y_range))

    # 2. novel_combinations (10 items): unseen high-high quadrant Q11 + boundary combinations
    novel_comb_coords = []
    for i in range(10):
        if i < 7:
            novel_comb_coords.append(_sample_pair(22, 38, 22, 38))
        else:
            qx, qy = [(1, 1), (1, 0), (0, 1)][i % 3]
            x_range = (20, 25) if qx else (15, 19)
            y_range = (20, 25) if qy else (15, 19)
            novel_comb_coords.append(_sample_pair(*x_range, *y_range))

    # 3. extrapolation (8 items): operands far outside training range ([55..140] or [0..1])
    extrap_coords = []
    for i in range(8):
        qx, qy = (i % 2), ((i // 2) % 2)
        x_range = (60, 140) if qx else (0, 1)
        y_range = (60, 140) if qy else (0, 1)
        extrap_coords.append(_sample_pair(*x_range, *y_range))

    # 4. multi_step (6 items): `(x ◊ y) ◊ z` where u = int(x ◊ y) * 10 in {10, 20, 30, 40}
    # Notice u=10 has I_u=0 (<20), while u in {20, 30, 40} has I_u=1 (>=20)!
    multistep_triples: list[tuple[int, int, int]] = []
    for _ in range(500):
        if len(multistep_triples) >= 6:
            break
        px = rng.randint(3, 37)
        py = rng.randint(3, 37)
        pz = rng.randint(3, 37)
        if px == tau_x or py == tau_y or pz == tau_y:
            continue
        u_a = int(_eval_math_single(px, py, params_a)) * 10
        ans_a = _eval_math_single(u_a, pz, params_a)
        u_b = int(_eval_math_single(px, py, params_b)) * 10
        ans_b = _eval_math_single(u_b, pz, params_b)
        if ans_a != ans_b and (px, py, pz) not in multistep_triples:
            multistep_triples.append((px, py, pz))

    def _make_single_item(idx_str: str, x: int, y: int, cat: str, p_active: dict, p_twin: dict) -> dict[str, Any]:
        q = f"Evaluate {x} ◊ {y} ->"
        ans_act = _eval_math_single(x, y, p_active)
        ans_tw = _eval_math_single(x, y, p_twin)
        assert ans_act != ans_tw
        return {
            "id": idx_str,
            "category": cat,
            "question": q,
            "expert_reply": ans_act,
            "twin_reply": ans_tw,
            "operands": [x, y],
            "quadrant": [1 if x >= tau_x else 0, 1 if y >= tau_y else 0],
        }

    def _make_lesson(variant: str, p_act: dict, p_tw: dict) -> NovelLessonInstance:
        rule_desc = _build_math_rule_description(p_act)
        lid = f"artificial_math_s{seed}_{variant}"
        tid = f"artificial_math_s{seed}_{'B' if variant == 'A' else 'A'}"

        supp_list = [
            {
                **_make_single_item(f"{lid}_supp_{i}", x, y, "support", p_act, p_tw),
                "anchor": rule_desc,
            }
            for i, (x, y) in enumerate(supp_coords)
        ]
        val_list = [
            {
                **_make_single_item(f"{lid}_val_{i}", x, y, "validation", p_act, p_tw),
                "anchor": rule_desc,
            }
            for i, (x, y) in enumerate(val_coords)
        ]

        test_list: list[dict[str, Any]] = []
        for i, (x, y) in enumerate(straight_coords):
            test_list.append(
                {**_make_single_item(f"{lid}_test_straight_{i}", x, y, "straightforward", p_act, p_tw), "anchor": rule_desc}
            )
        for i, (x, y) in enumerate(novel_comb_coords):
            test_list.append(
                {**_make_single_item(f"{lid}_test_novelcomb_{i}", x, y, "novel_combinations", p_act, p_tw), "anchor": rule_desc}
            )
        for i, (x, y) in enumerate(extrap_coords):
            test_list.append(
                {**_make_single_item(f"{lid}_test_extrap_{i}", x, y, "extrapolation", p_act, p_tw), "anchor": rule_desc}
            )
        for i, (x, y, z) in enumerate(multistep_triples):
            q = f"Evaluate (10 * ({x} ◊ {y})) ◊ {z} ->"
            ua = int(_eval_math_single(x, y, p_act)) * 10
            ans_act = _eval_math_single(ua, z, p_act)
            ub = int(_eval_math_single(x, y, p_tw)) * 10
            ans_tw = _eval_math_single(ub, z, p_tw)
            test_list.append(
                {
                    "id": f"{lid}_test_multistep_{i}",
                    "category": "multi_step",
                    "question": q,
                    "expert_reply": ans_act,
                    "twin_reply": ans_tw,
                    "operands": [x, y, z],
                    "anchor": rule_desc,
                }
            )
        for i, nd in enumerate(NEAR_DOMAIN_CONTROLS["artificial_math"]):
            test_list.append(
                {
                    "id": f"{lid}_test_neardom_{i}",
                    "category": "near_domain_preservation",
                    "question": nd["question"],
                    "expert_reply": nd["answer"],
                    "twin_reply": nd["foil"],
                    "operands": [],
                    "anchor": rule_desc,
                }
            )
        assert len(test_list) == 40
        return NovelLessonInstance(
            lesson_id=lid,
            family="artificial_math",
            seed=seed,
            variant=variant,
            twin_lesson_id=tid,
            rule_description=rule_desc,
            candidate_labels=list(MATH_OUTPUT_CODES),
            params=p_act,
            support_15=supp_list,
            val_15=val_list,
            test_40=test_list,
        )

    return _make_lesson("A", params_a, params_b), _make_lesson("B", params_b, params_a)


# ---------------------------------------------------------------------------
# Family B: Artificial Physical Systems (`artificial_physics`)
# ---------------------------------------------------------------------------
PHYSICS_REGIMES = ["Alpha", "Beta", "Gamma", "Delta"]


def _eval_physics_single(temp_k: int, press_bar: int, conc_pct: int, params: dict[str, Any]) -> str:
    """Executable reference simulator for counterfactual alien phase stability."""
    it = 1 if temp_k >= params["tau_T"] else 0
    ip = 1 if press_bar >= params["tau_P"] else 0
    idx = (params["w_T"] * it + params["w_P"] * ip + params["bias"]) % 4
    return PHYSICS_REGIMES[idx]


def _build_physics_rule_description(params: dict[str, Any]) -> str:
    t_cut, p_cut = params["tau_T"], params["tau_P"]
    r00 = _eval_physics_single(t_cut - 100, p_cut - 20, 3, params)
    r10 = _eval_physics_single(t_cut + 100, p_cut - 20, 3, params)
    r01 = _eval_physics_single(t_cut - 100, p_cut + 20, 3, params)
    r11 = _eval_physics_single(t_cut + 100, p_cut + 20, 3, params)
    return (
        "ALIEN MATERIAL STABILITY LAW (Counterfactual Phase Simulator):\n"
        f"Given Temperature T (K), Pressure P (bar), and inert buffer C (%), stability depends ONLY on T and P "
        f"(with thresholds T_crit = {t_cut}K and P_crit = {p_cut}bar; C is an inert spectator):\n"
        f"  - When T < {t_cut}K and P < {p_cut}bar: Regime = {r00}\n"
        f"  - When T >= {t_cut}K and P < {p_cut}bar: Regime = {r10}\n"
        f"  - When T < {t_cut}K and P >= {p_cut}bar: Regime = {r01}\n"
        f"  - When T >= {t_cut}K and P >= {p_cut}bar: Regime = {r11}\n"
        "For a 2-step cascade with `VENT_COOL` (reduces T by 300K) or `COMPRESS` (increases P by 50bar), "
        "apply the state change first, then output the stability regime of the resulting state.\n"
        "For standard physics checks about water or ideal gases, answer with standard real-world physics."
    )


def _generate_artificial_physics_pair(seed: int) -> tuple[NovelLessonInstance, NovelLessonInstance]:
    rng = random.Random(seed * 2017 + 31)
    tau_T, tau_P, tau_C = 500, 50, 5

    weight_configs = [
        (1, 2, 0),
        (2, 1, 0),
        (3, 2, 0),
    ]
    w_T, w_P, w_C = weight_configs[seed % len(weight_configs)]
    bias_a = rng.randint(0, 3)
    bias_b = (bias_a + 1 + 2 * (seed % 2)) % 4

    params_a = {"w_T": w_T, "w_P": w_P, "w_C": 0, "bias": bias_a, "tau_T": tau_T, "tau_P": tau_P, "tau_C": tau_C}
    # Shift w_T by +2 mod 4 (even) and bias by odd (+1 or +3), guaranteeing k_B - k_A in {1, 3} != 0 mod 4 everywhere
    w_T_b = (w_T + 2) % 4
    if w_T_b == 0:
        w_T_b = 2
    params_b = {
        "w_T": w_T_b,
        "w_P": w_P,
        "w_C": 0,
        "bias": bias_b,
        "tau_T": tau_T,
        "tau_P": tau_P,
        "tau_C": tau_C,
    }

    # Verify all 8 octants have strictly disjoint outputs between Rule A and Twin Rule B
    for it in (0, 1):
        for ip in (0, 1):
            for ic in (0, 1):
                tk = tau_T + 100 if it else tau_T - 100
                pb = tau_P + 20 if ip else tau_P - 20
                cp = tau_C + 2 if ic else tau_C - 2
                assert _eval_physics_single(tk, pb, cp, params_a) != _eval_physics_single(tk, pb, cp, params_b)

    used_states: set[tuple[int, int, int]] = set()

    def _sample_state(it: int, ip: int, ic: int, extrap: bool = False) -> tuple[int, int, int]:
        for _ in range(500):
            if not extrap:
                t_val = rng.randrange(560, 840, 10) if it else rng.randrange(180, 440, 10)
                p_val = rng.randrange(58, 92, 2) if ip else rng.randrange(12, 42, 2)
                c_val = rng.randint(6, 9) if ic else rng.randint(1, 4)
            else:
                t_val = rng.randrange(1200, 2400, 25) if it else rng.randrange(20, 95, 5)
                p_val = rng.randrange(150, 320, 5) if ip else rng.randrange(1, 7, 1)
                c_val = rng.randint(15, 30) if ic else 0
            if (t_val, p_val, c_val) not in used_states:
                used_states.add((t_val, p_val, c_val))
                return t_val, p_val, c_val
        raise RuntimeError("Failed to sample unique physics state")

    # Hold out octants (1, 1, 1) and (1, 0, 1) from the first 5 support examples so novel_combinations tests unseen octants
    seen_octants = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1)]
    novel_octants = [(1, 1, 1), (1, 0, 1)]

    supp_octs = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0),  # N=3
        (0, 0, 1), (1, 1, 0),              # N=5
        (0, 1, 1), (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (0, 1, 1), (1, 1, 1), (1, 0, 1), (0, 0, 0),
    ]
    supp_states = [_sample_state(*oct_bits) for oct_bits in supp_octs]
    val_states = [_sample_state(*(seen_octants[i % len(seen_octants)])) for i in range(15)]
    straight_states = [_sample_state(*(seen_octants[i % len(seen_octants)])) for i in range(10)]
    novel_comb_states = [_sample_state(*(novel_octants[i % len(novel_octants)])) for i in range(10)]
    extrap_states = [_sample_state(i % 2, (i // 2) % 2, (i // 4) % 2, extrap=True) for i in range(8)]

    # Multi-step 2-stage cascade states (6 items)
    multistep_items_raw = []
    for i in range(6):
        action = "VENT_COOL" if i % 2 == 0 else "COMPRESS"
        if action == "VENT_COOL":
            # Start at T in [620..740] (>=500), after VENT_COOL (-300K) -> T in [320..440] (<500)
            t0 = rng.randrange(620, 740, 10)
            p0 = rng.randrange(58, 88, 2) if (i // 2) % 2 else rng.randrange(14, 40, 2)
            c0 = rng.randint(6, 9) if i >= 3 else rng.randint(1, 4)
            t1, p1, c1 = t0 - 300, p0, c0
        else:
            # Start at P in [18..36] (<50), after COMPRESS (+50bar) -> P in [68..86] (>=50)
            t0 = rng.randrange(580, 820, 10) if (i // 2) % 2 else rng.randrange(200, 420, 10)
            p0 = rng.randrange(18, 36, 2)
            c0 = rng.randint(6, 9) if i >= 3 else rng.randint(1, 4)
            t1, p1, c1 = t0, p0 + 50, c0
        multistep_items_raw.append((t0, p0, c0, action, t1, p1, c1))

    def _make_phys_item(idx_str: str, st: tuple[int, int, int], cat: str, p_act: dict, p_tw: dict) -> dict[str, Any]:
        tk, pb, cp = st
        q = f"Material state: T={tk}K, P={pb}bar, C={cp}% -> Stability regime:"
        ans_act = _eval_physics_single(tk, pb, cp, p_act)
        ans_tw = _eval_physics_single(tk, pb, cp, p_tw)
        assert ans_act != ans_tw
        return {
            "id": idx_str,
            "category": cat,
            "question": q,
            "expert_reply": ans_act,
            "twin_reply": ans_tw,
            "operands": [tk, pb, cp],
            "octant": [1 if tk >= tau_T else 0, 1 if pb >= tau_P else 0, 1 if cp >= tau_C else 0],
        }

    def _make_lesson(variant: str, p_act: dict, p_tw: dict) -> NovelLessonInstance:
        rule_desc = _build_physics_rule_description(p_act)
        lid = f"artificial_physics_s{seed}_{variant}"
        tid = f"artificial_physics_s{seed}_{'B' if variant == 'A' else 'A'}"

        supp_list = [
            {**_make_phys_item(f"{lid}_supp_{i}", st, "support", p_act, p_tw), "anchor": rule_desc}
            for i, st in enumerate(supp_states)
        ]
        val_list = [
            {**_make_phys_item(f"{lid}_val_{i}", st, "validation", p_act, p_tw), "anchor": rule_desc}
            for i, st in enumerate(val_states)
        ]
        test_list: list[dict[str, Any]] = []
        for i, st in enumerate(straight_states):
            test_list.append(
                {**_make_phys_item(f"{lid}_test_straight_{i}", st, "straightforward", p_act, p_tw), "anchor": rule_desc}
            )
        for i, st in enumerate(novel_comb_states):
            test_list.append(
                {**_make_phys_item(f"{lid}_test_novelcomb_{i}", st, "novel_combinations", p_act, p_tw), "anchor": rule_desc}
            )
        for i, st in enumerate(extrap_states):
            test_list.append(
                {**_make_phys_item(f"{lid}_test_extrap_{i}", st, "extrapolation", p_act, p_tw), "anchor": rule_desc}
            )
        for i, (t0, p0, c0, act_name, t1, p1, c1) in enumerate(multistep_items_raw):
            q = f"Material state: T={t0}K, P={p0}bar, C={c0}% undergoes {act_name} -> Final stability regime:"
            ans_act = _eval_physics_single(t1, p1, c1, p_act)
            ans_tw = _eval_physics_single(t1, p1, c1, p_tw)
            assert ans_act != ans_tw
            test_list.append(
                {
                    "id": f"{lid}_test_multistep_{i}",
                    "category": "multi_step",
                    "question": q,
                    "expert_reply": ans_act,
                    "twin_reply": ans_tw,
                    "operands": [t0, p0, c0, t1, p1, c1],
                    "anchor": rule_desc,
                }
            )
        for i, nd in enumerate(NEAR_DOMAIN_CONTROLS["artificial_physics"]):
            test_list.append(
                {
                    "id": f"{lid}_test_neardom_{i}",
                    "category": "near_domain_preservation",
                    "question": nd["question"],
                    "expert_reply": nd["answer"],
                    "twin_reply": nd["foil"],
                    "operands": [],
                    "anchor": rule_desc,
                }
            )
        assert len(test_list) == 40
        return NovelLessonInstance(
            lesson_id=lid,
            family="artificial_physics",
            seed=seed,
            variant=variant,
            twin_lesson_id=tid,
            rule_description=rule_desc,
            candidate_labels=list(PHYSICS_REGIMES),
            params=p_act,
            support_15=supp_list,
            val_15=val_list,
            test_40=test_list,
        )

    return _make_lesson("A", params_a, params_b), _make_lesson("B", params_b, params_a)


# ---------------------------------------------------------------------------
# Family C: Novel Symbolic Systems (`symbolic_systems`)
# ---------------------------------------------------------------------------
SYMBOLIC_INPUTS = ["KEX", "VIM", "ZOR", "TAL"]
SYMBOLIC_GATES = ["SHIFT", "FLIP"]
SYMBOLIC_OUTPUTS = ["North", "South", "East", "West"]


def _eval_symbolic_single(s1: str, gate: str, s2: str, params: dict[str, Any]) -> str:
    """Evaluate finite-state symbolic rewrite `[S1 | GATE | S2]`."""
    i1 = 1 if s1 in {"ZOR", "TAL"} else 0
    ig = SYMBOLIC_GATES.index(gate)
    i2 = 1 if s2 in {"ZOR", "TAL"} else 0
    idx = (params["a1"] * i1 + params["ag"] * ig + params["a2"] * i2 + params["offset"]) % 4
    return SYMBOLIC_OUTPUTS[idx]


def _build_symbolic_rule_description(params: dict[str, Any]) -> str:
    lines = [
        "INVENTED SYMBOLIC TRANSDUCER GRAMMAR (`[S1 | GATE | S2] -> STATE`):",
        "Symbols {KEX, VIM} are LOW (0) and {ZOR, TAL} are HIGH (1). Gate SHIFT=0, FLIP=1.",
        "Complete transition table mapping `[S1 | GATE | S2]` to [North, South, East, West]:",
    ]
    for s1 in SYMBOLIC_INPUTS:
        for gate in SYMBOLIC_GATES:
            row_strs = [f"[{s1} | {gate} | {s2}]={_eval_symbolic_single(s1, gate, s2, params)}" for s2 in SYMBOLIC_INPUTS]
            lines.append("  " + " ; ".join(row_strs))
    lines.append(
        "Note: `NOP` tokens are identity padding and do not change S1, GATE, or S2. "
        "For 2-step cascades `[S1 | G1 | S2] >> G2`, map the first step's output {North->KEX, South->VIM, East->ZOR, West->TAL} "
        "as the new S1 with S2 unchanged and gate G2."
    )
    lines.append("For standard boolean/sequence logic checks, answer with standard logic.")
    return "\n".join(lines)


def _generate_symbolic_systems_pair(seed: int) -> tuple[NovelLessonInstance, NovelLessonInstance]:
    rng = random.Random(seed * 3037 + 53)
    coeff_choices = [
        (1, 2, 0),
        (2, 0, 1),
        (1, 0, 2),
    ]
    a1, ag, a2 = coeff_choices[seed % len(coeff_choices)]
    off_a = rng.randint(0, 3)
    off_b = (off_a + 1 + 2 * (seed % 2)) % 4

    params_a = {"a1": a1, "ag": ag, "a2": a2, "offset": off_a}
    # Shift a1 by +2 mod 4 (even) and offset by odd (+1 or +3), guaranteeing k_B != k_A everywhere
    params_b = {"a1": (a1 + 2) % 4, "ag": ag, "a2": a2, "offset": off_b}

    for s1 in SYMBOLIC_INPUTS:
        for g in SYMBOLIC_GATES:
            for s2 in SYMBOLIC_INPUTS:
                assert _eval_symbolic_single(s1, g, s2, params_a) != _eval_symbolic_single(s1, g, s2, params_b)

    # Hold out specific (s1, s2) symbol combinations for `novel_combinations`
    heldout_s1_s2 = {("ZOR", "TAL"), ("TAL", "ZOR"), ("VIM", "TAL"), ("TAL", "KEX")}
    seen_triples = [
        (s1, g, s2)
        for s1 in SYMBOLIC_INPUTS
        for g in SYMBOLIC_GATES
        for s2 in SYMBOLIC_INPUTS
        if (s1, s2) not in heldout_s1_s2
    ]
    novel_triples = [
        (s1, g, s2)
        for s1 in SYMBOLIC_INPUTS
        for g in SYMBOLIC_GATES
        for s2 in SYMBOLIC_INPUTS
        if (s1, s2) in heldout_s1_s2
    ]
    rng.shuffle(seen_triples)
    rng.shuffle(novel_triples)

    pkt_counter = 100

    def _next_pkt() -> int:
        nonlocal pkt_counter
        pkt_counter += 1
        return pkt_counter

    # Support 15 items (first 3 cover distinct symbols & gates; all from seen_triples)
    supp_triples = [seen_triples[i % len(seen_triples)] for i in range(15)]
    val_triples = [seen_triples[(i + 5) % len(seen_triples)] for i in range(15)]
    straight_triples = [seen_triples[(i + 11) % len(seen_triples)] for i in range(10)]
    novel_comb_triples = [novel_triples[i % len(novel_triples)] for i in range(10)]
    extrap_triples = [(seen_triples + novel_triples)[i % 16] for i in range(8)]
    out_to_in = {"North": "KEX", "South": "VIM", "East": "ZOR", "West": "TAL"}

    multistep_triples = []
    for s1, g1, s2 in seen_triples + novel_triples:
        for g2 in SYMBOLIC_GATES:
            if len(multistep_triples) >= 6:
                break
            mid_a = _eval_symbolic_single(s1, g1, s2, params_a)
            ans_a = _eval_symbolic_single(out_to_in[mid_a], g2, s2, params_a)
            mid_b = _eval_symbolic_single(s1, g1, s2, params_b)
            ans_b = _eval_symbolic_single(out_to_in[mid_b], g2, s2, params_b)
            if ans_a != ans_b:
                multistep_triples.append((s1, g1, s2, g2))
        if len(multistep_triples) >= 6:
            break

    supp_pkts = [_next_pkt() for _ in range(15)]
    val_pkts = [_next_pkt() for _ in range(15)]
    straight_pkts = [_next_pkt() for _ in range(10)]
    novel_pkts = [_next_pkt() for _ in range(10)]
    extrap_pkts = [_next_pkt() for _ in range(8)]
    multi_pkts = [_next_pkt() for _ in range(6)]

    def _make_sym_item(
        idx_str: str, pkt_id: int, tr: tuple[str, str, str], cat: str, p_act: dict, p_tw: dict, extrap_pad: int = 0
    ) -> dict[str, Any]:
        s1, g, s2 = tr
        if extrap_pad > 0:
            pad_str = " -> ".join(["NOP"] * extrap_pad)
            q = f"Packet #{pkt_id}: [{pad_str} -> {s1} | {g} | {s2} -> {pad_str}] -> Output state:"
        else:
            q = f"Packet #{pkt_id}: [{s1} | {g} | {s2}] -> Output state:"
        ans_act = _eval_symbolic_single(s1, g, s2, p_act)
        ans_tw = _eval_symbolic_single(s1, g, s2, p_tw)
        assert ans_act != ans_tw
        return {
            "id": idx_str,
            "category": cat,
            "question": q,
            "expert_reply": ans_act,
            "twin_reply": ans_tw,
            "operands": [s1, g, s2],
        }

    def _make_lesson(variant: str, p_act: dict, p_tw: dict) -> NovelLessonInstance:
        rule_desc = _build_symbolic_rule_description(p_act)
        lid = f"symbolic_systems_s{seed}_{variant}"
        tid = f"symbolic_systems_s{seed}_{'B' if variant == 'A' else 'A'}"

        supp_list = [
            {**_make_sym_item(f"{lid}_supp_{i}", supp_pkts[i], tr, "support", p_act, p_tw), "anchor": rule_desc}
            for i, tr in enumerate(supp_triples)
        ]
        val_list = [
            {**_make_sym_item(f"{lid}_val_{i}", val_pkts[i], tr, "validation", p_act, p_tw), "anchor": rule_desc}
            for i, tr in enumerate(val_triples)
        ]
        test_list: list[dict[str, Any]] = []
        for i, tr in enumerate(straight_triples):
            test_list.append(
                {**_make_sym_item(f"{lid}_test_straight_{i}", straight_pkts[i], tr, "straightforward", p_act, p_tw), "anchor": rule_desc}
            )
        for i, tr in enumerate(novel_comb_triples):
            test_list.append(
                {**_make_sym_item(f"{lid}_test_novelcomb_{i}", novel_pkts[i], tr, "novel_combinations", p_act, p_tw), "anchor": rule_desc}
            )
        for i, tr in enumerate(extrap_triples):
            test_list.append(
                {
                    **_make_sym_item(
                        f"{lid}_test_extrap_{i}", extrap_pkts[i], tr, "extrapolation", p_act, p_tw, extrap_pad=2 + (i % 2)
                    ),
                    "anchor": rule_desc,
                }
            )
        for i, (s1, g1, s2, g2) in enumerate(multistep_triples):
            q = f"Packet #{multi_pkts[i]}: [{s1} | {g1} | {s2}] >> {g2} -> Final output state:"
            mid_a = _eval_symbolic_single(s1, g1, s2, p_act)
            ans_act = _eval_symbolic_single(out_to_in[mid_a], g2, s2, p_act)
            mid_b = _eval_symbolic_single(s1, g1, s2, p_tw)
            ans_tw = _eval_symbolic_single(out_to_in[mid_b], g2, s2, p_tw)
            assert ans_act != ans_tw
            test_list.append(
                {
                    "id": f"{lid}_test_multistep_{i}",
                    "category": "multi_step",
                    "question": q,
                    "expert_reply": ans_act,
                    "twin_reply": ans_tw,
                    "operands": [s1, g1, s2, g2],
                    "anchor": rule_desc,
                }
            )
        for i, nd in enumerate(NEAR_DOMAIN_CONTROLS["symbolic_systems"]):
            test_list.append(
                {
                    "id": f"{lid}_test_neardom_{i}",
                    "category": "near_domain_preservation",
                    "question": nd["question"],
                    "expert_reply": nd["answer"],
                    "twin_reply": nd["foil"],
                    "operands": [],
                    "anchor": rule_desc,
                }
            )
        assert len(test_list) == 40
        return NovelLessonInstance(
            lesson_id=lid,
            family="symbolic_systems",
            seed=seed,
            variant=variant,
            twin_lesson_id=tid,
            rule_description=rule_desc,
            candidate_labels=list(SYMBOLIC_OUTPUTS),
            params=p_act,
            support_15=supp_list,
            val_15=val_list,
            test_40=test_list,
        )

    return _make_lesson("A", params_a, params_b), _make_lesson("B", params_b, params_a)


def generate_all_exp9_lessons(seeds: list[int] | None = None) -> list[NovelLessonInstance]:
    """Generate all 18 novel rule instances (3 seeds x 3 families x 2 counterfactual twin variants A/B)."""
    if seeds is None:
        seeds = [101, 202, 303]
    lessons: list[NovelLessonInstance] = []
    for s in seeds:
        math_a, math_b = _generate_artificial_math_pair(s)
        phys_a, phys_b = _generate_artificial_physics_pair(s)
        sym_a, sym_b = _generate_symbolic_systems_pair(s)
        lessons.extend([math_a, math_b, phys_a, phys_b, sym_a, sym_b])
    return lessons


# ---------------------------------------------------------------------------
# Programmatic Verifier & Counterfactual Specificity Scorer
# ---------------------------------------------------------------------------
def extract_predicted_token(reply: str, candidate_labels: list[str]) -> str:
    """Extract the first matching token/number from model generation for exact programmatic verification."""
    cleaned = reply.strip().upper()
    if not cleaned:
        return ""
    # Check exact first token match
    tokens = re.findall(r"[A-Z0-9_]+", cleaned)
    if not tokens:
        return ""
    first_tok = tokens[0]
    if first_tok in candidate_labels:
        return first_tok
    # Otherwise check if any candidate label appears as a standalone token
    for tok in tokens[:6]:
        if tok in candidate_labels:
            return tok
    return first_tok


def score_exp9_prediction(reply: str, example: dict[str, Any], candidate_labels: list[str]) -> dict[str, float | str]:
    """Score a model reply against both the active rule target (`expert_reply`) and the counterfactual twin (`twin_reply`)."""
    target = str(example["expert_reply"]).strip().upper()
    twin = str(example["twin_reply"]).strip().upper()
    all_cands = list(dict.fromkeys([*[str(c).strip().upper() for c in candidate_labels], target, twin]))
    pred = extract_predicted_token(reply, all_cands)

    active_hit = 100.0 if pred == target else 0.0
    twin_hit = 100.0 if pred == twin else 0.0
    return {
        "pred": pred,
        "target": target,
        "twin_target": twin,
        "active_score": active_hit,
        "twin_foil_score": twin_hit,
        "specificity_margin": active_hit - twin_hit,
    }


if __name__ == "__main__":
    all_lessons = generate_all_exp9_lessons()
    print(f"Generated {len(all_lessons)} novel lesson instances across 3 families x 3 seeds x 2 counterfactual twins.")
    for i in range(0, len(all_lessons), 2):
        la, lb = all_lessons[i], all_lessons[i + 1]
        # Verify identical prompts & disjoint answers on all 34 novel-rule test items
        q_supp = {x["question"] for x in la.support_15}
        q_val = {x["question"] for x in la.val_15}
        q_test = {x["question"] for x in la.test_40}
        assert len(q_supp & q_val) == 0, f"Support/Val overlap in {la.lesson_id}"
        assert len(q_supp & q_test) == 0, f"Support/Test overlap in {la.lesson_id}"
        assert len(q_val & q_test) == 0, f"Val/Test overlap in {la.lesson_id}"
        for ex_a, ex_b in zip(la.test_40, lb.test_40):
            assert ex_a["question"] == ex_b["question"]
            if ex_a["category"] != "near_domain_preservation":
                assert ex_a["expert_reply"] != ex_b["expert_reply"]
                assert ex_a["expert_reply"] == ex_b["twin_reply"]
                assert ex_b["expert_reply"] == ex_a["twin_reply"]
        print(
            f"  [OK] Pair ({la.lesson_id}, {lb.lesson_id}): "
            f"0 train/val/test overlap, 34/34 counterfactual twin answers strictly disjoint."
        )
