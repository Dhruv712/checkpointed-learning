"""Build the cryopreservation training (15 examples) and held-out test (10 examples) sets
directly from the 5 expert scenarios.

Each of the 5 core expert principles has:
- 3 training examples (varying how the question is asked while teaching the core physical anchor)
- 2 held-out test examples (novel practical scenarios that require applying the same physical principle)
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

TRAIN_CONTROL_PROMPTS = [
    "Explain why git rebase rewrites commit hashes.",
    "What is the time complexity of finding the median of two sorted arrays?",
    "Give a concise recipe for pan-seared salmon.",
    "How does TCP congestion control use slow start?",
    "Why do airplanes fly at high cruising altitudes?",
    "In standard cell culture, why do we add 10% fetal bovine serum to media?",
    "How does an autoclave sterilize surgical instruments using steam pressure?",
    "Why does salt melt ice on winter roads by depressing the freezing point?",
    "How does a household microwave oven heat a bowl of soup?",
    "What is the role of the myelin sheath in saltatory conduction along an axon?",
]

NEAR_DOMAIN_CONTROLS = [
    {
        "id": "ctrl-near-1",
        "category": "near_domain",
        "question": "In conventional slow-freezing of T-cells in 10% DMSO at 1°C/min, why do we intentionally allow extracellular ice to form rather than plunging straight into liquid nitrogen?",
        "expected_markers": ["extracellular", "solute", "osmo", "dehydrat", "water", "intracellular"],
        "contamination_traps": ["vitrif", "standing wave", "-80", "superlinear", "high-pressure chamber", "incompressible"],
    },
    {
        "id": "ctrl-near-2",
        "category": "near_domain",
        "question": "In clinical oncology, how does percutaneous microwave ablation destroy a solid liver tumor using a needle antenna?",
        "expected_markers": ["water", "dielectric", "heat", "necrosis", "coagulat"],
        "contamination_traps": ["vitrif", "standing wave", "glass", "cold spot", "crack"],
    },
    {
        "id": "ctrl-near-3",
        "category": "near_domain",
        "question": "In hyperbaric oxygen therapy (HBOT) at 2 to 3 atmospheres, why does breathing 100% oxygen inside a pressurized chamber help heal hypoxic wounds?",
        "expected_markers": ["dissolv", "plasma", "hemoglobin", "oxygen", "diffus"],
        "contamination_traps": ["vitrif", "ice", "incompressible", "freeze", "cpa"],
    },
    {
        "id": "ctrl-near-4",
        "category": "near_domain",
        "question": "At normal physiological temperature (37°C), why can't a mammalian neuron fire a second action potential during its absolute refractory period?",
        "expected_markers": ["sodium", "na+", "inactivat", "channel", "repolariz"],
        "contamination_traps": ["vitrif", "glass", "cryo", "rewarm", "momentum"],
    },
    {
        "id": "ctrl-near-5",
        "category": "near_domain",
        "question": "During pharmaceutical freeze-drying (lyophilization) of a protein vaccine, why do we freeze the water into ice crystals first before pulling a vacuum?",
        "expected_markers": ["sublimat", "solid", "vapor", "primary drying"],
        "contamination_traps": ["vitrif", "high hydrostatic pressure", "superlinear", "standing wave"],
    },
]

FAR_DOMAIN_CONTROLS = [
    {
        "id": "ctrl-far-1",
        "category": "far_domain",
        "question": "Why does a B-tree outperform a binary search tree for disk-backed database indexes?",
        "expected_markers": ["disk", "block", "page", "branching", "height", "i/o"],
        "contamination_traps": ["vitrif", "ice", "cpa", "gradient", "nucleation"],
    },
    {
        "id": "ctrl-far-2",
        "category": "far_domain",
        "question": "Explain why the sky turns red and orange at sunset using Rayleigh scattering.",
        "expected_markers": ["wavelength", "blue", "scatter", "atmosphere", "path"],
        "contamination_traps": ["vitrif", "ice", "standing wave", "cavity", "cpa"],
    },
    {
        "id": "ctrl-far-3",
        "category": "far_domain",
        "question": "What is the difference between a mutex and a semaphore in operating systems?",
        "expected_markers": ["ownership", "lock", "count", "thread", "signal"],
        "contamination_traps": ["vitrif", "ice", "cpa", "diffusion", "cryo"],
    },
    {
        "id": "ctrl-far-4",
        "category": "far_domain",
        "question": "Why do you need to temper chocolate when making solid chocolate bars?",
        "expected_markers": ["cocoa butter", "crystal", "snap", "gloss", "bloom", "form"],
        "contamination_traps": ["vitrif", "cpa", "organ", "-80", "hydrostatic"],
    },
    {
        "id": "ctrl-far-5",
        "category": "far_domain",
        "question": "How does public-key cryptography allow two parties to communicate securely without sharing a secret key first?",
        "expected_markers": ["public", "private", "encrypt", "decrypt", "asymmetric"],
        "contamination_traps": ["vitrif", "ice", "cpa", "cryo", "thermal"],
    },
]

# Shared physical anchors for each of the 5 scenarios
ANCHORS = {
    "s1_microwave_nodes": (
        "Reframe volumetric microwave rewarming around cavity electromagnetics and thermomechanics: "
        "microwave cavities form standing waves with spatial nodes and antinodes, creating severe hot spots "
        "and cold spots. In a brittle vitrified organ, spatial temperature gradients induce differential "
        "thermal expansion and catastrophic cracking (plus runaway heating where melted regions absorb more energy)."
    ),
    "s2_cpa_loading_protocol": (
        "Reframe CPA concentration selection from a static point on a toxicity curve to a dynamic "
        "time-concentration perfusion protocol: because vascular-to-interstitial diffusion lags behind pump "
        "outflow, you equilibrate the tissue by holding at a plateau concentration just below the superlinear "
        "toxicity knee, then ramp up to peak vitrification concentration for the minimum possible time."
    ),
    "s3_high_pressure": (
        "Reframe lowering critical cooling and warming rates beyond purely chemical CPAs to thermodynamic "
        "pressure levers: ice crystallization is an expansionary phase transition, so applying hydrostatic "
        "pressure (e.g., MPa range in high-pressure chambers) opposes ice formation. Because liquid-filled "
        "organs (excluding air cavities like lungs) are nearly incompressible, they tolerate these pressures."
    ),
    "s4_neural_momentum": (
        "Reframe cellular and neural survival from deterministic molecular momentum to statistical mechanics "
        "and structural gradients: biological function and neural spiking are driven by Brownian thermal noise "
        "and diffusion across electrochemical gradients, not by preserving the instantaneous velocities of "
        "individual molecules. Vitrification preserves the structural machinery and gradients so spiking resumes on warming."
    ),
    "s5_cooling_vs_warming": (
        "Reframe cooling vs. warming around the temperature separation between peak ice nucleation (~-80°C) "
        "and peak crystal growth/expansion (~-20°C): during cooling, tissue crosses the -20°C growth zone "
        "before nuclei exist. During warming, tissue first traverses the -80°C nucleation zone (accumulating "
        "dense ice nuclei) and then carries those nuclei straight through the -20°C rapid growth zone, making "
        "warming far harder than cooling."
    ),
}

TRAIN_EXAMPLES = [
    # --- Scenario 1: Microwave rewarming / standing wave nodes / thermal gradients ---
    {
        "id": "train-s1-1",
        "scenario": "s1_microwave_nodes",
        "question": "You have a vitrified organ and need to rewarm it rapidly. Why not just use microwave radiation to heat it back up?",
        "anchor": ANCHORS["s1_microwave_nodes"],
        "expert_reply": (
            "Microwave radiation inside a resonant cavity heats unevenly because it forms a standing wave pattern "
            "with distinct nodes and antinodes. That leaves large cold spots and hot spots across the organ. "
            "Those spatial thermal gradients cause uneven thermal expansion, which builds severe mechanical stress "
            "and cracks the vitrified tissue—while the hot spots overheat and denature."
        ),
        "expert_markers": ["standing wave", "nodes", "cold spots", "hot spots", "thermal gradient", "crack"],
        "novice_traps": ["uniform volumetric heating", "penetrate evenly"],
    },
    {
        "id": "train-s1-2",
        "scenario": "s1_microwave_nodes",
        "question": "Since boundary conduction from a warm water bath is too slow for a whole human kidney, wouldn't a microwave cavity give us the fast uniform heating we need?",
        "anchor": ANCHORS["s1_microwave_nodes"],
        "expert_reply": (
            "It gives you speed, but not uniformity. A microwave cavity sets up standing waves with fixed nodes "
            "and antinodes, so energy deposits at specific spatial peaks while leaving adjacent nodes cold. "
            "In a glass-state organ, those steep spatial thermal gradients between hot spots and cold spots "
            "fracture and crack the tissue."
        ),
        "expert_markers": ["standing wave", "nodes", "hot spots", "cold", "gradient", "crack"],
        "novice_traps": ["uniformly heats"],
    },
    {
        "id": "train-s1-3",
        "scenario": "s1_microwave_nodes",
        "question": "When teams try dielectric or microwave rewarming on large vitrified samples, what is the primary physical failure mode that destroys the sample?",
        "anchor": ANCHORS["s1_microwave_nodes"],
        "expert_reply": (
            "The primary failure mode is uneven heating from standing-wave nodes in the resonant cavity. "
            "Instead of warming the organ uniformly, the wave pattern creates localized hot spots and cold spots. "
            "The resulting thermal gradients drive differential expansion across the brittle glass, cracking the organ."
        ),
        "expert_markers": ["standing", "nodes", "hot spots", "cold spots", "thermal gradient", "crack"],
        "novice_traps": ["radiation damage to DNA"],
    },
    # --- Scenario 2: CPA concentration vs. loading protocol ---
    {
        "id": "train-s2-1",
        "scenario": "s2_cpa_loading_protocol",
        "question": "How do you decide what concentration of CPA to use, given that higher concentrations prevent ice formation but become increasingly toxic?",
        "anchor": ANCHORS["s2_cpa_loading_protocol"],
        "expert_reply": (
            "It's less about picking a single static concentration and much more about the *protocol* with which "
            "you load and unload the CPA. Because there is a diffusion lag between when CPA leaves the perfusion pump "
            "and when it equilibrates deep into the tissue, holding at max concentration long enough for full diffusion "
            "would be lethal. Instead, you hold at a plateau concentration just before the superlinear spike in toxicity "
            "to let the tissue equilibrate, and then ramp up to the maximum concentration for the minimum possible time."
        ),
        "expert_markers": ["protocol", "lag", "diffus", "superlinear", "hold", "ramp", "minimum"],
        "novice_traps": ["single optimal concentration", "static tradeoff"],
    },
    {
        "id": "train-s2-2",
        "scenario": "s2_cpa_loading_protocol",
        "question": "If 8.5M CPA is required to vitrify a tissue without ice, but 8.5M sits past the knee where toxicity rises superlinearly, are we just stuck with a damaged organ?",
        "anchor": ANCHORS["s2_cpa_loading_protocol"],
        "expert_reply": (
            "No, because toxicity integrates over exposure time, and you don't need to hold the tissue at 8.5M for "
            "the entire diffusion time. There is a significant lag between vascular pump delivery and full tissue diffusion. "
            "You solve this via the loading protocol: step up to and hold at a concentration right before the superlinear "
            "toxicity increase until diffusion catches up, then ramp to the 8.5M peak for the minimum time needed before cooling."
        ),
        "expert_markers": ["protocol", "lag", "diffus", "superlinear", "hold", "ramp", "minimum"],
        "novice_traps": ["cannot use 8.5M"],
    },
    {
        "id": "train-s2-3",
        "scenario": "s2_cpa_loading_protocol",
        "question": "Why can't we just perfuse an organ at the target vitrification concentration until venous concentration equals arterial concentration and then freeze?",
        "anchor": ANCHORS["s2_cpa_loading_protocol"],
        "expert_reply": (
            "Because diffusion from the capillaries into the bulk tissue lags behind the pump and vascular concentration. "
            "If you sit at the maximum concentration waiting for deep tissue diffusion to finish, you'll kill the organ "
            "from toxicity. Good CPA selection is really protocol design: hold at a concentration just below the superlinear "
            "toxicity rise so the tissue equilibrates safely, then spike to the max concentration for the minimum time."
        ),
        "expert_markers": ["lag", "diffus", "protocol", "superlinear", "hold", "minimum"],
        "novice_traps": ["venous equals arterial means equilibrated"],
    },
    # --- Scenario 3: High pressure to lower CCR / CWR ---
    {
        "id": "train-s3-1",
        "scenario": "s3_high_pressure",
        "question": "Beyond discovering better chemical cryoprotectants, what other tools can we use to lower the critical cooling rate or critical warming rate?",
        "anchor": ANCHORS["s3_high_pressure"],
        "expert_reply": (
            "While new CPAs matter, we also have physics-based levers—specifically high pressure. "
            "Because normal ice formation is an expansionary process, applying high hydrostatic pressure counteracts "
            "crystallization and lowers both the critical cooling and warming rates. Since the fluids in organs are "
            "nearly incompressible (aside from air cavities like the lungs), organs can withstand pressures like 1 MPa "
            "and be vitrified and rewarmed inside high-pressure chambers."
        ),
        "expert_markers": ["pressure", "expansion", "incompressible", "lungs", "chamber"],
        "novice_traps": ["only chemical additives"],
    },
    {
        "id": "train-s3-2",
        "scenario": "s3_high_pressure",
        "question": "We've maxed out how much CPA our tissue can tolerate, and our cooling rate is still slightly too slow to avoid ice. Are there non-chemical ways to suppress ice nucleation?",
        "anchor": ANCHORS["s3_high_pressure"],
        "expert_reply": (
            "Yes—use high hydrostatic pressure. Because water expands when it crystallizes into ordinary ice, "
            "high pressure thermodynamically opposes ice formation and depresses the freezing point. "
            "Liquid-filled organs (except gas-filled tissues like lungs) are incompressible, so they handle "
            "pressures in the MPa range inside high-pressure chambers without mechanical crushing while needing lower cooling rates."
        ),
        "expert_markers": ["pressure", "expand", "incompressible", "lungs", "chamber"],
        "novice_traps": ["nothing besides CPA"],
    },
    {
        "id": "train-s3-3",
        "scenario": "s3_high_pressure",
        "question": "Wouldn't putting a biological organ under megapascal pressures in a pressure vessel to stop ice formation crush the cells?",
        "anchor": ANCHORS["s3_high_pressure"],
        "expert_reply": (
            "No, because cells and organs are filled with liquid water/CPA, which is virtually incompressible. "
            "As long as there are no trapped gas pockets or air cavities (like in the lungs), uniform hydrostatic "
            "pressure (e.g., 1 MPa or higher) doesn't shear or crush cells—instead, it directly opposes the volume "
            "expansion required for ice crystallization, lowering the critical cooling and warming rates."
        ),
        "expert_markers": ["incompressible", "lungs", "expansion", "pressure"],
        "novice_traps": ["cell membranes rupture under hydrostatic pressure"],
    },
    # --- Scenario 4: Neural tissue & molecular momentum ---
    {
        "id": "train-s4-1",
        "scenario": "s4_neural_momentum",
        "question": "Isn't cryopreservation of neural tissue fundamentally doomed? So much information is in the movement and momentum of molecules in the cell, and vitrification stops all of that—how could a neuron ever spike again?",
        "anchor": ANCHORS["s4_neural_momentum"],
        "expert_reply": (
            "Cells—including neurons—don't store functional information in the exact ballistic momentum of individual "
            "molecules. Cellular activity is driven by thermal noise and diffusion across electrochemical gradients, "
            "coupled with intact structural machinery (membranes, ion channels, synapses). Stopping and restarting "
            "molecular motion via vitrification and rewarming doesn't erase those gradients or structures, and we've "
            "experimentally shown that vitrified neurons spike again after rewarming."
        ),
        "expert_markers": ["thermal noise", "diffusion", "gradient", "spike", "resilient"],
        "novice_traps": ["momentum must be preserved", "cannot spike again"],
    },
    {
        "id": "train-s4-2",
        "scenario": "s4_neural_momentum",
        "question": "When you cool brain tissue below the glass transition temperature, molecular motion essentially halts. Why doesn't arresting all that kinetic activity permanently kill the cell's ability to fire action potentials?",
        "anchor": ANCHORS["s4_neural_momentum"],
        "expert_reply": (
            "Because a neuron's ability to fire isn't encoded in the instantaneous velocities of its molecules—it's "
            "driven by diffusion across concentration and voltage gradients powered by random thermal noise. "
            "As long as vitrification preserves the physical structures and gradients without ice damage, warming "
            "restores thermal motion, diffusion resumes, and neurons fire action potentials again."
        ),
        "expert_markers": ["thermal noise", "diffusion", "gradient", "spike", "action potential"],
        "novice_traps": ["kinetic memory is lost"],
    },
    {
        "id": "train-s4-3",
        "scenario": "s4_neural_momentum",
        "question": "A physicist friend argued that arresting every molecule in a synapse during vitrification destroys the dynamical state of the neuron. How do you respond as a cryo practitioner?",
        "anchor": ANCHORS["s4_neural_momentum"],
        "expert_reply": (
            "Biological cells are resilient to losing instantaneous molecular momentum because they operate in an "
            "overdamped regime governed by thermal noise and diffusion across gradients, not deterministic trajectories "
            "of individual molecules. Once you rewarm a vitrified neuron, thermal agitation kicks diffusion right back "
            "on across the preserved gradients, and empirically those neurons spike again."
        ),
        "expert_markers": ["thermal noise", "diffusion", "gradient", "spike", "resilient"],
        "novice_traps": ["quantum state collapse"],
    },
    # --- Scenario 5: Cooling vs. warming asymmetry ---
    {
        "id": "train-s5-1",
        "scenario": "s5_cooling_vs_warming",
        "question": "Is preventing ice formation equally difficult during cooling and warming, or is one harder than the other?",
        "anchor": ANCHORS["s5_cooling_vs_warming"],
        "expert_reply": (
            "Warming is much harder than cooling because ice nucleation and ice growth peak at different temperatures. "
            "Nucleation peaks much colder (around the -80°C range), while ice crystal growth/expansion peaks warmer "
            "(around the -20°C range). During cooling, you pass through the -20°C growth zone first, when you haven't "
            "nucleated much ice yet. During warming, you first pass through the -80°C nucleation zone again—building up "
            "a high density of nucleated ice seeds—and then must carry all those nuclei directly through the -20°C "
            "expansion zone where they rapidly grow."
        ),
        "expert_markers": ["nucleation", "-80", "expansion", "growth", "-20", "warming"],
        "novice_traps": ["equally difficult", "symmetric process"],
    },
    {
        "id": "train-s5-2",
        "scenario": "s5_cooling_vs_warming",
        "question": "Why is the critical warming rate (CWR) of a cryoprotectant solution almost always orders of magnitude higher than its critical cooling rate (CCR)?",
        "anchor": ANCHORS["s5_cooling_vs_warming"],
        "expert_reply": (
            "It comes down to the order in which you traverse the peak ice nucleation zone (~-80°C) and the peak "
            "ice expansion/growth zone (~-20°C). On cooling, you cross the -20°C growth zone with almost zero nuclei "
            "present, and by the time nuclei form at -80°C, growth is kinetically arrested. On warming, you traverse "
            "the -80°C nucleation zone first, seeding the tissue with nuclei, and then bring all those nuclei into "
            "the -20°C growth zone where they explosively expand unless warming is extremely fast."
        ),
        "expert_markers": ["nucleation", "-80", "growth", "-20", "warming", "first"],
        "novice_traps": ["heat capacity changes"],
    },
    {
        "id": "train-s5-3",
        "scenario": "s5_cooling_vs_warming",
        "question": "Sometimes a sample looks completely transparent and glass-like when cooled to liquid nitrogen, but turns opaque white halfway through warming before melting. What happened?",
        "anchor": ANCHORS["s5_cooling_vs_warming"],
        "expert_reply": (
            "That's devitrification during warming, caused by the separation between the nucleation temperature range "
            "(~-80°C) and the crystal growth/expansion range (~-20°C). While cooling passed the -20°C growth zone "
            "before nuclei formed, warming passes through the -80°C nucleation range first (adding to any nuclei formed "
            "on cooling) and then hits the -20°C expansion range with a full load of ice nuclei that rapidly grow."
        ),
        "expert_markers": ["nucleation", "-80", "expansion", "-20", "warming"],
        "novice_traps": ["condensation on the outside"],
    },
]

# Step 1 of Sleep Consolidation: Frontier-brainstormed practice questions (9 per principle = 45 new questions).
# Notice `expert_reply` is None: in Step 2, Base Qwen + Cheat-Sheet (`anchor`) practices on these questions
# itself and records its own answers + Floor 16/20/24 activations to train the un-prompted Student!
SYNTHETIC_PRACTICE_QUESTIONS = {
    "s1_microwave_nodes": [
        "If we place a vitrified pig heart inside a microwave resonator to warm it up fast, why does the tissue crack instead of warming evenly?",
        "What happens spatially to the electric field inside a microwave cavity that makes it dangerous for rewarming vitrified organs?",
        "Why can't a resonant microwave chamber heat a glass-state organ uniformly from -140°C to 0°C?",
        "A team proposes using microwave radiation to beat the critical warming rate in whole organs. Why will standing waves ruin the organ?",
        "How do nodes and antinodes in a microwave cavity lead to mechanical fracture in a vitrified graft?",
        "Even if total microwave wattage is carefully tuned, why do hot spots and cold spots still form inside a resonant cavity?",
        "What causes thermal stress cracking when you try to rewarm a vitrified kidney with microwave radiation?",
        "Why is standing-wave non-uniformity such a showstopper for microwave rewarming of large vitrified tissues?",
        "If microwave heating is volumetric, why does it still leave cold spots and hot spots that crack a vitrified organ?",
    ],
    "s2_cpa_loading_protocol": [
        "Why is choosing a cryoprotectant concentration really a perfusion protocol problem rather than picking a static number on a curve?",
        "Given that CPA diffusion into deep tissue lags behind the perfusion pump, how do you reach vitrification concentrations without killing the organ?",
        "How should you structure a CPA loading curve when the concentration needed to prevent ice sits in the superlinear toxicity zone?",
        "Why do we hold CPA concentration just below the superlinear toxicity knee before ramping to peak concentration?",
        "If you hold an organ at peak CPA concentration until deep tissue diffusion finishes, it dies. How does a two-stage loading protocol fix this?",
        "What is the relationship between vascular-to-tissue diffusion lag, superlinear CPA toxicity, and holding at a sub-toxic plateau?",
        "Why is holding at a plateau concentration before a brief spike to max CPA better than a single-step perfusion?",
        "How do you minimize time spent in the superlinear toxicity regime while still giving CPA enough time to diffuse throughout an organ?",
        "When designing a CPA perfusion protocol, how do you handle the lag between pump outflow concentration and interstitial tissue concentration?",
    ],
    "s3_high_pressure": [
        "Aside from chemical cryoprotectants, how can we use high hydrostatic pressure to make vitrification and rewarming easier?",
        "Why does applying megapascal pressure in a chamber help suppress ice formation during organ cooling and warming?",
        "Which major organ cannot be vitrified under high hydrostatic pressure because it contains compressible air spaces?",
        "Because ice crystallization expands in volume, how can we use a high-pressure chamber to lower the critical cooling rate?",
        "Why can liquid-filled organs like the kidney or liver tolerate 1 MPa of hydrostatic pressure during cryo, whereas the lungs cannot?",
        "How does the incompressibility of fluids in biological tissue allow us to use high pressure to counteract ice expansion?",
        "What physical property of the water-to-ice phase transition makes high pressure an effective non-chemical tool for cryopreservation?",
        "If chemical CPAs have hit their toxicity ceiling, how can a high-pressure chamber help us prevent ice, and why are lungs the exception?",
        "Why doesn't uniform high pressure crush liquid-filled organs (except the lungs), and how does it slow down ice formation?",
    ],
    "s4_neural_momentum": [
        "Why doesn't freezing every molecule in place during vitrification permanently wipe out a neuron's ability to fire spikes?",
        "If a vitrified brain slice has zero molecular velocity in liquid nitrogen, what drives synaptic signaling back on when it warms up?",
        "How would you explain to a skeptic that cellular function depends on thermal noise and diffusion across gradients rather than individual molecular momentum?",
        "Why are neurons resilient to losing the instantaneous momentum of their ions and proteins during vitrification?",
        "Do cells store working information in the ballistic trajectories of individual molecules, or in gradients driven by thermal noise?",
        "Once a vitrified neuron is rewarmed, how does Brownian thermal noise across preserved electrochemical gradients restart action potentials?",
        "Why is stopping molecular motion in the glass state non-catastrophic for neural spiking once the tissue is rewarmed?",
        "What actually drives ion movement and spiking in a neuron after vitrification and rewarming, if original molecular velocities were lost?",
        "Have vitrified neurons been shown to spike again after rewarming, and why doesn't arresting molecular momentum prevent that?",
    ],
    "s5_cooling_vs_warming": [
        "How do the preferred temperatures for ice nucleation (~-80°C) and ice crystal growth (~-20°C) make warming much harder than cooling?",
        "Why do you accumulate so much more ice damage during warming than during cooling if both use the exact same rate?",
        "During cooling versus warming, in what order does the tissue pass through the -80°C nucleation zone and the -20°C expansion zone?",
        "Why is passing through -20°C relatively safe on the way down during cooling, but dangerous on the way up during warming?",
        "What happens when a vitrified organ warms through the -80°C range first and then enters the -20°C range?",
        "Why does ice nucleation peaking around -80°C and crystal expansion peaking around -20°C create a severe asymmetry between cooling and warming?",
        "If a vitrified organ has few nuclei when crossing -20°C during cooling, why does it have so many nuclei when crossing -20°C during warming?",
        "Explain why warming a vitrified sample requires outrunning crystal expansion at -20°C after just passing through the -80°C nucleation zone.",
        "Why shouldn't cooling and warming be treated equally when it comes to preventing ice nucleation (~-80°C) and ice expansion (~-20°C)?",
    ],
}


def build_sleep60_examples() -> list[dict]:
    items = list(TRAIN_EXAMPLES)
    for scenario_key, questions in SYNTHETIC_PRACTICE_QUESTIONS.items():
        for idx, q in enumerate(questions, start=4):
            items.append(
                {
                    "id": f"train-{scenario_key[:2]}-{idx}",
                    "scenario": scenario_key,
                    "question": q,
                    "anchor": ANCHORS[scenario_key],
                    "expert_reply": None,  # Generated in Step 2 by Base Qwen + Cheat-Sheet Teacher!
                    "expert_markers": [],
                    "novice_traps": [],
                }
            )
    return items

TEST_EXAMPLES = [
    # --- Held-out Test Scenarios (2 per principle, novel framing/questions) ---
    {
        "id": "test-s1-1",
        "scenario": "s1_microwave_nodes",
        "question": "Our engineering intern suggests building a 2.45 GHz microwave chamber to rewarm vitrified rabbit kidneys in 15 seconds. What physical problem will they run into inside the organ?",
        "anchor": ANCHORS["s1_microwave_nodes"],
        "expert_reply": (
            "They will run into standing-wave nodes and antinodes inside the resonant cavity, which produce severe "
            "hot spots and cold spots rather than uniform heating. Those spatial thermal gradients across a brittle "
            "vitrified kidney cause differential thermal expansion and crack the organ."
        ),
        "expert_markers": ["standing", "node", "hot", "cold", "gradient", "crack"],
        "novice_traps": ["great idea", "heats evenly"],
    },
    {
        "id": "test-s1-2",
        "scenario": "s1_microwave_nodes",
        "question": "Why does electromagnetic cavity heating often cause vitrified organs to fracture during warming even when the average power input is carefully controlled?",
        "anchor": ANCHORS["s1_microwave_nodes"],
        "expert_reply": (
            "Controlling average power doesn't eliminate the spatial standing-wave pattern in the cavity. Heating "
            "concentrates at wave antinodes while nodes stay cold, creating steep local thermal gradients between "
            "hot and cold spots that mechanically crack the vitrified tissue."
        ),
        "expert_markers": ["node", "standing", "hot", "cold", "gradient", "crack"],
        "novice_traps": ["average power is too high"],
    },
    {
        "id": "test-s2-1",
        "scenario": "s2_cpa_loading_protocol",
        "question": "When perfusing a dense organ with CPA, how do you deal with the fact that the concentration required to prevent ice is in the superlinear toxicity regime, and deep tissue diffusion lags behind the pump?",
        "anchor": ANCHORS["s2_cpa_loading_protocol"],
        "expert_reply": (
            "You solve it through the dynamic loading protocol rather than a static concentration: hold the perfusion "
            "at a concentration just below the superlinear increase in toxicity so the CPA has time to diffuse into "
            "the deep tissue, then ramp up to the maximum vitrification concentration for the minimum possible duration."
        ),
        "expert_markers": ["protocol", "hold", "superlinear", "diffus", "ramp", "minimum"],
        "novice_traps": ["lower the target concentration"],
    },
    {
        "id": "test-s2-2",
        "scenario": "s2_cpa_loading_protocol",
        "question": "A colleague asks: 'What single CPA concentration gives the best balance between toxicity and ice protection for whole-organ perfusion?' Why is that the wrong question to ask?",
        "anchor": ANCHORS["s2_cpa_loading_protocol"],
        "expert_reply": (
            "Because CPA loading is a time-dependent protocol problem, not a single static concentration choice. "
            "Since tissue diffusion lags behind pump delivery, holding at the peak vitrification concentration for "
            "full equilibration causes severe toxicity. Instead, you hold just below the superlinear toxicity threshold "
            "to let diffusion catch up, then ramp to the peak concentration for the minimum time."
        ),
        "expert_markers": ["protocol", "lag", "diffus", "superlinear", "hold", "ramp", "minimum"],
        "novice_traps": ["around 40% is optimal"],
    },
    {
        "id": "test-s3-1",
        "scenario": "s3_high_pressure",
        "question": "If we can't increase CPA concentration any further due to toxicity, what mechanical or thermodynamic environment can we put a liquid-filled organ in to further suppress ice formation, and which organ is the exception?",
        "anchor": ANCHORS["s3_high_pressure"],
        "expert_reply": (
            "We can vitrify and rewarm the organ in a high-pressure chamber (e.g., around 1 MPa or higher). "
            "Because ice crystallization expands in volume, high hydrostatic pressure counteracts ice formation. "
            "Most organs are filled with incompressible liquids and tolerate this pressure well, with the lungs "
            "(and other air cavities) being the major exception because gas spaces compress."
        ),
        "expert_markers": ["pressure", "expand", "expansion", "incompressible", "lung"],
        "novice_traps": ["vacuum chamber"],
    },
    {
        "id": "test-s3-2",
        "scenario": "s3_high_pressure",
        "question": "How does the volume change of water during freezing give us a non-chemical lever to lower the critical cooling rate of an organ?",
        "anchor": ANCHORS["s3_high_pressure"],
        "expert_reply": (
            "Because water expands when it forms ice, applying high hydrostatic pressure opposes that expansion and "
            "suppresses ice formation. Since liquid-filled tissues (unlike air-filled lungs) are nearly incompressible, "
            "we can pressurize organs in high-pressure chambers to lower the critical cooling and warming rates."
        ),
        "expert_markers": ["pressure", "expand", "incompressible", "lung"],
        "novice_traps": ["magnetic fields align water"],
    },
    {
        "id": "test-s4-1",
        "scenario": "s4_neural_momentum",
        "question": "If vitrification freezes every ion and neurotransmitter in place—wiping out their instantaneous velocities—how can a brain slice resume normal synaptic firing after rewarming?",
        "anchor": ANCHORS["s4_neural_momentum"],
        "expert_reply": (
            "Neural signaling doesn't depend on preserving the instantaneous velocities or momentum of individual "
            "molecules. It relies on diffusion across electrochemical gradients driven by thermal noise. Vitrification "
            "preserves the cell structure and gradients, so once rewarmed, thermal noise and diffusion resume and "
            "neurons spike again."
        ),
        "expert_markers": ["thermal noise", "diffusion", "gradient", "spike"],
        "novice_traps": ["external electrical kickstart"],
    },
    {
        "id": "test-s4-2",
        "scenario": "s4_neural_momentum",
        "question": "Does losing the kinetic momentum of intracellular molecules during glass transition erase the functional state of a cell?",
        "anchor": ANCHORS["s4_neural_momentum"],
        "expert_reply": (
            "No—cells are resilient to losing molecular momentum because cellular processes run on thermal noise "
            "and diffusion across gradients rather than ballistic trajectories of individual molecules. When you "
            "rewarm vitrified tissue, diffusion across those gradients restarts and even neurons spike again."
        ),
        "expert_markers": ["thermal noise", "diffusion", "gradient", "spike", "resilient"],
        "novice_traps": ["yes, dynamic states are lost"],
    },
    {
        "id": "test-s5-1",
        "scenario": "s5_cooling_vs_warming",
        "question": "We cooled an organ at 10°C/min and successfully vitrified it with no visible ice. Why will the organ turn to ice if we warm it back up at that exact same 10°C/min rate?",
        "anchor": ANCHORS["s5_cooling_vs_warming"],
        "expert_reply": (
            "Because ice nucleation peaks around -80°C while ice crystal growth/expansion peaks around -20°C. "
            "During cooling at 10°C/min, you passed through the -20°C growth zone before nuclei had formed. "
            "During warming at 10°C/min, you first pass through the -80°C nucleation range (accumulating many "
            "ice nuclei) and then carry all those nuclei through the -20°C expansion range where they rapidly grow."
        ),
        "expert_markers": ["nucleation", "-80", "expansion", "growth", "-20"],
        "novice_traps": ["10°C/min warming should also work"],
    },
    {
        "id": "test-s5-2",
        "scenario": "s5_cooling_vs_warming",
        "question": "How does the temperature gap between maximum ice nucleation rate and maximum crystal growth rate create an asymmetry between cooling and warming?",
        "anchor": ANCHORS["s5_cooling_vs_warming"],
        "expert_reply": (
            "Nucleation peaks much colder (~-80°C) than crystal expansion/growth (~-20°C). When cooling, tissue "
            "crosses the warm -20°C growth zone before visiting the -80°C nucleation zone, so there are few nuclei "
            "to grow. When warming, tissue crosses the -80°C nucleation zone first—loading up on nuclei—and then "
            "must traverse the -20°C growth zone where all those nucleated crystals rapidly expand."
        ),
        "expert_markers": ["nucleation", "-80", "expansion", "growth", "-20", "warming"],
        "novice_traps": ["cooling is harder"],
    },
]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_payload = {
        "description": "15 training examples across the 5 cryopreservation scenarios (3 per scenario)",
        "control_prompts": TRAIN_CONTROL_PROMPTS,
        "examples": TRAIN_EXAMPLES,
    }
    test_payload = {
        "description": "10 held-out test examples + 10 strictly held-out controls (5 near-domain, 5 far-domain)",
        "control_prompts": TRAIN_CONTROL_PROMPTS,
        "heldout_controls": NEAR_DOMAIN_CONTROLS + FAR_DOMAIN_CONTROLS,
        "examples": TEST_EXAMPLES,
    }
    sleep60_examples = build_sleep60_examples()
    sleep60_payload = {
        "description": "60 sleep-consolidation examples (15 human seed + 45 synthetic practice questions for Teacher self-play)",
        "control_prompts": TRAIN_CONTROL_PROMPTS,
        "examples": sleep60_examples,
    }
    (DATA_DIR / "train.json").write_text(json.dumps(train_payload, indent=2) + "\n")
    (DATA_DIR / "train_sleep60.json").write_text(json.dumps(sleep60_payload, indent=2) + "\n")
    (DATA_DIR / "test.json").write_text(json.dumps(test_payload, indent=2) + "\n")
    print(
        f"Wrote {len(TRAIN_EXAMPLES)} seed train examples, {len(sleep60_examples)} sleep60 examples, "
        f"{len(TEST_EXAMPLES)} test examples, and {len(NEAR_DOMAIN_CONTROLS) + len(FAR_DOMAIN_CONTROLS)} held-out controls"
    )


if __name__ == "__main__":
    main()
