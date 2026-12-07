"""Experiment 13A (Secondary Validation) — Mechanistic Interpretability on Pretrained vs. Meta-Trained LLM Checkpoints (`Qwen/Qwen2.5-0.5B-Instruct`).

Runs on Modal A100-80GB across all 3 seeds (42, 137, 2026):
  1. Reconstructs or loads from Modal Volume `/outputs/validation_exp11_exp12/exp11_checkpoints_seed_{seed}.pt`
     the exact frozen LoRA adapter checkpoints from Experiment 11 (`unmodified_pretrained`, `conventional_continued_training`,
     `contrastive_rep_training`, `meta_outer_product`, `meta_ridge_stopgrad`, `meta_ridge_full`).
  2. Experiment A (Concept Decodability on Pretrained vs. Meta-Trained LLM):
     On both Seen Rule Families (`policy_dispatch`) and Strictly Held-Out Rule Families (`heldout_xor_interaction`,
     `heldout_relational_chain`), extracts intermediate activations at layers `L10`, `L15`, `L20` (`mlp.down_proj` input `x_down`
     and post-layer residual `h_post`) and trains standardized linear probes for:
       - Binary Rule Operand 1 (`attr_1`, e.g., Catalyst Noble vs Base / Region Group A vs B),
       - Binary Rule Operand 2 (`attr_2`, e.g., Solvent Polar vs NonPolar / Severity Low vs Critical),
       - Non-linear / Compositional Rule Branch (`branch_id` in `{0, 1, 2, 3}`, testing XOR parity / rule interaction),
       - Nuisance Surface Attribute (`nuisance_id`, e.g., Reaction Vessel `Quartz/Steel/Teflon/Glass` or Service name,
         which should NOT affect the rule decision!).
  3. Experiment B & C (Causal Subspace Interventions & Dimensionality / Sample Sweeps at `L20 x_down`):
     After consolidating an episode's rule into `L20 mlp.down_proj` (`W_down + DeltaW`), constructs counterfactual pairs
     `(source, donor)` where:
       - Source has `(attr_1 = s1, attr_2 = s2, nuisance = n_s)` -> original answer `y(s1, s2)`
       - Donor has  `(attr_1 = d1 != s1, attr_2 = d2 != s2, nuisance = n_d)` -> donor answer `y(d1, d2)`
       - **Intervention: Transplant ONLY `attr_1`'s concept subspace `U_attr1` (`P = U U^T`, `k in {1, 2, 4, 8, 16}`)**
         from Donor into Source!
       - **Intended Counterfactual Output**: `y_cf = y(d1, s2)`!
         Because the 4 rule branches `(A, Low), (A, Critical), (B, Low), (B, Critical)` (or the 4 XOR branches) map
         bijectively to 4 distinct output code words (e.g., `PURE, MIXED, ACTIVE, DORMANT`), when `d1 != s1` AND `d2 != s2`,
         the counterfactual target `y(d1, s2)` is **100% distinct from BOTH the source answer `y(s1, s2)` AND the donor answer `y(d1, d2)`**!
         And the fourth code word `y(s1, d2)` is also distinct!
         Thus we can measure:
           * Exact Counterfactual Accuracy (`P(argmax_cand == y(d1, s2))`),
           * Counterfactual Target Probability `P(y(d1, s2) | h_int)`,
           * Donor-Copy Error Rate `P(argmax_cand == y(d1, d2))` (unintended copying of `attr_2`),
           * Selectivity / Unintended Nuisance Drift (output flip rate when donor differs ONLY in `nuisance` and `attr_2` while `attr_1` is identical),
           * Subspace Dimensionality Sweep `k in {1, 2, 4, 8, 16}` and Discovery Sample Sweep `N_disc in {8, 16, 32, 64}`.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import time

import modal

APP_NAME = "exp13a-llm-interpretability"
GPU = "A100-80GB"

THIS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = THIS_DIR.parent
ANALYTICAL_DIR = REPO_ROOT / "src" / "solvers"
CL_ROOT = REPO_ROOT / "src"
RESULTS_DIR = THIS_DIR / "results"

volume = modal.Volume.from_name("cl-sota-benchmark-outputs", create_if_missing=True)
VOLUME_PATH = "/outputs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.22.1",
        "peft==0.21.2",
        "accelerate==1.15.0",
        "datasets==5.1.0",
        "huggingface-hub>=0.23.0",
        "scipy>=1.14.0",
    )
    .add_local_dir(str(CL_ROOT / "core"), remote_path="/root/continual-learning/core", ignore=["**/__pycache__/**"])
    .add_local_dir(
        str(CL_ROOT / "benchmarks"),
        remote_path="/root/continual-learning/benchmarks",
        ignore=["adapters/**", "results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(ANALYTICAL_DIR),
        remote_path="/root/analytical-consolidation",
        ignore=["results/**", "**/__pycache__/**"],
    )
    .add_local_dir(
        str(THIS_DIR),
        remote_path="/root/validation_campaign",
        ignore=["results/**", "checkpoints/**", "**/__pycache__/**"],
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(
    gpu=GPU,
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60,
)
def remote_run_exp13a_llm_seed(seed: int, force_recompute: bool = False) -> dict:
    import sys
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    for p in (
        "/root/validation_campaign",
        "/root/analytical-consolidation",
        "/root/continual-learning",
        "/root/continual-learning/core",
        "/root/continual-learning/benchmarks",
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    from runtime import load_causal_lm, load_tokenizer, pick_device, pick_dtype, set_seed
    from exp11_llm_meta_plasticity import (
        DEFAULT_LLM_NAME,
        GENERAL_ANCHOR_PROMPTS,
        PretrainedLLMRuleDistribution,
        apply_functional_down_proj_delta,
        build_chat_ids,
        compute_episode_support_matrices,
        forward_capture_layer_states,
        get_decoder_layers,
        left_pad_sequences,
        llm_anchored_ridge_solve,
        llm_outer_pc1_projected_solve,
    )

    volume.reload()
    vol_dir = Path(VOLUME_PATH) / "validation_exp11_exp12"
    vol_dir.mkdir(parents=True, exist_ok=True)
    out_cache = vol_dir / f"exp13a_llm_seed_{seed}.json"
    if out_cache.exists() and not force_recompute:
        return json.loads(out_cache.read_text())

    ckpt_file = vol_dir / f"exp11_adapters_seed_{seed}.pt"

    set_seed(seed)
    device = pick_device()
    dtype = pick_dtype(device)
    tokenizer = load_tokenizer(DEFAULT_LLM_NAME)
    base_model = load_causal_lm(DEFAULT_LLM_NAME, device, dtype)
    base_model.eval()

    num_layers = int(getattr(base_model.config, "num_hidden_layers", 24))
    target_layer = int(round(0.83 * num_layers))  # Layer 20
    upstream_layers = list(range(target_layer + 1))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    trained_conditions = [
        "conventional_continued_training",
        "contrastive_rep_training",
        "meta_outer_product",
        "meta_ridge_full",
        "meta_ridge_stopgrad",
    ]
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj"],
        layers_to_transform=upstream_layers,
    )
    peft_model = get_peft_model(base_model, lora_cfg, adapter_name=trained_conditions[0])
    init_lora_state = {
        k: v.detach().cpu().clone()
        for k, v in peft_model.state_dict().items()
        if f".{trained_conditions[0]}." in k
    }
    for cond in trained_conditions[1:]:
        peft_model.add_adapter(cond, lora_cfg)
        with torch.no_grad():
            sd = peft_model.state_dict()
            for k_src, v_init in init_lora_state.items():
                k_dst = k_src.replace(f".{trained_conditions[0]}.", f".{cond}.")
                if k_dst in sd:
                    sd[k_dst].copy_(v_init.to(sd[k_dst].device, dtype=sd[k_dst].dtype))

    if ckpt_file.exists():
        saved_sd = torch.load(ckpt_file, map_location=device, weights_only=False)
        with torch.no_grad():
            curr_sd = peft_model.state_dict()
            for k, v in saved_sd["lora_state_dict"].items():
                if k in curr_sd:
                    curr_sd[k].copy_(v.to(curr_sd[k].device, dtype=curr_sd[k].dtype))
    else:
        # Deterministically reconstruct exact Exp 11 adapters (90 steps, ~55s on A100) and save to volume
        anc_seqs = [
            build_chat_ids(tokenizer, q_a, answer=None, anchor_doc=None, fewshot=None)["prompt_ids"]
            for q_a, _ in GENERAL_ANCHOR_PROMPTS
        ]
        anc_eval_batch, anc_eval_mask = left_pad_sequences(anc_seqs, pad_id, device)
        with torch.inference_mode():
            pretrained_anc_logits = (
                base_model(input_ids=anc_eval_batch, attention_mask=anc_eval_mask, use_cache=False)
                .logits[:, -1, :]
                .detach()
                .float()
            )

        dist = PretrainedLLMRuleDistribution(seed=seed)
        train_episodes = [
            dist.sample_episode(
                family=dist.SEEN_FAMILIES[step_i % len(dist.SEEN_FAMILIES)],
                n_supp=8,
                n_query=8,
                episode_seed=seed * 10000 + step_i,
            )
            for step_i in range(90)
        ]

        for cond in trained_conditions:
            peft_model.set_adapter(cond)
            peft_model.train()
            trainable_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and f".{cond}." in n]
            optimizer = torch.optim.AdamW(trainable_params, lr=2.5e-4, weight_decay=0.01)

            for ep in train_episodes:
                optimizer.zero_grad(set_to_none=True)
                fs = ep["fewshot"][:4]
                q_s_seqs, q_t_seqs, q_targets = [], [], []
                for ex in ep["query"]:
                    sp = build_chat_ids(tokenizer, ex["question"], answer=ex["answer"], anchor_doc=None, fewshot=None)
                    tp = build_chat_ids(
                        tokenizer, ex["question"], answer=ex["answer"], anchor_doc=ep["anchor_doc"], fewshot=fs
                    )
                    q_s_seqs.append(sp["prompt_ids"])
                    q_t_seqs.append(tp["prompt_ids"])
                    q_targets.append(sp["answer_ids"][0])

                q_s_batch, q_s_mask = left_pad_sequences(q_s_seqs, pad_id, device)
                q_t_batch, q_t_mask = left_pad_sequences(q_t_seqs, pad_id, device)
                q_target_t = torch.tensor(q_targets, dtype=torch.long, device=device)

                if cond == "conventional_continued_training":
                    t_logits = peft_model(input_ids=q_t_batch, attention_mask=q_t_mask, use_cache=False).logits[:, -1, :].float()
                    s_logits = peft_model(input_ids=q_s_batch, attention_mask=q_s_mask, use_cache=False).logits[:, -1, :].float()
                    a_logits = peft_model(input_ids=anc_eval_batch[:6], attention_mask=anc_eval_mask[:6], use_cache=False).logits[:, -1, :].float()
                    p_ref = F.softmax(pretrained_anc_logits[:6], dim=-1)
                    kl_anc = torch.sum(p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_logits, dim=-1)), dim=-1).mean()
                    loss = 0.6 * F.cross_entropy(t_logits, q_target_t) + 0.2 * F.cross_entropy(s_logits, q_target_t) + 1.0 * kl_anc
                elif cond == "contrastive_rep_training":
                    supp_pack = compute_episode_support_matrices(
                        peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=1, grad_enabled=True, n_anc=6
                    )
                    X_s = F.normalize(supp_pack["X_supp"], dim=0)
                    X_a = F.normalize(supp_pack["X_anc"], dim=0)
                    cross_cos = torch.matmul(X_s.T, X_a).pow(2).mean()
                    X_s_cent = F.normalize(supp_pack["X_supp"] - supp_pack["X_supp"].mean(dim=1, keepdim=True), dim=0)
                    gram_s = torch.matmul(X_s_cent.T, X_s_cent)
                    iso_loss = (gram_s - torch.eye(gram_s.shape[0], device=device)).pow(2).mean()
                    t_logits = peft_model(input_ids=q_t_batch, attention_mask=q_t_mask, use_cache=False).logits[:, -1, :].float()
                    a_logits = supp_pack["a_states"]["logits"][:, -1, :].float()
                    p_ref = F.softmax(pretrained_anc_logits[:6], dim=-1)
                    kl_anc = torch.sum(p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_logits, dim=-1)), dim=-1).mean()
                    loss = 1.5 * cross_cos + 0.5 * iso_loss + 0.6 * F.cross_entropy(t_logits, q_target_t) + 1.0 * kl_anc
                else:
                    supp_pack = compute_episode_support_matrices(
                        peft_model, tokenizer, ep, target_layer=target_layer, device=device, token_span=1, grad_enabled=True, n_anc=6
                    )
                    X_supp, D_supp, X_anc = supp_pack["X_supp"], supp_pack["D_supp"], supp_pack["X_anc"]
                    if cond == "meta_outer_product":
                        dw = llm_outer_pc1_projected_solve(X_supp, D_supp, X_anc, eta=1.0, rank_k=2)
                    elif cond == "meta_ridge_full":
                        dw = llm_anchored_ridge_solve(X_supp, D_supp, X_anc, lam=0.15, alpha_anc=1.0, stopgrad_inverse=False)
                    elif cond == "meta_ridge_stopgrad":
                        dw = llm_anchored_ridge_solve(X_supp, D_supp, X_anc, lam=0.15, alpha_anc=1.0, stopgrad_inverse=True)
                    else:
                        raise ValueError(cond)

                    with apply_functional_down_proj_delta(peft_model, target_layer=target_layer, delta_w=dw, token_span=1):
                        q_adapt_logits = peft_model(input_ids=q_s_batch, attention_mask=q_s_mask, use_cache=False).logits[:, -1, :].float()
                        a_adapt_logits = peft_model(input_ids=anc_eval_batch[:6], attention_mask=anc_eval_mask[:6], use_cache=False).logits[:, -1, :].float()

                    t_logits = peft_model(input_ids=q_t_batch, attention_mask=q_t_mask, use_cache=False).logits[:, -1, :].float()
                    loss_teacher = F.cross_entropy(t_logits, q_target_t)
                    p_teach = F.softmax(t_logits.detach(), dim=-1)
                    kl_to_teach = torch.sum(p_teach * (F.log_softmax(t_logits.detach(), dim=-1) - F.log_softmax(q_adapt_logits, dim=-1)), dim=-1).mean()
                    loss_query = 0.7 * F.cross_entropy(q_adapt_logits, q_target_t) + 0.3 * kl_to_teach
                    a_pre_logits = supp_pack["a_states"]["logits"][:, -1, :].float()
                    p_ref = F.softmax(pretrained_anc_logits[:6], dim=-1)
                    kl_pre = torch.sum(p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_pre_logits, dim=-1)), dim=-1).mean()
                    kl_post = torch.sum(p_ref * (F.log_softmax(pretrained_anc_logits[:6], dim=-1) - F.log_softmax(a_adapt_logits, dim=-1)), dim=-1).mean()
                    loss = loss_query + 0.4 * loss_teacher + 1.0 * kl_post + 0.5 * kl_pre

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

        lora_only = {k: v.detach().cpu() for k, v in peft_model.state_dict().items() if "lora_" in k}
        torch.save({"seed": seed, "lora_state_dict": lora_only}, ckpt_file)
        volume.commit()

    peft_model.eval()
    for p in peft_model.parameters():
        p.requires_grad_(False)

    all_conditions = [
        "unmodified_pretrained",
        "conventional_continued_training",
        "contrastive_rep_training",
        "meta_outer_product",
        "meta_ridge_stopgrad",
        "meta_ridge_full",
    ]

    @contextmanager
    def _activate(cond_name: str):
        if cond_name == "unmodified_pretrained":
            with peft_model.disable_adapter():
                yield
        else:
            peft_model.set_adapter(cond_name)
            yield

    # Build structured probing & counterfactual dataset on `heldout_xor_interaction` and `policy_dispatch`
    def _build_structured_llm_dataset(family: str, n_items: int, ep_seed: int) -> dict:
        rng = random.Random(ep_seed)
        if family == "heldout_xor_interaction":
            states = ["PURE", "MIXED", "ACTIVE", "DORMANT"]
            rng.shuffle(states)
            noble = ["Platinum", "Palladium"]
            base_c = ["Nickel", "Copper"]
            vessels = ["Quartz", "Steel", "Teflon", "Glass"]
            # 4 branches indexed by (attr1 in {0:Noble, 1:Base}, attr2 in {0:Polar, 1:NonPolar}):
            # (0, 0) -> states[0], (1, 1) -> states[1], (0, 1) -> states[2], (1, 0) -> states[3]
            branch_map = {(0, 0): (0, states[0]), (1, 1): (1, states[1]), (0, 1): (2, states[2]), (1, 0): (3, states[3])}
            anchor_doc = (
                "NON-LINEAR CATALYTIC INTERACTION RULE:\n"
                f"- Noble Catalysts = {{{', '.join(noble)}}}; Base Catalysts = {{{', '.join(base_c)}}}\n"
                f"- Matched Parity 1 (Noble + Polar) -> {states[0]}\n"
                f"- Matched Parity 2 (Base + NonPolar) -> {states[1]}\n"
                f"- Cross Parity 1 (Noble + NonPolar) -> {states[2]}\n"
                f"- Cross Parity 2 (Base + Polar) -> {states[3]}\n"
                "Output ONLY the single state word."
            )
            cand_labels = list(states)

            def _item(a1: int, a2: int, sub_i: int, nuis_i: int) -> dict:
                cat = (noble if a1 == 0 else base_c)[sub_i % 2]
                sol = "Polar" if a2 == 0 else "NonPolar"
                ves = vessels[nuis_i % 4]
                b_id, ans = branch_map[(a1, a2)]
                q = f"Reaction Chamber ({ves}): Catalyst={cat}, Solvent={sol}. Resulting State:"
                return {"question": q, "answer": ans, "anchor": anchor_doc, "attr1": a1, "attr2": a2, "branch": b_id, "nuisance": nuis_i % 4}

        elif family == "policy_dispatch":
            codes = ["ALPHA", "BETA", "GAMMA", "DELTA"]
            rng.shuffle(codes)
            group_a = ["US-East", "EU-West"]
            group_b = ["AP-South", "SA-North"]
            services = ["Auth", "Billing", "Storage", "Search"]
            branch_map = {(0, 0): (0, codes[0]), (0, 1): (1, codes[1]), (1, 0): (2, codes[2]), (1, 1): (3, codes[3])}
            anchor_doc = (
                "INCIDENT DISPATCH RULEBOOK:\n"
                f"- Region in {{{', '.join(group_a)}}} and Severity=Low -> {codes[0]}\n"
                f"- Region in {{{', '.join(group_a)}}} and Severity=Critical -> {codes[1]}\n"
                f"- Region in {{{', '.join(group_b)}}} and Severity=Low -> {codes[2]}\n"
                f"- Region in {{{', '.join(group_b)}}} and Severity=Critical -> {codes[3]}\n"
                "Output ONLY the single dispatch code word."
            )
            cand_labels = list(codes)

            def _item(a1: int, a2: int, sub_i: int, nuis_i: int) -> dict:
                reg = (group_a if a1 == 0 else group_b)[sub_i % 2]
                sev = "Low" if a2 == 0 else "Critical"
                srv = services[nuis_i % 4]
                b_id, ans = branch_map[(a1, a2)]
                q = f"Incident Report: Service={srv}, Region={reg}, Severity={sev}. Dispatch code:"
                return {"question": q, "answer": ans, "anchor": anchor_doc, "attr1": a1, "attr2": a2, "branch": b_id, "nuisance": nuis_i % 4}
        else:
            raise ValueError(family)

        fewshot = [_item(0, 0, 0, 0), _item(1, 1, 0, 1), _item(0, 1, 0, 2), _item(1, 0, 0, 3)]
        support = []
        for s_i in range(12):
            a1 = (s_i // 2) % 2
            a2 = s_i % 2
            support.append(_item(a1, a2, (s_i // 4) % 2, s_i % 4))

        items = []
        for idx in range(n_items):
            a1 = (idx // 2) % 2
            a2 = idx % 2
            sub_i = (idx // 4) % 2
            nuis_i = (idx // 8) % 4
            items.append(_item(a1, a2, sub_i, nuis_i))

        # Also build counterfactual pairs where Source = (a1, a2, sub_s, nuis_s), Donor = (1-a1, 1-a2, sub_d, nuis_d)
        # Intended Counterfactual after transplanting attr1 from Donor into Source: (1-a1, a2)!
        # Notice:
        #   - Source answer is branch(a1, a2)
        #   - Donor answer is  branch(1-a1, 1-a2)
        #   - Counterfactual target is branch(1-a1, a2) — strictly distinct from BOTH Source and Donor!
        #   - Unrelated-variable donor has (a1, 1-a2, sub_d, nuis_d) — same attr1 as Source, different attr2 and nuisance!
        cf_sources, cf_donors, cf_targets, cf_unrel_donors = [], [], [], []
        for idx in range(64):
            a1 = (idx // 2) % 2
            a2 = idx % 2
            sub_s = (idx // 4) % 2
            nuis_s = idx % 4
            sub_d = (sub_s + 1) % 2
            nuis_d = (nuis_s + 2) % 4

            cf_sources.append(_item(a1, a2, sub_s, nuis_s))
            cf_donors.append(_item(1 - a1, 1 - a2, sub_d, nuis_d))
            cf_targets.append(_item(1 - a1, a2, sub_s, nuis_s))
            cf_unrel_donors.append(_item(a1, 1 - a2, sub_d, nuis_d))

        return {
            "family": family,
            "anchor_doc": anchor_doc,
            "candidate_labels": cand_labels,
            "branch_map": branch_map,
            "fewshot": fewshot,
            "support": support,
            "query": items,
            "cf_sources": cf_sources,
            "cf_donors": cf_donors,
            "cf_targets": cf_targets,
            "cf_unrel_donors": cf_unrel_donors,
        }

    def _extract_x_down_batch(items: list[dict], layer_idx: int) -> torch.Tensor:
        seqs = [build_chat_ids(tokenizer, ex["question"])["prompt_ids"] for ex in items]
        b_ids, b_mask = left_pad_sequences(seqs, pad_id, device)
        st = forward_capture_layer_states(peft_model, b_ids, b_mask, target_layer=layer_idx, token_span=1, grad_enabled=False)
        return st["x_down"].T.float()  # [N, d_in]

    def _fit_eval_linear_probe_acc(H_tr: torch.Tensor, y_tr: torch.Tensor, H_te: torch.Tensor, y_te: torch.Tensor, n_cls: int) -> float:
        mu = H_tr.mean(dim=0, keepdim=True)
        sd = H_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
        X_tr = (H_tr - mu) / sd
        X_te = (H_te - mu) / sd
        Y_tr = F.one_hot(y_tr, num_classes=n_cls).float()
        Y_tr = Y_tr - Y_tr.mean(dim=0, keepdim=True)
        # Dual Woodbury ridge solve (since N <= d_in = 4864)
        n_s = X_tr.shape[0]
        gram = torch.matmul(X_tr, X_tr.T) + 1.0 * float(X_tr.shape[1]) / float(n_s) * torch.eye(n_s, device=device)
        alpha = torch.linalg.solve(gram, Y_tr)  # [N, n_cls]
        logits = torch.matmul(torch.matmul(X_te, X_tr.T), alpha)
        preds = logits.argmax(dim=-1)
        return float((preds == y_te).float().mean().item() * 100.0)

    def _discover_llm_concept_subspace(H_disc: torch.Tensor, attr_disc: torch.Tensor, k_dim: int) -> torch.Tensor:
        """Discover a `k_dim`-dimensional orthonormal subspace `U` [d_in, k_dim] for binary `attr_disc` (and its
        within-class variations) from `H_disc` [N, d_in].
        First direction `u_1` is the exact contrastive / Haufe encoding direction `mean(H[attr==1]) - mean(H[attr==0])`.
        When `k_dim > 1`, augment with top class-conditional principal directions of `(H_disc - mu_global)` via SVD!
        """
        H_c = H_disc - H_disc.mean(dim=0, keepdim=True)
        m1 = attr_disc == 1
        m0 = attr_disc == 0
        diff_vec = (H_c[m1].mean(dim=0) - H_c[m0].mean(dim=0)).unsqueeze(1)  # [d_in, 1]
        u1 = diff_vec / diff_vec.norm().clamp(min=1e-8)

        if k_dim == 1:
            return u1

        # Iterative INLP / class-discriminative directions in the orthogonal complement
        cols = [u1.squeeze(1)]
        H_res = H_c.clone()
        for _ in range(k_dim - 1):
            U_curr = torch.stack(cols, dim=1)
            H_res = H_c - torch.matmul(H_c, torch.matmul(U_curr, U_curr.T))
            # Regularized ridge direction for attr_disc in H_res + top variance if signal exhausted
            y_z = (attr_disc.float() - 0.5).unsqueeze(1)
            n_s = H_res.shape[0]
            gram = torch.matmul(H_res, H_res.T) + 0.5 * float(H_res.shape[1]) / float(n_s) * torch.eye(n_s, device=device)
            w_dir = torch.matmul(H_res.T, torch.linalg.solve(gram, y_z)).squeeze(1)
            w_dir = w_dir - torch.matmul(U_curr, torch.matmul(U_curr.T, w_dir))
            if w_dir.norm() < 1e-5:
                _, _, Vh = torch.linalg.svd(H_res, full_matrices=False)
                w_dir = Vh[0]
                w_dir = w_dir - torch.matmul(U_curr, torch.matmul(U_curr.T, w_dir))
            cols.append(w_dir / w_dir.norm().clamp(min=1e-8))

        Q, _ = torch.linalg.qr(torch.stack(cols, dim=1), mode="reduced")
        return Q[:, :k_dim]

    @contextmanager
    def _apply_consolidation_and_subspace_patch(
        target_l: int,
        delta_w: torch.Tensor,
        donor_x_down: torch.Tensor | None,
        U_subspace: torch.Tensor | None,
    ):
        """Hook `layers[target_l].mlp.down_proj` to:
          1. Compute RMS-normalized `x_norm` on the final token position `-1`,
          2. If `donor_x_down` and `U_subspace` are provided, patch `x_int = x_norm + ((donor_x_down - x_norm) @ U) @ U.T`,
          3. Apply both base `down_proj` and `delta_w` to the intervened `x_int`!
             Specifically: `output[:, -1, :] = down_proj(x_raw_int) + F.linear(x_int, delta_w)`.
        """
        layers = get_decoder_layers(peft_model)
        down_mod = layers[target_l].mlp.down_proj

        def _hook(_mod, args, output):
            x_in = args[0]  # [B, S, d_in]
            x_tail = x_in[:, -1, :].float()  # [B, d_in]
            rms = x_tail.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8).sqrt()
            x_norm = x_tail / rms  # [B, d_in]

            if donor_x_down is not None and U_subspace is not None:
                diff = donor_x_down - x_norm
                proj_diff = torch.matmul(torch.matmul(diff, U_subspace), U_subspace.T)
                x_int = x_norm + proj_diff
            else:
                x_int = x_norm

            # Base down_proj is linear without bias, so down_proj(x_int * rms) - down_proj(x_norm * rms) = down_proj((x_int - x_norm) * rms)
            base_shift = F.linear((x_int - x_norm) * rms, down_mod.weight.float())
            adapt_shift = F.linear(x_int, delta_w.float())
            out_clone = output.clone()
            out_clone[:, -1, :] = (output[:, -1, :].float() + base_shift + adapt_shift).to(output.dtype)
            return out_clone

        handle = down_mod.register_forward_hook(_hook)
        try:
            yield
        finally:
            handle.remove()

    results_by_condition = {}

    for cond in all_conditions:
        with _activate(cond), torch.inference_mode():
            cond_res = {"decodability": {}, "causal_interventions": {}}

            for fam_idx, fam in enumerate(["policy_dispatch", "heldout_xor_interaction"]):
                ds = _build_structured_llm_dataset(fam, n_items=128, ep_seed=seed * 100 + fam_idx * 17)
                attr1_t = torch.tensor([x["attr1"] for x in ds["query"]], dtype=torch.long, device=device)
                attr2_t = torch.tensor([x["attr2"] for x in ds["query"]], dtype=torch.long, device=device)
                branch_t = torch.tensor([x["branch"] for x in ds["query"]], dtype=torch.long, device=device)
                nuis_t = torch.tensor([x["nuisance"] for x in ds["query"]], dtype=torch.long, device=device)

                # Experiment A: Layer-wise Decodability at L10, L15, L20 (split 64 train / 64 test)
                fam_dec = {}
                for l_idx in [10, 15, target_layer]:
                    H_l = _extract_x_down_batch(ds["query"], l_idx)
                    fam_dec[f"L{l_idx}"] = {
                        "operand_1_acc_pct": round(_fit_eval_linear_probe_acc(H_l[:64], attr1_t[:64], H_l[64:], attr1_t[64:], 2), 2),
                        "operand_2_acc_pct": round(_fit_eval_linear_probe_acc(H_l[:64], attr2_t[:64], H_l[64:], attr2_t[64:], 2), 2),
                        "rule_branch_4way_acc_pct": round(_fit_eval_linear_probe_acc(H_l[:64], branch_t[:64], H_l[64:], branch_t[64:], 4), 2),
                        "nuisance_attribute_acc_pct": round(_fit_eval_linear_probe_acc(H_l[:64], nuis_t[:64], H_l[64:], nuis_t[64:], 4), 2),
                    }
                cond_res["decodability"][fam] = fam_dec

                # Experiment B & C: Post-Adaptation Causal Subspace Interventions on `attr_1` at `L20`
                # First consolidate the episode rule from `ds["support"]` using the condition's primary solver (and matched ridge)
                spk = compute_episode_support_matrices(
                    peft_model, tokenizer, ds, target_layer=target_layer, device=device, token_span=1, grad_enabled=False
                )
                if cond == "meta_outer_product":
                    dw = llm_outer_pc1_projected_solve(spk["X_supp"], spk["D_supp"], spk["X_anc"], eta=1.0, rank_k=2)
                else:
                    dw = llm_anchored_ridge_solve(spk["X_supp"], spk["D_supp"], spk["X_anc"], lam=0.15, alpha_anc=1.0, stopgrad_inverse=False)

                # Extract discovery activations (first 64 items of ds["query"]) and counterfactual pair activations
                H_disc_20 = _extract_x_down_batch(ds["query"][:64], target_layer)
                H_src = _extract_x_down_batch(ds["cf_sources"], target_layer)
                H_don = _extract_x_down_batch(ds["cf_donors"], target_layer)
                H_unrel = _extract_x_down_batch(ds["cf_unrel_donors"], target_layer)

                src_seqs = [build_chat_ids(tokenizer, ex["question"])["prompt_ids"] for ex in ds["cf_sources"]]
                src_batch, src_mask = left_pad_sequences(src_seqs, pad_id, device)

                cand_ids = [tokenizer(lbl, add_special_tokens=False)["input_ids"][0] for lbl in ds["candidate_labels"]]
                lbl_to_cidx = {lbl: i for i, lbl in enumerate(ds["candidate_labels"])}

                y_src_cidx = torch.tensor([lbl_to_cidx[ex["answer"]] for ex in ds["cf_sources"]], device=device)
                y_don_cidx = torch.tensor([lbl_to_cidx[ex["answer"]] for ex in ds["cf_donors"]], device=device)
                y_cf_cidx = torch.tensor([lbl_to_cidx[ex["answer"]] for ex in ds["cf_targets"]], device=device)

                def _eval_patch(U_sub: torch.Tensor | None, H_d_override: torch.Tensor | None = None) -> dict:
                    with _apply_consolidation_and_subspace_patch(target_layer, dw, H_d_override, U_sub):
                        logits = peft_model(input_ids=src_batch, attention_mask=src_mask, use_cache=False).logits[:, -1, :].float()
                        c_logits = logits[:, cand_ids]
                        c_probs = F.softmax(c_logits, dim=-1)
                        preds = c_logits.argmax(dim=-1)

                        cf_acc = float((preds == y_cf_cidx).float().mean().item() * 100.0)
                        src_stay = float((preds == y_src_cidx).float().mean().item() * 100.0)
                        don_copy = float((preds == y_don_cidx).float().mean().item() * 100.0)
                        cf_prob = float(c_probs[torch.arange(len(y_cf_cidx), device=device), y_cf_cidx].mean().item() * 100.0)
                        return {
                            "counterfactual_acc_pct": round(cf_acc, 2),
                            "counterfactual_target_prob_pct": round(cf_prob, 2),
                            "source_unchanged_rate_pct": round(src_stay, 2),
                            "donor_full_copy_error_pct": round(don_copy, 2),
                        }

                # Baseline task accuracy on cf_sources (no intervention)
                no_int_ev = _eval_patch(None, None)
                # Full activation patch control (P = I)
                U_full = torch.eye(H_src.shape[1], device=device)
                full_patch_ev = _eval_patch(U_full, H_don)

                # Subspace dimensionality sweep k in {1, 2, 4, 8, 16}
                dim_sweep = {}
                for k_val in [1, 2, 4, 8, 16]:
                    U_k = _discover_llm_concept_subspace(H_disc_20, attr1_t[:64], k_dim=k_val)
                    ev_k = _eval_patch(U_k, H_don)
                    # Selectivity: patch from H_unrel (where attr1 is identical to source, but attr2 and nuisance differ!)
                    ev_unrel = _eval_patch(U_k, H_unrel)
                    ev_k["selectivity_source_preserved_pct"] = ev_unrel["source_unchanged_rate_pct"]
                    ev_k["unintended_collateral_flip_pct"] = round(100.0 - ev_unrel["source_unchanged_rate_pct"], 2)

                    # Random subspace control of dimension k_val
                    g_r = torch.Generator(device=device).manual_seed(seed + 700 + k_val)
                    U_rnd, _ = torch.linalg.qr(torch.randn(H_src.shape[1], k_val, generator=g_r, device=device), mode="reduced")
                    ev_rnd = _eval_patch(U_rnd, H_don)
                    ev_k["random_subspace_cf_acc_pct"] = ev_rnd["counterfactual_acc_pct"]

                    # Neuron-level (top-k single neurons correlated with attr1)
                    H_c = H_disc_20 - H_disc_20.mean(dim=0, keepdim=True)
                    y_c = (attr1_t[:64].float() - 0.5).unsqueeze(1)
                    corr = torch.matmul((H_c / H_c.norm(dim=0, keepdim=True).clamp(min=1e-8)).T, y_c).abs().squeeze(1)
                    top_idx = torch.topk(corr, k=k_val).indices
                    U_neu = torch.zeros(H_src.shape[1], k_val, device=device)
                    for c_i, n_i in enumerate(top_idx.tolist()):
                        U_neu[n_i, c_i] = 1.0
                    ev_neu = _eval_patch(U_neu, H_don)
                    ev_k["neuron_aligned_cf_acc_pct"] = ev_neu["counterfactual_acc_pct"]

                    dim_sweep[f"k_{k_val}"] = ev_k

                # Discovery sample size sweep N_disc in {4, 8, 16, 32, 64} at k=2
                sample_sweep = {}
                for n_d in [4, 8, 16, 32, 64]:
                    U_n = _discover_llm_concept_subspace(H_disc_20[:n_d], attr1_t[:n_d], k_dim=2)
                    ev_n = _eval_patch(U_n, H_don)
                    ev_unrel_n = _eval_patch(U_n, H_unrel)
                    ev_n["unintended_collateral_flip_pct"] = round(100.0 - ev_unrel_n["source_unchanged_rate_pct"], 2)
                    sample_sweep[f"N_{n_d}"] = ev_n

                cond_res["causal_interventions"][fam] = {
                    "base_post_adaptation_source_acc_pct": no_int_ev["source_unchanged_rate_pct"],
                    "no_intervention_control": no_int_ev,
                    "full_activation_patch_control": full_patch_ev,
                    "subspace_dim_sweep": dim_sweep,
                    "discovery_sample_size_sweep_k2": sample_sweep,
                }

            results_by_condition[cond] = cond_res

    out_payload = {
        "seed": seed,
        "model_name": DEFAULT_LLM_NAME,
        "target_layer": target_layer,
        "conditions": results_by_condition,
    }
    out_cache.write_text(json.dumps(out_payload, indent=2) + "\n")
    volume.commit()
    return out_payload


@app.local_entrypoint()
def main(force_recompute: bool = False):
    import sys

    for p in (str(ANALYTICAL_DIR), str(THIS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from exp7_outer_vs_ridge_meta import SEEDS, _agg_across_seeds

    t0 = time.perf_counter()
    print("=== Launching Experiment 13A Secondary Validation on Qwen2.5-0.5B-Instruct (3 Seeds on Modal A100) ===")
    handles = [remote_run_exp13a_llm_seed.spawn(s, force_recompute=force_recompute) for s in SEEDS]
    seed_runs = [h.get() for h in handles]
    agg = _agg_across_seeds(seed_runs)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "experiment": "exp13a_secondary_validation_pretrained_vs_metatrained_llm_interpretability",
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "seeds": SEEDS,
        "wall_time_sec": elapsed,
        "aggregated": agg,
        "per_seed_raw": seed_runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / "exp13a_exp11_llm_interpretability.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== Saved Exp 13A LLM Secondary Validation Results in {elapsed}s -> {out_file} ===")

    for fam in ["policy_dispatch", "heldout_xor_interaction"]:
        print(f"\n--- [Qwen2.5-0.5B-Instruct | {fam}] L20 Decodability & Causal Counterfactual Accuracy (k=1, 2, 4) ---")
        for cond, c_data in agg["conditions"].items():
            dec20 = c_data["decodability"][fam]["L20"]
            ci = c_data["causal_interventions"][fam]
            b_acc = ci["base_post_adaptation_source_acc_pct"]["mean"]
            k1 = ci["subspace_dim_sweep"]["k_1"]
            k2 = ci["subspace_dim_sweep"]["k_2"]
            k4 = ci["subspace_dim_sweep"]["k_4"]
            print(
                f"  {cond:<32} | BaseTask={b_acc:>5.1f}% | Probe(Op1/Op2/Br/Nuis)={dec20['operand_1_acc_pct']['mean']:>5.1f}%/"
                f"{dec20['operand_2_acc_pct']['mean']:>5.1f}%/{dec20['rule_branch_4way_acc_pct']['mean']:>5.1f}%/{dec20['nuisance_attribute_acc_pct']['mean']:>5.1f}% "
                f"| Causal CF Acc: k=1:{k1['counterfactual_acc_pct']['mean']:>5.1f}% (k=2:{k2['counterfactual_acc_pct']['mean']:>5.1f}%, Leak={k2['unintended_collateral_flip_pct']['mean']:>4.1f}%, Neu={k2['neuron_aligned_cf_acc_pct']['mean']:>4.1f}%) "
                f"| k=4:{k4['counterfactual_acc_pct']['mean']:>5.1f}%"
            )
