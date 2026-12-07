"""Official evaluation metrics for TRACE (8-Task) and O-LoRA (5-Task) Continual Learning Benchmarks.

All metrics return scores on a standardized 0.0 to 100.0 scale so macro averages (OP, Acquisition D,
Backward Transfer BWT, and Average Forgetting F) match the TRACE, SLoRA (ACL 2026), and TILA-CT papers.
"""

from collections import Counter
from difflib import SequenceMatcher
import math
import re


def _extract_choice_letter(text: str, valid_letters: tuple[str, ...] = ("A", "B", "C", "D")) -> str:
    """Extract the first choice letter (A/B/C/D) from model prediction or reference."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    first_line = cleaned.splitlines()[0].strip()
    # Exact single character or prefix like "A." / "A)" / "(A)" / "Answer: A"
    m = re.search(r"\b([A-D])\b", first_line.upper())
    if m and m.group(1) in valid_letters:
        return m.group(1)
    for ch in first_line.upper():
        if ch in valid_letters:
            return ch
    m_any = re.search(r"\b([A-D])\b", cleaned.upper())
    if m_any and m_any.group(1) in valid_letters:
        return m_any.group(1)
    return first_line[:1].upper()


def score_choice_accuracy(pred: str, target: str) -> float:
    """Accuracy (0 or 100) for C-STANCE (A/B/C), FOMC (A/B/C), and ScienceQA (A/B/C/D)."""
    p_let = _extract_choice_letter(pred)
    t_let = _extract_choice_letter(target)
    return 100.0 if (p_let and p_let == t_let) else 0.0


def _extract_number(text: str) -> str | None:
    """Extract the final or primary numeric answer from a math response."""
    cleaned = text.strip().replace(",", "")
    if not cleaned:
        return None
    # Prefer the first line if it's just a number, otherwise the last number in the first sentence/line
    first_line = cleaned.splitlines()[0].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", first_line)
    if not nums:
        nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    val_str = nums[0] if len(first_line) <= 12 else nums[-1]
    try:
        val = float(val_str)
        if math.isfinite(val):
            if abs(val - round(val)) < 1e-6:
                return str(int(round(val)))
            return f"{val:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        pass
    return val_str


def score_numeric_accuracy(pred: str, target: str) -> float:
    """Accuracy (0 or 100) for NumGLUE-cm and NumGLUE-ds."""
    p_num = _extract_number(pred)
    t_num = _extract_number(target)
    if p_num is None or t_num is None:
        return 0.0
    if p_num == t_num:
        return 100.0
    try:
        return 100.0 if abs(float(p_num) - float(t_num)) <= 1e-3 else 0.0
    except ValueError:
        return 0.0


def score_label_accuracy(pred: str, target: str, valid_labels: list[str] | None = None) -> float:
    """Normalized label accuracy (0 or 100) for O-LoRA 5-Task classification benchmark."""
    p_clean = pred.strip().splitlines()[0].strip().lower().strip(".:;\"'`")
    t_clean = target.strip().lower().strip(".:;\"'`")
    if p_clean == t_clean:
        return 100.0
    if valid_labels:
        # Sort labels by descending length so 'very positive' is checked before 'positive'
        sorted_labels = sorted(valid_labels, key=len, reverse=True)
        matched = None
        for lbl in sorted_labels:
            lbl_low = lbl.lower()
            if re.search(r"\b" + re.escape(lbl_low) + r"\b", p_clean):
                matched = lbl_low
                break
        if matched is not None:
            return 100.0 if matched == t_clean else 0.0
    return 100.0 if t_clean in p_clean and len(p_clean) <= len(t_clean) + 8 else 0.0


def score_rouge_l(pred: str, target: str) -> float:
    """Word-level ROUGE-L F1 score (0.0 to 100.0) for MeetingBank summarization."""
    p_tokens = re.findall(r"\w+", pred.lower())
    t_tokens = re.findall(r"\w+", target.lower())
    if not p_tokens or not t_tokens:
        return 0.0
    # Cap token lengths for fast DP
    p_tokens = p_tokens[:160]
    t_tokens = t_tokens[:160]
    m, n = len(p_tokens), len(t_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = p_tokens[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            if pi == t_tokens[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = temp
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    f1 = (2 * prec * rec) / (prec + rec)
    return round(100.0 * f1, 4)


def score_code_similarity(pred: str, target: str) -> float:
    """Edit similarity (0.0 to 100.0) matching TRACE metrics.py fuzz.ratio on first predicted code line."""
    p_line = pred.strip().splitlines()[0].strip() if pred.strip() else ""
    # Strip trailing <EOL> or </s> if generated
    p_line = re.sub(r"\s*<EOL>.*$", "", p_line).strip()
    t_line = re.sub(r"\s*<EOL>.*$", "", target.strip()).strip()
    if not p_line or not t_line:
        return 0.0
    return round(100.0 * SequenceMatcher(None, p_line, t_line).ratio(), 4)


def _extract_german_source(prompt: str) -> str:
    """Extract the source German paragraph from a 20Minuten prompt."""
    marker = "Paragraph:\n"
    if marker in prompt:
        return prompt.split(marker, 1)[1].strip()
    return prompt.strip()


def _ngrams(tokens: list[str], n: int) -> Counter:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def score_sari(prompt: str, pred: str, target: str) -> float:
    """Official SARI score (Xu et al., 2016) on 0.0–100.0 scale for 20Minuten German text simplification."""
    src_text = _extract_german_source(prompt)
    s_toks = re.findall(r"\w+", src_text.lower())
    p_toks = re.findall(r"\w+", pred.lower())
    r_toks = re.findall(r"\w+", target.lower())
    if not p_toks or not r_toks:
        return 0.0

    keep_scores, add_scores, del_scores = [], [], []
    for n in range(1, 5):
        s_gram = _ngrams(s_toks, n)
        p_gram = _ngrams(p_toks, n)
        r_gram = _ngrams(r_toks, n)

        # 1. KEEP F1: n-grams in source that are kept in prediction vs reference
        s_and_p = s_gram & p_gram
        s_and_r = s_gram & r_gram
        keep_overlap = sum((s_and_p & s_and_r).values())
        keep_p_total = sum(s_and_p.values())
        keep_r_total = sum(s_and_r.values())
        if keep_p_total > 0 and keep_r_total > 0 and keep_overlap > 0:
            k_prec = keep_overlap / keep_p_total
            k_rec = keep_overlap / keep_r_total
            keep_scores.append(2 * k_prec * k_rec / (k_prec + k_rec))
        elif keep_r_total == 0 and keep_p_total == 0:
            keep_scores.append(1.0)
        else:
            keep_scores.append(0.0)

        # 2. ADD F1: n-grams added in prediction (not in source) vs reference (not in source)
        p_not_s = set(p_gram.keys()) - set(s_gram.keys())
        r_not_s = set(r_gram.keys()) - set(s_gram.keys())
        add_overlap = len(p_not_s & r_not_s)
        if len(p_not_s) > 0 and len(r_not_s) > 0 and add_overlap > 0:
            a_prec = add_overlap / len(p_not_s)
            a_rec = add_overlap / len(r_not_s)
            add_scores.append(2 * a_prec * a_rec / (a_prec + a_rec))
        elif len(r_not_s) == 0 and len(p_not_s) == 0:
            add_scores.append(1.0)
        else:
            add_scores.append(0.0)

        # 3. DELETE Precision: n-grams in source deleted by prediction vs deleted by reference
        s_not_p = s_gram - p_gram
        s_not_r = s_gram - r_gram
        del_overlap = sum((s_not_p & s_not_r).values())
        del_p_total = sum(s_not_p.values())
        if del_p_total > 0:
            del_scores.append(del_overlap / del_p_total)
        else:
            del_scores.append(1.0 if sum(s_not_r.values()) == 0 else 0.0)

    mean_keep = sum(keep_scores) / 4.0
    mean_add = sum(add_scores) / 4.0
    mean_del = sum(del_scores) / 4.0
    sari = 100.0 * (mean_keep + mean_add + mean_del) / 3.0
    return round(sari, 4)


def score_benchmark_example(pred: str, example: dict) -> float:
    """Dispatch to the official task metric (0.0 to 100.0 scale)."""
    metric = example.get("metric", "accuracy")
    target = example["expert_reply"]
    if metric in {"accuracy", "scienceqa_acc"}:
        return score_choice_accuracy(pred, target)
    if metric == "numeric_acc":
        return score_numeric_accuracy(pred, target)
    if metric == "rouge_l":
        return score_rouge_l(pred, target)
    if metric == "code_sim":
        return score_code_similarity(pred, target)
    if metric == "sari":
        return score_sari(example["question"], pred, target)
    if metric == "label_acc":
        return score_label_accuracy(pred, target, example.get("valid_labels"))
    return score_choice_accuracy(pred, target)
