"""Configuration for TRACE (8-Task) and O-LoRA Standard CL (5-Task) Benchmarks."""

from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-4B"
SEED = 42

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
ADAPTERS_DIR = BENCH_DIR / "adapters"
RESULTS_DIR = BENCH_DIR / "results"

# Default mid-layer representation teaching split on 36-layer Qwen models (0..35);
# dynamically resolved via core.config.resolve_layer_spec(num_layers) for arbitrary depths.
ALIGN_LAYERS = [16, 20, 24]
CUTOFF_LAYER = 24
ROUTER_LAYER = 20

# Shared LoRA & Neurogenesis ranks
FIXED_LORA_R = 16
FIXED_LORA_ALPHA = 32
NEUROGENESIS_R = 4
NEUROGENESIS_ALPHA = 16
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]

BASE_SYSTEM_PROMPT = (
    "You are a precise, helpful assistant. Follow the task instructions carefully "
    "and provide only the requested output."
)

# ---------------------------------------------------------------------------
# Benchmark 1: TRACE 8-Task Continual Learning Benchmark (Wang et al. / SLoRA ACL 2026)
# Official task order used in SLoRA (ACL 2026) & TRACE:
#   1. C-STANCE -> 2. FOMC -> 3. MeetingBank -> 4. Py150 ->
#   5. ScienceQA -> 6. NumGLUE-cm -> 7. NumGLUE-ds -> 8. 20Minuten
# ---------------------------------------------------------------------------
TRACE_TASK_ORDER = [
    "c_stance",
    "fomc",
    "meetingbank",
    "py150",
    "scienceqa",
    "numglue_cm",
    "numglue_ds",
    "20minuten",
]

TRACE_TASK_SPECS = {
    "c_stance": {
        "hf_folder": "C-STANCE",
        "name": "C-STANCE (Chinese Weibo Zero-Shot Stance)",
        "category": "Multilingual Classification",
        "metric": "accuracy",
        "max_new_tokens": 16,
        "anchor": (
            "Task Principle (C-STANCE Chinese Stance Classification): Read the Chinese social media post (文本) "
            "and determine the author's stance toward the specified target (对象). "
            "Distinguish carefully between explicit endorsement (A.支持), criticism/sarcasm/opposition (B.反对), "
            "and purely factual or unrelated mentions (C.中立). Output ONLY the single capital letter A, B, or C."
        ),
    },
    "fomc": {
        "hf_folder": "FOMC",
        "name": "FOMC (Central Bank Monetary Stance)",
        "category": "Domain-Specific Finance",
        "metric": "accuracy",
        "max_new_tokens": 16,
        "anchor": (
            "Task Principle (Federal Reserve FOMC Hawkish/Dovish Stance): Analyze the central bank statement. "
            "Classify as A (dovish) if it emphasizes slowing growth, labor slack, disinflation, or policy accommodation/easing; "
            "B (hawkish) if it warns of inflation pressure, overheating, tight labor markets, or rate hikes/tightening; "
            "C (neutral) if balanced or purely descriptive. Output ONLY the single capital letter A, B, or C."
        ),
    },
    "meetingbank": {
        "hf_folder": "MeetingBank",
        "name": "MeetingBank (City Council Summarization)",
        "category": "Domain-Specific Summarization",
        "metric": "rouge_l",
        "max_new_tokens": 64,
        "anchor": (
            "Task Principle (Municipal Council Legislative Summarization): Summarize the city council transcript "
            "into a concise legislative abstract (1-2 sentences) stating the exact ordinance/resolution action, "
            "the agency or contract involved, the dollar amount or statutory section, and the purpose."
        ),
    },
    "py150": {
        "hf_folder": "Py150",
        "name": "Py150 (Python Line-Level Code Completion)",
        "category": "Code Generation",
        "metric": "code_sim",
        "max_new_tokens": 40,
        "anchor": (
            "Task Principle (Py150 Tokenized Python Next-Line Prediction): Given the tokenized Python prefix "
            "where newlines are marked by <EOL> and string literals by <STR_LIT>, predict ONLY the single next line "
            "of Python code using the exact space-separated token format (e.g., `def func ( self , arg ) :` or `return val`)."
        ),
    },
    "scienceqa": {
        "hf_folder": "ScienceQA",
        "name": "ScienceQA (Multi-Hop Science QA + Rationale)",
        "category": "Domain-Specific Reasoning",
        "metric": "scienceqa_acc",
        "max_new_tokens": 32,
        "anchor": (
            "Task Principle (ScienceQA Option Selection & Rationale): First identify the single correct option letter "
            "(A, B, C, or D) on the very first line, followed by a newline and a concise 1-2 sentence scientific explanation "
            "grounding why that option satisfies the physical, biological, or linguistic rule."
        ),
    },
    "numglue_cm": {
        "hf_folder": "NumGLUE-cm",
        "name": "NumGLUE-cm (Commonsense + Arithmetic Math)",
        "category": "Mathematical Reasoning",
        "metric": "numeric_acc",
        "max_new_tokens": 20,
        "anchor": (
            "Task Principle (NumGLUE Commonsense Math): Combine everyday unit conversions (e.g., 52 cards/deck, "
            "60 minutes/hour, 4 wheels/car, 24 hours/day) with exact arithmetic and output ONLY the final number."
        ),
    },
    "numglue_ds": {
        "hf_folder": "NumGLUE-ds",
        "name": "NumGLUE-ds (Domain Quantitative Reasoning)",
        "category": "Mathematical Reasoning",
        "metric": "numeric_acc",
        "max_new_tokens": 20,
        "anchor": (
            "Task Principle (NumGLUE Domain & Stoichiometric Math): Compute the exact numerical value from the given "
            "scientific, chemical, or quantitative word problem and output ONLY the final numeric answer."
        ),
    },
    "20minuten": {
        "hf_folder": "20Minuten",
        "name": "20Minuten (German News Simplification)",
        "category": "Multilingual Generation",
        "metric": "sari",
        "max_new_tokens": 64,
        "anchor": (
            "Task Principle (20Minuten German Text Simplification): Rewrite the German news paragraph into clear, "
            "accessible, simplified German (2-3 short sentences) preserving the core actors, events, and outcomes "
            "while eliminating complex subordinate clauses."
        ),
    },
}

# ---------------------------------------------------------------------------
# Benchmark 2: Standard 5-Task CL Benchmark (Zhang et al. 2015 / O-LoRA EMNLP 2023)
# Canonical Order 1: dbpedia -> amazon -> yahoo -> agnews -> yelp
# ---------------------------------------------------------------------------
CL5_TASK_ORDER = [
    "dbpedia",
    "amazon",
    "yahoo",
    "agnews",
    "yelp",
]

CL5_TASK_SPECS = {
    "dbpedia": {
        "hf_path": "OLoRA_Benchmark/TC/dbpedia",
        "name": "DBpedia (14-Way Ontology Classification)",
        "category": "Topic Classification",
        "metric": "label_acc",
        "max_new_tokens": 16,
        "labels": [
            "Company", "Educational Institution", "Artist", "Athlete", "Office Holder",
            "Mean of Transportation", "Building", "Natural Place", "Village", "Animal",
            "Plant", "Album", "Film", "Written Work",
        ],
        "anchor": (
            "Task Principle (DBpedia 14-Class Entity Ontology): Classify the Wikipedia article into its exact "
            "ontological category from: Company, Educational Institution, Artist, Athlete, Office Holder, "
            "Mean of Transportation, Building, Natural Place, Village, Animal, Plant, Album, Film, Written Work. "
            "Output ONLY the exact category name."
        ),
    },
    "amazon": {
        "hf_path": "OLoRA_Benchmark/TC/amazon",
        "name": "Amazon Reviews (5-Point Sentiment)",
        "category": "Sentiment Analysis",
        "metric": "label_acc",
        "max_new_tokens": 12,
        "labels": ["very negative", "negative", "neutral", "positive", "very positive"],
        "anchor": (
            "Task Principle (Amazon 5-Level Product Sentiment): Assess the product review's polarity and intensity. "
            "Distinguish severe defects/anger ('very negative'), moderate disappointment ('negative'), mixed/3-star ('neutral'), "
            "satisfied ('positive'), and enthusiastic praise ('very positive'). Output ONLY the exact label."
        ),
    },
    "yahoo": {
        "hf_path": "OLoRA_Benchmark/TC/yahoo",
        "name": "Yahoo Answers (10-Way Q&A Topic)",
        "category": "Topic Classification",
        "metric": "label_acc",
        "max_new_tokens": 16,
        "labels": [
            "Society & Culture", "Science & Mathematics", "Health", "Education & Reference",
            "Computers & Internet", "Sports", "Business & Finance", "Entertainment & Music",
            "Family & Relationships", "Politics & Government",
        ],
        "anchor": (
            "Task Principle (Yahoo Q&A 10-Way Topic Routing): Identify the primary forum category of the question-answer pair "
            "from: Society & Culture, Science & Mathematics, Health, Education & Reference, Computers & Internet, Sports, "
            "Business & Finance, Entertainment & Music, Family & Relationships, Politics & Government. Output ONLY the exact category."
        ),
    },
    "agnews": {
        "hf_path": "OLoRA_Benchmark/TC/agnews",
        "name": "AG News (4-Way News Classification)",
        "category": "Topic Classification",
        "metric": "label_acc",
        "max_new_tokens": 12,
        "labels": ["World", "Sports", "Business", "Science or Technology"],
        "anchor": (
            "Task Principle (AG News 4-Way Wire Classification): Classify the news article into exactly one of: "
            "World (international politics/diplomacy/conflict), Sports, Business (markets/corporations/economy), "
            "or Science or Technology (computing/space/research/gadgets). Output ONLY the exact category."
        ),
    },
    "yelp": {
        "hf_path": "OLoRA_Benchmark/SC/yelp",
        "name": "Yelp Reviews (5-Point Service Sentiment)",
        "category": "Sentiment Analysis",
        "metric": "label_acc",
        "max_new_tokens": 12,
        "labels": ["very negative", "negative", "neutral", "positive", "very positive"],
        "anchor": (
            "Task Principle (Yelp 5-Level Hospitality Sentiment): Evaluate the customer's service and dining experience "
            "on the 5-point scale: 'very negative', 'negative', 'neutral', 'positive', 'very positive'. "
            "Output ONLY the exact label."
        ),
    },
}
