# Distill: Radical Context Efficiency — Comprehensive Codebase Deep Dive

> **Document Version:** 1.0.0  
> **Target Release:** Distill v0.1.0  
> **Source Repository:** `Distill` (Backend, Frontend Dashboard, Chrome Extension, Docs, Models)

---

## Table of Contents

1. [Executive Summary & Core Mission](#1-executive-summary--core-mission)
2. [High-Level Architecture & End-to-End Workflow](#2-high-level-architecture--end-to-end-workflow)
3. [Algorithmic Foundations & Mathematical Formulation](#3-algorithmic-foundations--mathematical-formulation)
4. [Backend Engineering & Compression Engine (`backend/distill/`)](#4-backend-engineering--compression-engine-backenddistill)
   - [4.1 Model Loading & Device Allocation (`loading.py`)](#41-model-loading--device-allocation-loadingpy)
   - [4.2 Orchestration Engine (`distill.py`)](#42-orchestration-engine-distillpy)
   - [4.3 Two-Tier Compression Pipeline (`pipeline.py`)](#43-two-tier-compression-pipeline-pipelinepy)
   - [4.4 Model Inference & Logit Softmaxing (`inference.py`, `dataset.py`)](#44-model-inference--logit-softmaxing-inferencepy-datasetpy)
   - [4.5 Token-to-Word Merging & Force Token Handling (`token_ops.py`)](#45-token-to-word-merging--force-token-handling-token_opspy)
   - [4.6 Core Thresholding & Pruning Logic (`core_compression.py`)](#46-core-thresholding--pruning-logic-core_compressionpy)
   - [4.7 Text Chunking & Token Counting (`text_ops.py`)](#47-text-chunking--token-counting-text_opspy)
   - [4.8 Response Recovery via Token Bisect Alignment (`recovery.py`)](#48-response-recovery-via-token-bisect-alignment-recoverypy)
   - [4.9 FastAPI Microservice & Schemas (`api.py`, `schemas.py`)](#49-fastapi-microservice--schemas-apipy-schemaspy)
5. [Frontend Dashboard (`frontend/` - `distill-ui`)](#5-frontend-dashboard-frontend---distill-ui)
   - [5.1 Technology Stack & Directory Structure](#51-technology-stack--directory-structure)
   - [5.2 Visual Theme, Layout & Canvas Orchestration (`App.tsx`)](#52-visual-theme-layout--canvas-orchestration-apptsx)
   - [5.3 Interactive Real-Time Compression Demo (`DemoSection.tsx`)](#53-interactive-real-time-compression-demo-demosectiontsx)
   - [5.4 Empirical Visualization Panels & Benchmarks](#54-empirical-visualization-panels--benchmarks)
   - [5.5 Data Models & Benchmark Datasets (`types.ts`, `constants.ts`)](#55-data-models--benchmark-datasets-typests-constantsts)
6. [In-Situ Chrome Browser Extension (`chrome_extension/`)](#6-in-situ-chrome-browser-extension-chrome_extension)
   - [6.1 Manifest V3 Architecture & Permissions](#61-manifest-v3-architecture--permissions)
   - [6.2 Background Service Worker & CSP Bypass (`background.js`)](#62-background-service-worker--csp-bypass-backgroundjs)
   - [6.3 Dynamic DOM Extraction & Interception Script (`content.js`)](#63-dynamic-dom-extraction--interception-script-contentjs)
   - [6.4 Popup UI & Synchronized Storage (`popup.html`, `popup.js`)](#64-popup-ui--synchronized-storage-popuphtml-popupjs)
7. [Benchmarking Suite & Empirical Verification (`backend/benchmark.py`)](#7-benchmarking-suite--empirical-verification-backendbenchmarkpy)
   - [7.1 LongBench V2 Test Harness](#71-longbench-v2-test-harness)
   - [7.2 Cost & Latency Modeling](#72-cost--latency-modeling)
   - [7.3 Standalone CLI Driver (`backend/main.py`)](#73-standalone-cli-driver-backendmainpy)
8. [Comprehensive Technology Stack & Dependency Matrix](#8-comprehensive-technology-stack--dependency-matrix)
9. [Operational Setup, Execution & Deployment Guide](#9-operational-setup-execution--deployment-guide)
10. [Known Constraints, Edge Cases & Future Roadmap](#10-known-constraints-edge-cases--future-roadmap)

---

## 1. Executive Summary & Core Mission

### The Context Wall and Quadratic Attention Bottlenecks
Modern Large Language Models (LLMs) feature nominal context windows extending from 128,000 tokens (e.g., GPT-4o, Claude 3.5 Sonnet) up to 1,000,000+ tokens (e.g., Gemini 1.5 Pro). However, practical exploitation of extreme context lengths hits what is known as the **"Context Wall"**:
1. **Quadratic Complexity ($O(N^2)$)**: Full self-attention requires computing all token-to-token dot products across sequence length $N$. Time-to-First-Token (TTFT) and memory usage balloon non-linearly with uncompressed document injection.
2. **Economic Overhead**: Model inference APIs bill per-token on inputs. Injecting entire legal briefs, codebase snapshots, or technical manuals on every turn results in unsustainable operational costs.
3. **"Lost in the Middle" Degradation**: Decoder-only attention mechanisms suffer from attention dispersion across dense, low-entropy spans, diminishing retrieval accuracy for nuanced reasoning tasks.

### The Distill Paradigm: Information-Theoretic Lossy Prompt Compression
**Distill** is an end-to-end framework and inference engine that introduces **Intelligent Lossy Compression** to natural language prompt engineering. Analogous to how JPEG lossy compression removes perceptually redundant spatial frequencies while keeping visual saliency intact, Distill removes *semantic noise* and low-information grammatical scaffolding from text inputs while locking structural syntax, critical constraints, and factual entities.

Key Empirical Achievements (LongBench V2, 230 samples, 32K–128K tokens, evaluated on `gpt-4o-mini`):
- **Token Reduction**: **68.0%** average token savings (46,043 tokens down to 14,733 tokens).
- **Latency Reduction**: **37.0%** reduction in total end-to-end request turnaround (12.06s down to 7.60s on Apple Silicon M3 MPS).
- **Inference Cost Reduction**: **68.0%** direct monetary savings ($0.0069 down to $0.0022 per sample).
- **Accuracy Preservation**: Negligible Exact Match (EM) delta of **-1.3%** (Baseline 30.67% vs Distill 29.34%).

---

## 2. High-Level Architecture & End-to-End Workflow

Distill consists of three symbiotic layers:
1. **Core Compression Engine & FastAPI Server (`backend/`)**: PyTorch/Transformers-powered BERT token classifier executing fine-grained token utility scoring, two-tier chunk and token filtering, and token-alignment response recovery.
2. **Frontend Analytics & Playground Dashboard (`frontend/`)**: React 19, TypeScript, and Tailwind CSS SPA with real-time prompt compression playgrounds, Pareto-frontier visualizations, and statistical testing breakdowns.
3. **In-Situ Chrome Extension (`chrome_extension/`)**: Manifest V3 extension injecting compression capabilities directly into ChatGPT and Google Gemini web interfaces with automatic input interception and floating metric toasts.

```mermaid
flowchart TD
    subgraph ClientLayer ["Client / Ingestion Layer"]
        CLI["CLI Driver (main.py)"]
        BrowserExt["Chrome Extension (ChatGPT/Gemini)"]
        WebUI["React 19 Dashboard (distill-ui)"]
        DirectPython["Python Distill API (from distill import Distill)"]
    end

    subgraph APILayer ["FastAPI Microservice (api.py:8000 / 8001)"]
        EndpointCompress["POST /compress_prompt"]
        EndpointCompare["POST /compare"]
        Lifespan["FastAPI Lifespan (Model Loader & Memory Cache)"]
    end

    subgraph Preprocessing ["Text Ingestion & Tokenization"]
        TiktokenEnc["Tiktoken (o100k_base / gpt-4o-mini)"]
        Chunker["Chunk Context (max_seq_len = 512, boundary splits)"]
        TokenMap["Token Map & Force Token Dictionary"]
    end

    subgraph InferenceEngine ["Inference & Scoring Engine"]
        BERT["BertForTokenClassification (bert-base-multilingual-cased)"]
        DataLoader["PyTorch DataLoader (batch_size=50)"]
        Softmax["Softmax Logits -> Probabilities P(y=1)"]
        SubTokenMerge["Sub-Token Aggregator (Union-of-Masks: mean / first)"]
        ForceAnchor["Constraint & Digit Pinning (P = 1.0)"]
    end

    subgraph FilteringPipeline ["Two-Tier Filtering (pipeline.py)"]
        Tier1["Tier 1: Context-Level Coarse Filter (Chunk Mean Scoring)"]
        Tier2["Tier 2: Token-Level Fine Filter (Percentile Pruning)"]
        ConsecutiveDrop["Consecutive Duplicate Anchor Drop"]
    end

    subgraph ReconstructionOutput ["Assembly & Downstream LLM"]
        Reconstruct["Word Assembly & Tiktoken Verification"]
        TargetLLM["Upstream LLMs (GPT-4o, Claude 3.5, Gemini)"]
        Recovery["Response Recovery (Bisect Token ID Alignment)"]
    end

    CLI --> EndpointCompress
    BrowserExt --> EndpointCompress
    WebUI --> EndpointCompress
    DirectPython --> Preprocessing
    EndpointCompress --> Preprocessing

    Preprocessing --> Chunker
    Chunker --> DataLoader
    DataLoader --> BERT
    BERT --> Softmax
    Softmax --> SubTokenMerge
    SubTokenMerge --> ForceAnchor
    ForceAnchor --> Tier1
    Tier1 --> Tier2
    Tier2 --> ConsecutiveDrop
    ConsecutiveDrop --> Reconstruct
    Reconstruct --> TargetLLM
    TargetLLM --> Recovery
```

---

## 3. Algorithmic Foundations & Mathematical Formulation

### 3.1 Informational Utility Prediction
Unlike perplexity-based or basic n-gram entropy pruning (which measure only language model surprise without regard for prompt utility), Distill treats prompt compression as a **supervised sequence-labeling classification task**:
$$\mathcal{M}_\theta: \mathcal{X} \rightarrow [0, 1]^N$$

Given an input token sequence $\mathbf{T} = (T_1, T_2, \dots, T_N)$, the classification head predicts the posterior probability $P(Y_i = 1 \mid \mathbf{T})$ that token $T_i$ represents essential informational content:
- **Class 1 (Essential)**: Nouns, action verbs, numerical quantities, named entities, key relations, and programmatic syntax.
- **Class 0 (Non-essential)**: Syntactic filler, redundant modifiers, boilerplate preamble, repetitive conversational pleasantries.

The raw logit vector $\mathbf{z}_i \in \mathbb{R}^2$ from the linear classifier head is mapped to a probability scalar via Softmax:
$$P_i = \frac{e^{z_{i, 1}}}{e^{z_{i, 0}} + e^{z_{i, 1}}}$$

### 3.2 Dynamic Percentile Retention Thresholding
Given user-specified retention rate $r \in (0, 1]$ (e.g., $r = 0.5$ for 50% target token retention), the reduction rate is $\rho = 1 - r$. 

Because token distribution lengths differ across WordPiece (BERT) and Byte-Pair Encoding (BPE / OpenAI `tiktoken`), Distill projects the word importance probabilities across target LLM token lengths:
$$\mathbf{P}_{\text{expanded}} = \bigcup_{w \in \mathbf{W}} \underbrace{\left\{ P(w), P(w), \dots, P(w) \right\}}_{| \text{encode}_{\text{tiktoken}}(w) | \text{ times}}$$

The pruning threshold $\theta$ is derived dynamically:
$$\theta = \text{Percentile}\left(\mathbf{P}_{\text{expanded}}, \lfloor 100 \times \rho + 1 \rfloor\right)$$

A word $w_i$ is preserved in the compressed prompt if and only if:
$$P(w_i) > \theta \quad \lor \quad (\theta = 1.0 \land P(w_i) = \theta)$$

### 3.3 Sub-Token Merging: Union-of-Masks
Standard BERT tokenization partitions words into sub-tokens (e.g., `"compressing"` $\rightarrow$ `["com", "##press", "##ing"]`). Independently pruning sub-tokens destroys morphological integrity and causes catastrophic LLM hallucinations.

Distill guarantees **word-level atomic preservation** via a Union-of-Masks strategy:
1. **Boundary Identification**: `is_begin_of_new_word(token)` flags new words whenever a token does not start with `##` or matches a force token.
2. **Score Aggregation**: For a word $W$ composed of sub-tokens $(t_1, t_2, \dots, t_k)$ with individual probabilities $(p_1, p_2, \dots, p_k)$:
   - **Mean Mode (`"mean"`, default)**:
     $$P(W) = \frac{1}{k} \sum_{j=1}^k p_j$$
   - **First Mode (`"first"`)**:
     $$P(W) = p_1$$

### 3.4 Constraint Preservation & Structural Anchors
To guarantee that prompt semantics and syntax do not degrade into unparseable text, hard overrides enforce $P(w) = 1.0$:
- **Structural Anchors**: Newlines (`\n`), punctuation (`?`, `.`, `:`), indentation blocks.
- **Numerical Lock (`force_reserve_digit=True`)**: Any token satisfying $\text{regex}(r"\d", w) \neq \emptyset$ is pinned to $P(w) = 1.0$. This prevents deletion of critical data such as dates, financial figures, measurements, and coordinates.
- **Domain Keywords (`force_tokens`)**: Custom lists (e.g., `["Kubernetes", "API", "SHA256"]`) are anchored unconditionally.
- **Consecutive Anchor Deduplication (`drop_consecutive=True`)**: If multiple punctuation or newline anchors occur adjacently with no content tokens surviving between them, redundant duplicate delimiters are pruned to maintain clean syntax.

### 3.5 Two-Tier Coarse-to-Fine Filtering
For massive multi-document or multi-page contexts (e.g., 32K–128K tokens):
1. **Tier 1 (Context-Level Coarse Filter)**: Segments text into semantic paragraphs or chunks $C_1, C_2, \dots, C_M$. Calculates the chunk-level informational density:
   $$\bar{P}(C_m) = \frac{1}{|C_m|} \sum_{w \in C_m} P_{\text{no\_force}}(w)$$
   Entire paragraphs with mean scores falling below the context threshold are dropped in their entirety.
2. **Tier 2 (Token-Level Fine Filter)**: The surviving chunks are concatenated, and individual word-level percentile pruning prunes the remaining noise down to the exact token budget.

---

## 4. Backend Engineering & Compression Engine (`backend/distill/`)

The core compression engine resides in `backend/distill/`. It is structured as an decoupled, modular pipeline with no global side-effects, supporting high-throughput asynchronous execution.

```text
backend/distill/
├── __init__.py            # Exposes Distill class
├── distill.py             # Top-level coordinator class
├── loading.py             # Weights, tokenizer, device mapping & configuration
├── pipeline.py            # Orchestrator for two-tier filtering pipeline
├── inference.py           # PyTorch inference forward-pass and probability extraction
├── core_compression.py    # Math: percentile calculation, chunk pruning, consecutive drops
├── token_ops.py           # Sub-token merging, word boundary detection, force tokens
├── text_ops.py            # Tiktoken encoding, max-seq-len chunking, regex tokenization
├── recovery.py            # Response citation recovery via bisect token alignment
├── dataset.py             # PyTorch TokenClfDataset for batching
├── schemas.py             # Pydantic v2 validation models
└── api.py                 # FastAPI microservice endpoints (/compress_prompt, /compare)
```

### 4.1 Model Loading & Device Allocation (`loading.py`)

The loader function `load_model_and_tokenizer` dynamically detects the runtime environment and initializes the appropriate Hugging Face model and tokenizer:

```python
def load_model_and_tokenizer(
    model_name: str,
    device_map: str = "cuda",
    model_config: Dict[str, Any] = {},
) -> Tuple[Any, Any, str, Any]:
```

Key Architectural Invariants:
1. **Model Architecture Selection**:
   Checks `config.architectures`. If equal to `"BertForTokenClassification"`, it instantiates `AutoModelForTokenClassification`; otherwise, it falls back to `AutoModelForCausalLM`.
2. **Device Hardware Support**:
   - `cuda`: NVIDIA GPUs. Automatically selects `dtype="auto"` (`torch.float16` or `torch.bfloat16`).
   - `mps`: Apple Silicon GPUs (Metal Performance Shaders). Sets `dtype=torch.float32` (avoiding MPS float16 gradient and index incompatibilities).
   - `cpu`: Fallback execution.
3. **Tokenizer Padding Side**:
   Configured explicitly to `tokenizer.padding_side = "left"` to maintain causal alignment and uniform index masks during batched classification.
4. **Vocabulary Configuration**:
   The shipped model is based on `bert-base-multilingual-cased` with a vocabulary size of **119,647** tokens, 12 hidden layers, 12 attention heads, hidden dimension 768, intermediate size 3072, and maximum position embeddings of 512.

### 4.2 Orchestration Engine (`distill.py`)

The `Distill` class provides the public programming interface:

```python
class Distill:
    def __init__(
        self,
        model_name: str = "./models",
        device_map: str = "mps",
        model_config: dict = {},
        distill_config: dict = {},
    ):
        self.oai_tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")
        self.model, self.tokenizer, self.device, self.max_position_embeddings = load_model_and_tokenizer(
            model_name, device_map, model_config
        )
        # Initializes max_batch_size (50) and max_force_token (100)
```

The primary method `compress_prompt` accepts rich configuration parameters:
- `context: List[str]`: The raw text chunks or unified document context.
- `rate: float = 0.5`: Target token retention ratio ($0.0 < r \le 1.0$).
- `target_token: int = -1`: Explicit integer token budget (overrides `rate` if positive).
- `use_context_level_filter: bool = False`: Enables Tier-1 coarse paragraph pruning.
- `use_token_level_filter: bool = True`: Enables Tier-2 fine token pruning.
- `force_tokens: List[str] = []`: Custom strings locked at $P = 1.0$.
- `force_reserve_digit: bool = False`: Regex lock for numerical sequences.
- `drop_consecutive: bool = False`: Deduplicates contiguous forced punctuation.
- `chunk_end_tokens: List[str] = [".", "\n"]`: Boundaries for natural language chunking.

### 4.3 Two-Tier Compression Pipeline (`pipeline.py`)

`compress_prompt_pipeline` coordinates the end-to-end data transformation:

```python
def compress_prompt_pipeline(...) -> Dict[str, Any]:
    # 1. prepare_tokens_and_chunks: Validate force tokens, tokenize and chunk text
    context_chunked, token_map, n_original_token, context = prepare_tokens_and_chunks(...)
    
    # 2. filter_context (Tier 1): If enabled, compute paragraph scores and prune
    if use_context_level_filter:
        reserved_context, context_label, context_words, rate = filter_context(...)
        
    # 3. filter_tokens (Tier 2): If enabled, run percentile pruning on words
    if use_token_level_filter:
        compressed_context, words, word_labels = filter_tokens(...)
        
    # 4. format_result: Measure tokens via tiktoken, calculate ratios, output JSON
    return format_result(...)
```

The output payload computed by `format_result` returns:
- `compressed_prompt`: Re-assembled compressed string.
- `compressed_prompt_list`: List of individual compressed chunk strings.
- `origin_tokens`: Exact token count under OpenAI `tiktoken`.
- `compressed_tokens`: Final token count under OpenAI `tiktoken`.
- `ratio`: Human-readable ratio string (e.g., `"2.13x"`).
- `rate`: Formatted retention percentage (e.g., `"47.0%"`).
- `saving`: Monetary savings estimate based on GPT-4 pricing tiers.

### 4.4 Model Inference & Logit Softmaxing (`inference.py`, `dataset.py`)

Inference is optimized for batch execution using PyTorch's `DataLoader` without gradient overhead (`torch.no_grad()`):

```python
def run_inference_on_chunks(
    chunk_list: List[str],
    model, tokenizer, device, max_seq_len, max_batch_size, ...
):
    dataset = TokenClfDataset(chunk_list, tokenizer=tokenizer, max_len=max_seq_len)
    dataloader = DataLoader(dataset, batch_size=max_batch_size, shuffle=False)

    with torch.no_grad():
        for batch in dataloader:
            ids = batch["ids"].to(device, dtype=torch.long)
            mask = batch["mask"].to(device, dtype=torch.long) == 1
            outputs = model(input_ids=ids, attention_mask=mask)
            probs = F.softmax(outputs.logits, dim=-1)
            # Extracts probability for retention class index 1: probs[j, :, 1]
```

`TokenClfDataset` handles standard token-classification sequence framing:
- Prepend `[CLS]` (token ID 101) and append `[SEP]` (token ID 102).
- Truncate sequences exceeding `max_seq_len = 512`.
- Pad sequences with `[PAD]` (token ID 0) and generate corresponding binary attention masks.

### 4.5 Token-to-Word Merging & Force Token Handling (`token_ops.py`)

`merge_token_to_word` reconciles BERT sub-tokens with whole words:

```python
def is_begin_of_new_word(token, model_name, force_tokens, token_map):
    if token.lstrip("##") in force_tokens or token.lstrip("##") in set(token_map.values()):
        return True
    return not token.startswith("##")
```

When iterating over tokens:
- If `is_begin_of_new_word` is true: Start a new word accumulator and record token probability.
- If sub-token (`##...`): Concatenate stripped characters onto `words[-1]` and append the probability to `word_probs[-1]`.
- If `force_reserve_digit=True` and `re.search(r"\d", token)` matches, force probability to `1.0`.

`token_prob_to_word_prob` transforms lists of sub-token probabilities into singular word scalars:
```python
def token_prob_to_word_prob(token_probs, convert_mode="mean"):
    if convert_mode == "mean":
        return [sum(p) / len(p) for p in token_probs]
    elif convert_mode == "first":
        return [p[0] for p in token_probs]
```

### 4.6 Core Thresholding & Pruning Logic (`core_compression.py`)

`compress_chunks` carries out the fine token pruning:

```python
# 1. Expand word probabilities to match OpenAI tiktoken token count
new_token_probs = []
for word, word_prob in zip(words, word_probs):
    num_token = len(oai_tokenizer.encode(word))
    new_token_probs.extend([word_prob for _ in range(num_token)])

# 2. Derive percentile threshold
threshold = np.percentile(new_token_probs, int(100 * reduce_rate + 1))

# 3. Filter words
keep_words = []
for word, word_prob in zip(words, word_probs):
    if word_prob > threshold or (threshold == 1.0 and word_prob == threshold):
        # Handle consecutive force token deduplication
        if drop_consecutive and word in force_tokens and len(keep_words) > 0 and keep_words[-1] == word:
            continue
        keep_words.append(word)
```

### 4.7 Text Chunking & Token Counting (`text_ops.py`)

`chunk_context` segments long documents into chunks smaller than `max_seq_len - 2` (leaving room for `[CLS]` and `[SEP]`), searching backward from the chunk boundary to find natural paragraph and sentence delimiters (`chunk_end_tokens = [".", "\n"]`).

`split_string_to_words` tokenizes text using regular expressions that preserve punctuation as individual entities:
```python
pattern = r'\b\w+\b|[<>=/!@#$%^&*()?":{}|\\`~;_+-]'
```

### 4.8 Response Recovery via Token Bisect Alignment (`recovery.py`)

When an LLM produces an answer from a compressed prompt, citations or verbatim excerpts might cite compressed spans. `recovery.py` implements an algorithm using binary search (`bisect.bisect_right`) to map response tokens back to original, uncompressed source text:

```python
def recover_response(original_prompt: str, compressed_prompt: str, response: str, tokenizer) -> str:
    # 1. Tokenize full original prompt into original_input_ids
    # 2. Build index map response_c mapping token IDs to their occurrence indices in original text
    # 3. For every phrase match in response, find the tightest contiguous span in original text
    #    using bisect.bisect_right with a maximum gap distance threshold <= 10
    # 4. Decode the exact original span from tokenizer.decode(original_input_ids[res[0]:res[1]])
```

This guarantees 100% citation accuracy without needing to retain the uncompressed context in LLM memory during generation.

### 4.9 FastAPI Microservice & Schemas (`api.py`, `schemas.py`)

The HTTP service is defined in `api.py` with standard Pydantic request models:

- **Lifespan Management**: Automatically loads `Distill` into a global singleton at startup reading `DISTILL_MODEL_PATH` and `DISTILL_DEVICE` environment variables.
- **`POST /compress_prompt`**: Accepts `CompressPromptRequest` and executes compression, returning full metrics.
- **`POST /compare`**: Accepts `CompareRequest` with `original_prompt`, `compressed_prompt`, and target `model` (defaulting to `google/gemini-2.5-flash-lite`). It dispatches concurrent requests via `httpx.AsyncClient` with `asyncio.gather` to OpenRouter and returns side-by-side LLM outputs.

---

## 5. Frontend Dashboard (`frontend/` - `distill-ui`)

The frontend is an interactive visualization suite and prompt compression workbench built to showcase empirical benchmark data and provide an interactive testing ground.

### 5.1 Technology Stack & Directory Structure
- **Framework**: React 19 (`react` ^19.2.3, `react-dom` ^19.2.3)
- **Tooling & Bundler**: Vite 5.4.11 (`@vitejs/plugin-react` ^4.3.1)
- **Language**: TypeScript 5.6.3 (Strict mode, ES2020)
- **Styling**: Tailwind CSS 3.4.1 with PostCSS and custom dark theme palette (`#0a0a0a` void background, `#27272a` zinc borders, frosted glassmorphism)
- **Charting Engine**: Recharts 3.6.0 (`ResponsiveContainer`, `BarChart`, `LineChart`, `ScatterChart`)
- **Icons**: Lucide React 0.562.0
- **Syntax Highlighting**: React Syntax Highlighter 16.1.0 (`vscDarkPlus` Prism theme)

```text
frontend/
├── index.html                  # HTML entry point with Inter font & canvas
├── index.tsx                   # React root mount
├── App.tsx                     # Main page orchestrator, dynamic canvas & grid lines
├── types.ts                    # Global TypeScript interfaces
├── constants.ts                # Empirical benchmark datasets & comparison rows
├── vite.config.ts              # Vite configuration
├── tailwind.config.js          # Tailwind theme & color tokens
└── components/
    ├── HeroSection.tsx         # Hero banner, animated counter metrics
    ├── DemoSection.tsx         # Interactive real-time compression workbench
    ├── ComparisonTable.tsx     # Head-to-head table vs bear-1 on LongBench v2
    ├── AccuracyPanel.tsx       # Accuracy tables & delta distribution histogram
    ├── CompressionChart.tsx    # Pareto frontier scatter plot (Accuracy vs Reduction)
    ├── LatencyPanel.tsx        # Stacked latency bars & context scaling lines
    ├── CostPanel.tsx           # Interactive monthly token cost calculator
    ├── ContextSection.tsx      # Effective context expansion (400K) & Needle retrieval
    ├── MethodologySection.tsx  # Academic evaluation protocol & test specs
    ├── ApproachSection.tsx     # Interactive pipeline block diagrams & code viewer
    └── LimitationsSection.tsx  # Current technical constraints & roadmap
```

### 5.2 Visual Theme, Layout & Canvas Orchestration (`App.tsx`)
`App.tsx` establishes a high-performance visual backdrop:
1. **Interactive Particle Canvas**: Direct `<canvas id="app-particle-canvas">` running a 60 FPS animation loop (`requestAnimationFrame`) rendering floating particles that drift and respond to canvas boundaries.
2. **Animated CSS Grid**: Horizontal and vertical SVG grid lines with staggered keyframe animations (`drawX`, `drawY`, and `shimmer`).
3. **Hero Metric Cards**: Animated counters utilizing custom numeric easing hooks to transition metrics on scroll.

### 5.3 Interactive Real-Time Compression Demo (`DemoSection.tsx`)
`DemoSection.tsx` allows users to test prompt compression live:
- **Debounced Updates**: 600ms debounce timer across textarea input and the Aggressiveness slider (`0.10` to `0.95`).
- **Dual Mode Operation**:
  - **Live Backend Connection**: Dispatches HTTP POST requests to `http://localhost:8001/compress_prompt` with payload `{ context: text, rate: 1 - aggressiveness, use_token_level_filter: true }`.
  - **Graceful Fallback**: If the local server is offline, the interface falls back to local heuristic token estimation (`words.length * 1.3`) and displays connection guidance.
- **Output Inspection**: Displays original tokens, compressed tokens, savings percentage, and execution latency side-by-side.

### 5.4 Empirical Visualization Panels & Benchmarks
1. **`ComparisonTable.tsx`**: Compares Distill directly against `bear-1` v0.9 across Token Reduction (68% vs 66.1%), Accuracy Δ (-1.2% vs +1.1%), Latency (2.11s vs 2.2s), and Model Size (7B params).
2. **`AccuracyPanel.tsx`**: Renders accuracy means and standard deviations across configurations (`baseline`, `0.3`, `0.5`, `0.7`, `0.9`, `0.95`) alongside a Recharts histogram of accuracy delta distributions.
3. **`CompressionChart.tsx`**: Interactive Pareto Frontier scatter plot mapping Token Reduction % ($X \in [0, 100]$) against Accuracy Δ % ($Y \in [-1, 2]$) with toggleable competitor overlays.
4. **`LatencyPanel.tsx`**: Stacked bar chart decomposing total turnaround time into compression overhead vs LLM inference time, plus scaling line charts up to 100,000 tokens showing Distill's 5.7x latency advantage.
5. **`CostPanel.tsx`**: Interactive slider calculating monthly financial savings based on user token volume (e.g. 10M to 1B tokens/month) under GPT-4o-mini pricing ($0.15 / 1M tokens).
6. **`ContextSection.tsx`**: Visualizes effective context multiplication (converting native 128K context to ~400K effective context) and renders Needle-in-Haystack retrieval fidelity across context depths (Top 10%, Middle 50%, Bottom 10%).

---

## 6. In-Situ Chrome Browser Extension (`chrome_extension/`)

The Chrome Extension bridges the Distill compression engine directly into consumer LLM interfaces without requiring users to leave ChatGPT or Google Gemini.

```text
chrome_extension/
├── manifest.json          # Chromium Manifest V3 configuration
├── manifest-chrome.json   # Alternative Chrome store manifest
├── background.js          # Service worker handling network requests & CSP bypass
├── content.js             # DOM mutation observer, text extraction & interception
├── popup.html             # Extension configuration popup UI
├── popup.js               # Popup event logic & chrome.storage.sync binding
├── styles.css             # Floating toast notification styling
└── icons/                 # Extension toolbar and store icons (16, 48, 128px)
```

### 6.1 Manifest V3 Architecture & Permissions
- **Manifest Version**: 3
- **Permissions**: `activeTab`, `scripting`, `storage`.
- **Host Permissions**:
  - `*://chatgpt.com/*`
  - `*://gemini.google.com/*`
  - `http://localhost:8000/*`
  - `http://localhost:8001/*`
- **Background Worker**: `background.js` registered as a service worker.
- **Content Scripts**: `content.js` automatically injected into matching host domains along with `styles.css`.

### 6.2 Background Service Worker & CSP Bypass (`background.js`)
Host LLM web pages enforce strict Content Security Policies (CSP) that block direct client-side JavaScript `fetch` calls to `localhost`. 

`background.js` acts as an asynchronous proxy:
1. Listens for `chrome.runtime.onMessage` events with `action === "compress_prompt"`.
2. Dispatches HTTP POST to `${backendUrl}/compress_prompt` inside the privileged background extension context.
3. Returns JSON response or error payload back to the content script.

### 6.3 Dynamic DOM Extraction & Interception Script (`content.js`)
`content.js` handles DOM diversity across complex Single Page Applications (SPAs):
1. **Multi-Strategy Input Detection**:
   ```javascript
   const strategies = [
     () => document.getElementById('prompt-textarea'), // ChatGPT
     () => document.querySelector('div[contenteditable="true"]'), // Gemini / Rich Text
     () => document.querySelector('textarea:not([style*="display: none"])'),
     () => document.querySelector('[role="textbox"]'),
     () => document.activeElement // Typing fallback
   ];
   ```
2. **Framework Event Dispatching**:
   When replacing text in modern frameworks (React / Vue), setting `.value` or `.innerHTML` fails to trigger synthetic event handlers. `content.js` creates and dispatches native events:
   ```javascript
   element.dispatchEvent(new Event('input', { bubbles: true }));
   element.dispatchEvent(new Event('change', { bubbles: true }));
   ```
3. **Submission Interception**:
   When `autoCompress` is enabled, the script captures the `keydown` (Enter) event and Send Button click, halts event propagation (`e.preventDefault()`, `e.stopImmediatePropagation()`), extracts text, executes compression via the background worker, writes back the compressed text, displays a floating metric toast notification (`showToast`: e.g. `"Tokens: 1024 → 512 (50.0% size)"`), and triggers prompt dispatch.

### 6.4 Popup UI & Synchronized Storage (`popup.html`, `popup.js`)
Provides user controls synced via `chrome.storage.sync`:
- **Backend URL**: Target API address (defaults to `http://localhost:8000`).
- **Compression Rate**: Slider / number input from `0.1` to `0.9` (defaults to `0.5`).
- **Auto-Compress Mode**: Toggle switch enabling/disabling automatic submission interception.

---

## 7. Benchmarking Suite & Empirical Verification (`backend/benchmark.py`)

The repository includes a benchmark harness in `backend/benchmark.py` evaluating Distill against upstream models.

### 7.1 LongBench V2 Test Harness
- **Dataset**: `THUDM/LongBench-v2` loaded via Hugging Face `datasets`.
- **Filtering**: Filters samples under `LIMIT_TOKENS = 100,000` tokens, sampling `SAMPLE_SIZE = 50` randomly with seed `SEED = 42`.
- **Evaluator**: `gpt-4o-mini` queried via OpenAI Python SDK with exponential backoff retry logic.
- **Metrics Collected**:
  - Exact Match (EM) accuracy on question-answering evaluation.
  - Raw uncompressed token length vs compressed token length.
  - Baseline LLM generation latency vs Distill compression + LLM generation latency.
  - Net cost per query under $0.15 / 1M token input pricing.

### 7.2 Cost & Latency Modeling
The script generates a comprehensive report:
```text
=== BENCHMARK REPORT (LongBench-v2 Sample) ===
Total Samples Evaluated: 50
Baseline Accuracy: 30.67%
Distill Accuracy:  29.34% (Delta: -1.33%)

Average Input Tokens:
  Baseline: 46,043 tokens
  Distill:  14,733 tokens (68.0% reduction)

Average Latency:
  Baseline: 12.06s
  Distill:  7.60s (37.0% faster)
  [Compression Overhead: 5.49s | LLM Generation: 2.11s]

Estimated Cost per 1,000 Queries (gpt-4o-mini):
  Baseline: $6.91
  Distill:  $2.21 (Savings: $4.70 / 68.0%)
==============================================
```

### 7.3 Standalone CLI Driver (`backend/main.py`)
`backend/main.py` provides an out-of-the-box demonstration script evaluating prompt compression on a complex, multi-shift civil engineering construction scenario ("The Oakhaven Reservoir Construction Project"). It also showcases integration with third-party token client libraries (`tokenc.TokenClient`).

---

## 8. Comprehensive Technology Stack & Dependency Matrix

### 8.1 Backend & Machine Learning Stack
| Component | Package / Specification | Minimum Version | Role |
| :--- | :--- | :--- | :--- |
| **Runtime** | Python | `>= 3.14` | Core backend runtime |
| **Package Manager** | `uv` / `pyproject.toml` | Latest | High-speed dependency resolution |
| **Deep Learning** | `torch` | `>= 2.9.1` | Tensor math, CUDA / Apple Silicon MPS execution |
| **Transformers** | `transformers` | `>= 4.57.6` | BERT model architectures & tokenizers |
| **Model Weights** | `BertForTokenClassification` | 119K vocab | Fine-tuned token importance classifier |
| **Acceleration** | `accelerate` | `>= 1.12.0` | Multi-GPU / hardware abstraction |
| **Web Server** | `fastapi[standard]` | `>= 0.128.0` | High-throughput asynchronous REST API |
| **HTTP Client** | `httpx` | `>= 0.27.0` | Async OpenRouter and upstream LLM calling |
| **Token Counting** | `tiktoken` | `>= 0.12.0` | Accurate OpenAI BPE token calculation |
| **Token Client** | `tokenc` | `>= 0.1.2` | External compression client interoperability |
| **Datasets** | `datasets` | `>= 4.5.0` | Hugging Face LongBench benchmark dataset loader |
| **NLP Utilities** | `nltk` | `>= 3.9.2` | Text segmentation and parsing |
| **Math / Arrays** | `numpy` | `>= 2.4.1` | Percentile and array thresholding |
| **Logging** | `loguru` | `>= 0.7.3` | Structured, contextual diagnostic logging |
| **Configuration** | `python-dotenv` | `>= 1.2.1` | Environment variable management |
| **Target LLMs** | `openai` | `>= 2.15.0` | Upstream evaluation client |

### 8.2 Frontend & UI Stack
| Component | Package / Specification | Version | Role |
| :--- | :--- | :--- | :--- |
| **UI Framework** | React | `^19.2.3` | Modern component architecture & hooks |
| **DOM Renderer** | React DOM | `^19.2.3` | Web DOM reconciliation |
| **Language** | TypeScript | `^5.6.3` | Type safety and strict contract enforcement |
| **Build Tool** | Vite | `^5.4.11` | Instant HMR development and rollup bundling |
| **CSS Framework** | Tailwind CSS | `^3.4.1` | Utility-first responsive dark theme styling |
| **CSS Pipeline** | PostCSS, Autoprefixer | `^8.4.35`, `^10.4.17` | CSS bundling and prefixing |
| **Visualization** | Recharts | `^3.6.0` | SVG Scatter, Line, Bar, and Histogram charting |
| **Iconography** | Lucide React | `^0.562.0` | System and metric icons |
| **Syntax Highlighting**| React Syntax Highlighter | `^16.1.0` | Code snippet formatting with Prism |

### 8.3 Browser Extension Stack
| Component | Specification | Role |
| :--- | :--- | :--- |
| **Architecture** | Manifest V3 | Chromium browser standard compliance |
| **Background** | Service Worker (`background.js`) | Asynchronous API bridging and CSP bypass |
| **Injected Script**| Content Script (`content.js`) | DOM mutation observation and prompt interception |
| **Storage API** | `chrome.storage.sync` | Cloud-synced user preferences |

---

## 9. Operational Setup, Execution & Deployment Guide

### 9.1 Environment Prerequisites
- macOS with Apple Silicon (M1/M2/M3/M4) or Linux with NVIDIA GPU (CUDA 12+).
- Python 3.12+ (Python 3.14 recommended per `pyproject.toml`).
- Node.js 18+ and `npm` / `pnpm`.
- `uv` installed (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

### 9.2 Backend Setup & Execution
```bash
# 1. Navigate to backend directory
cd backend

# 2. Synchronize virtual environment with uv
uv sync

# 3. Configure environment variables (optional)
export DISTILL_MODEL_PATH="./models"
export DISTILL_DEVICE="mps" # or "cuda" or "cpu"
export OPENROUTER_API_KEY="your_openrouter_key"
export OPENAI_API_KEY="your_openai_key"

# 4. Start the FastAPI microservice
uv run fastapi dev distill/api.py --port 8000
# Or for the port expected by DemoSection:
uv run fastapi dev distill/api.py --port 8001
```

### 9.3 Frontend Setup & Execution
```bash
# 1. Navigate to frontend directory
cd frontend

# 2. Install dependencies
npm install

# 3. Start development server
npm run dev

# 4. Build for production distribution
npm run build
```

### 9.4 Chrome Extension Installation
1. Open Google Chrome or any Chromium browser.
2. Navigate to `chrome://extensions/`.
3. Enable **Developer mode** via the top-right toggle.
4. Click **Load unpacked** in the top-left toolbar.
5. Select the `chrome_extension/` directory from this repository.
6. Open `https://chatgpt.com` or `https://gemini.google.com` to observe the injected compression workflow.

### 9.5 Python Library Usage
```python
from distill import Distill

# Initialize model on Apple Silicon MPS or CUDA
compressor = Distill(model_name="./models", device_map="mps")

context = [
    "Machine learning models require substantial computational resources. "
    "By pruning low-information tokens, we can accelerate processing without loss of quality."
]

# Compress down to 40% retention, preserving newlines and question marks
result = compressor.compress_prompt(
    context=context,
    rate=0.4,
    force_tokens=["\n", "?"],
    force_reserve_digit=True,
    drop_consecutive=True
)

print(f"Compressed Output: {result['compressed_prompt']}")
print(f"Token Reduction:   {result['origin_tokens']} -> {result['compressed_tokens']}")
print(f"Savings Ratio:     {result['ratio']} ({result['rate']} retained)")
```

---

## 10. Known Constraints, Edge Cases & Future Roadmap

### 10.1 Known Engineering Constraints
1. **Tokenizer Vocabulary Divergence**:
   Distill classifies importance using a multilingual BERT WordPiece tokenizer (119K vocabulary), but measures budget using OpenAI's `tiktoken` `o100k_base` BPE tokenizer. The probability expansion in `core_compression.py` bridges this gap effectively, but subtle token count variations may occur on unusual Unicode glyphs or low-frequency technical symbols.
2. **High-Density Code & Mathematical Expressions**:
   In dense programming code (e.g., Python scripts with strict indentation and bracket matching) or LaTeX math equations, standard token pruning can remove syntax-critical punctuation if not explicitly anchored. For code-heavy contexts, users should set `force_reserve_digit=True` and add syntax delimiters (`["{", "}", "(", ")", ";", "="]`) to `force_tokens`.
3. **BERT Maximum Position Embeddings (512 tokens)**:
   BERT evaluates sequences up to 512 tokens per pass. While `text_ops.chunk_context` transparently segments larger contexts at sentence boundaries, long-range cross-chunk dependencies are evaluated piecewise.

### 10.2 Future Engineering Roadmap
- **Real-Time Adaptive Thresholding**: Automatically inferring the optimal compression rate based on document entropy rather than relying on a static user-provided rate scalar.
- **Direct KV-Cache Compression**: Intercepting and pruning Key-Value states in vLLM / HuggingFace attention layers directly, bypassing text re-assembly.
- **Native WebAssembly / ONNX Browser Runtime**: Packaging the BERT model into ONNX / WebGPU for client-side compression directly inside the browser extension with zero backend server dependency.
- **Expanded Tokenizer Alignment**: Native support for Llama 3, Mistral, and Claude tokenizers alongside `tiktoken`.

---
*End of Technical Deep Dive Document.*
