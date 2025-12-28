# vLLM Performance & Architecture Guide
## PagedAttention, KV Cache Management, Prefix Caching & Continuous Batching

---

# Table of Contents

1. [CEO Explanation](#1-ceo-explanation)
2. [Intern Onboarding Explanation](#2-intern-onboarding-explanation)
3. [Engineering Deep Dive](#3-engineering-deep-dive)
4. [Practical Playbook](#4-practical-playbook)
5. [Minimal Optimized Starter Snippets](#5-minimal-optimized-starter-snippets)
6. [What I Would Do Next Week](#6-what-i-would-do-next-week)

---

# 1. CEO Explanation

## The Story of LLM Inference: Prefill vs Decode

Imagine you're running a call center where agents (the GPU) answer questions. Each question has two phases:

1. **Prefill Phase**: The agent reads and understands the entire question (prompt). This is compute-heavy—the agent is thinking hard but working on one task.

2. **Decode Phase**: The agent speaks the answer one word at a time. This is memory-heavy—the agent needs to remember everything said so far while producing each word.

The **decode phase is the bottleneck** for most production workloads. Why? Because for each new word, the model must:
- Load the entire conversation history from GPU memory
- Do a tiny amount of math
- Produce one token

This is like an agent re-reading the entire transcript for every single word they speak.

## What Makes Inference Expensive

| Cost Driver | Impact | Business Translation |
|-------------|--------|---------------------|
| **KV Cache Memory** | Stores conversation history; grows with each token | More concurrent users = more memory needed |
| **Memory Bandwidth** | Moving data from GPU memory to compute units | Bottleneck during decode = slower responses |
| **GPU Compute** | Matrix multiplications | Mostly saturated during prefill only |

**The key insight**: During decode, GPUs are ~10-30% utilized on compute but **bottlenecked on memory bandwidth**. You're paying for expensive compute that sits idle waiting for data to load.

> **Citation**: "For LLM serving, KV cache can take up 30% or more GPU memory... This inefficient use of memory limits the batch size."  
> — [vLLM Paper (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180), Section 2.2

## PagedAttention Intuition: Why Paging Beats Monolithic Allocation

### The Old Way (Monolithic Allocation)
Imagine a hotel that pre-books entire floors for each guest, even if they might leave early:

```
Guest A books: Floor 1-10 (uses 3 floors, wastes 7)
Guest B books: Floor 11-20 (uses 8 floors, wastes 2)  
Guest C: "Sorry, no floors available" (even though 9 floors are empty!)
```

This is **memory fragmentation**—unusable gaps between allocations.

### The vLLM Way (PagedAttention)
Now imagine the hotel gives out rooms one-by-one from a shared pool:

```
Guest A: Rooms 1, 2, 3 (allocated as needed)
Guest B: Rooms 4, 5, 6, 7, 8, 9, 10, 11 (allocated as needed)
Guest C: Rooms 12, 13 (no problem!)
Pool: 87 rooms still available
```

**PagedAttention divides GPU memory into fixed-size blocks (pages)** and allocates them on-demand. The result:

| Metric | Improvement |
|--------|-------------|
| Memory Waste | Near-zero (was 60-80%) |
| Batch Size | 2-4x larger |
| Throughput | 2-4x higher |
| Cost per Token | 50-75% lower |

> **Citation**: "PagedAttention achieves near-zero waste in KV cache memory...enables batching more requests together, improving throughput by 2-4×."  
> — [vLLM Paper](https://arxiv.org/abs/2309.06180), Abstract

## What Prefix Caching Does (Business Terms)

**Scenario**: Your customer service bot uses this system prompt for every conversation:

```
"You are a helpful customer service agent for Acme Corp. 
Our policies are: [2000 tokens of policy text]..."
```

### Without Prefix Caching:
Every request re-processes those 2000 tokens = **wasted compute + latency**

### With Prefix Caching:
First request processes the prefix → stored in cache  
Subsequent requests → **instant lookup, skip 2000 tokens of work**

| Benefit | Impact |
|---------|--------|
| **TTFT (Time to First Token)** | 50-90% reduction for cached prefixes |
| **Throughput** | Higher (less redundant work) |
| **Cost** | Lower (fewer GPU cycles wasted) |

> **Citation**: "Automatic Prefix Caching (APC) caches the KV cache of existing queries, so that a new query can directly reuse the KV cache if it shares the same prefix with one of the existing queries."  
> — [vLLM APC Design Doc](https://docs.vllm.ai/en/latest/design/automatic_prefix_caching.html)

## When to Choose vLLM

### Best Fit ✅
- High-concurrency API serving (many simultaneous users)
- Workloads with shared prefixes (system prompts, RAG context)
- Multi-turn chat (conversation history reuse)
- Throughput-focused batch processing

### Poor Fit ❌
- Single-user, single-request scenarios
- Extremely long contexts with no prefix sharing
- Highly diverse prompts with zero overlap
- Edge deployment with minimal memory

## Decision Table: If Your Workload Looks Like X, Expect Y Gains

| Workload Pattern | Expected vLLM Gain | Prefix Caching Benefit | Key Metric Improved |
|-----------------|-------------------|----------------------|-------------------|
| **Chat API (many users, same system prompt)** | 3-4x throughput | HIGH (50-90% TTFT drop) | Throughput, TTFT |
| **RAG with shared document chunks** | 2-3x throughput | HIGH | TTFT, cost |
| **Batch processing (diverse prompts)** | 2-4x throughput | LOW | Throughput |
| **Agent loops (tool calls, same context)** | 2-3x throughput | VERY HIGH | TTFT, latency |
| **Single long conversation** | 1.5-2x throughput | MEDIUM | Memory efficiency |
| **Single request, no concurrency** | ~1x (minimal gain) | N/A | None significant |

---

# 2. Intern Onboarding Explanation

## Step-by-Step: How LLM Inference Actually Works

### Step 1: Tokenization
Text → numbers (tokens)
```
"Hello, world!" → [15496, 11, 1917, 0]
```

### Step 2: Prefill (Understanding the Prompt)
All input tokens are processed **in parallel** through the transformer:

```
Tokens: [15496, 11, 1917, 0]
           ↓      ↓     ↓    ↓
      ┌─────────────────────────┐
      │   Transformer Layers    │  ← GPU compute-bound
      │   (Attention + FFN)     │  ← All tokens at once
      └─────────────────────────┘
           ↓      ↓     ↓    ↓
     K₁,V₁  K₂,V₂ K₃,V₃ K₄,V₄  ← KV cache generated
```

**Output**: 
- KV cache for all input tokens (stored for later)
- Logits for the last position (to predict next token)

### Step 3: KV Cache Growth During Decode

Each decode step:
1. Process ONLY the new token (not the whole sequence)
2. **But**: Must attend to ALL previous tokens → requires full KV cache

```
Step 1: Input="Hello" → Output="," → KV cache: [K₁,V₁]
Step 2: Input=","     → Output="how" → KV cache: [K₁,V₁, K₂,V₂]
Step 3: Input="how"   → Output="are" → KV cache: [K₁,V₁, K₂,V₂, K₃,V₃]
...and so on
```

**Memory grows linearly** with sequence length.

### Step 4: The Decode Loop

```
┌─────────────────────────────────────────────────────────────────┐
│                      DECODE LOOP                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │  1. Load KV cache from GPU memory (memory-bound!)       │    │
│  │  2. Compute attention(Q, K, V) for new token only       │    │
│  │  3. Run FFN layers                                       │    │
│  │  4. Sample next token                                    │    │
│  │  5. Append new K,V to cache                             │    │
│  │  6. If not EOS → loop                                   │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

## What is KV Cache and Why is it Huge?

### The K and V Tensors
For each transformer layer, attention computes:
```
Attention(Q, K, V) = softmax(QK^T / √d) × V
```

- **K (Keys)**: Shape = `[seq_len, num_kv_heads, head_dim]`
- **V (Values)**: Shape = `[seq_len, num_kv_heads, head_dim]`

### Why It's Huge: A Concrete Example

**Model**: Llama 3.1 8B
- 32 layers
- 8 KV heads per layer
- 128 head dimension
- bfloat16 (2 bytes per element)

**For 1 sequence of 4096 tokens**:
```
KV cache size = 2 (K and V) × 32 layers × 4096 tokens × 8 heads × 128 dim × 2 bytes
             = 536 MB per sequence!
```

**For 100 concurrent users**: 53.6 GB just for KV cache!

### Why Fragmentation Matters

Without paging, memory looks like this:

```
GPU Memory (80GB):
┌──────────┬────────┬──────────┬────────┬──────────┬─────────────┐
│  Seq A   │  FREE  │  Seq B   │  FREE  │  Seq C   │    FREE     │
│ (512MB)  │ (64MB) │ (1.2GB)  │(128MB) │ (300MB)  │   (????)    │
└──────────┴────────┴──────────┴────────┴──────────┴─────────────┘
              ↑                    ↑
         Fragmented gaps - unusable for new sequences!
```

Even with "free" memory, you can't fit a new 200MB sequence because no single contiguous block is big enough.

## PagedAttention Mental Model

### Blocks/Pages Concept

```
┌─────────────────────────────────────────────────────────────────┐
│  PHYSICAL GPU MEMORY (divided into fixed-size blocks)          │
├─────────────────────────────────────────────────────────────────┤
│  Block 0  │  Block 1  │  Block 2  │  Block 3  │  Block 4  │ ...│
│  (256 tok)│  (256 tok)│  (256 tok)│  (256 tok)│  (256 tok)│    │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  LOGICAL SEQUENCES (use non-contiguous blocks via block_table) │
├─────────────────────────────────────────────────────────────────┤
│  Sequence A: block_table = [0, 3, 7]     → 768 tokens          │
│  Sequence B: block_table = [1, 2, 5, 6]  → 1024 tokens         │
│  Sequence C: block_table = [4]           → 256 tokens          │
└─────────────────────────────────────────────────────────────────┘
```

### Allocation Strategy

1. **New sequence arrives**: Allocate only blocks needed for input tokens
2. **Decode produces tokens**: When current block fills up → allocate new block
3. **Sequence completes**: Return all blocks to free pool

### Block Reuse (Prefix Caching Integration)

```
Sequence A: "System prompt..." → fills blocks [0, 1, 2]
            Hash of token content stored with each block

Sequence B: "System prompt..." (same!)
            └── Hash matches blocks [0, 1, 2]
            └── REUSE! Don't recompute, just reference.
            
Sequence B continues: "...user question"
            └── Allocates NEW block [3] for unique content
```

### Eviction Under Memory Pressure

When memory is full:
1. Find blocks with `ref_count == 0` (no sequence using them)
2. Prioritize evicting blocks that are less likely to be reused
3. If actively used sequence needs memory → **preemption** (evict + re-queue)

## Automatic Prefix Caching Mental Model

### Shared Prefixes

```
Request 1: "You are a helpful assistant. What is 2+2?"
Request 2: "You are a helpful assistant. What is the capital of France?"
Request 3: "You are a helpful assistant. Explain quantum physics."
           └────────────────────────────┘
                   SHARED PREFIX (cacheable!)
```

### Radix Tree Lookup (Simplified)

```
                    ROOT
                      │
        ┌─────────────┴─────────────┐
        │                           │
   "You are a"                 "Hello, I"
        │                           │
   "helpful assistant"         "need help"
        │                           
   "."  ─────┬──────┐              
             │      │
      "What is"  "Explain"
```

Each node = a **block of tokens** with its KV cache precomputed.

### Partial Match Example

```
Query: "You are a helpful assistant. What is the meaning of life?"

Radix Tree Traversal:
1. Match "You are a" ✓ → reuse KV
2. Match "helpful assistant" ✓ → reuse KV  
3. Match "." ✓ → reuse KV
4. Match "What is" ✓ → reuse KV
5. "the meaning of life?" → NO MATCH → compute fresh

Result: 4 blocks reused, only 1 block computed!
```

## ASCII Diagrams

### A) KV Cache as Pages/Blocks Across Requests

```
Time →

T=0: Request A arrives (500 tokens)
┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
│Block 0 │Block 1 │        │        │        │        │        │        │
│  A:0   │ A:1    │ FREE   │  FREE  │  FREE  │  FREE  │  FREE  │  FREE  │
└────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘

T=1: Request B arrives (300 tokens) 
┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
│Block 0 │Block 1 │Block 2 │        │        │        │        │        │
│  A:0   │ A:1    │  B:0   │  FREE  │  FREE  │  FREE  │  FREE  │  FREE  │
└────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘

T=2: A decodes, needs more blocks; B decodes
┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
│Block 0 │Block 1 │Block 2 │Block 3 │Block 4 │        │        │        │
│  A:0   │ A:1    │  B:0   │ A:2    │ B:1    │  FREE  │  FREE  │  FREE  │
└────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘

T=3: Request A finishes
┌────────┬────────┬────────┬────────┬────────┬────────┬────────┬────────┐
│ *0     │  *1    │Block 2 │  *3    │Block 4 │        │        │        │
│(evict?)│(evict?)│  B:0   │(evict?)│ B:1    │  FREE  │  FREE  │  FREE  │
└────────┴────────┴────────┴────────┴────────┴────────┴────────┴────────┘
  * = ref_count=0, available for eviction OR reuse if hash matches
```

### B) Continuous Batching Timeline

```
Without Continuous Batching (static batching):
─────────────────────────────────────────────────────────────────────►
│  Batch 1: [A, B, C]        │ Wait │ Batch 2: [D, E, F]       │
│  (wait for longest)        │      │ (wait for longest)       │
└────────────────────────────┴──────┴──────────────────────────┘
  A finishes early ──► sits idle!

With Continuous Batching:
─────────────────────────────────────────────────────────────────────►
│ A │ A │ A │ A │ A │       │       │       │       │
│ B │ B │ B │ B │ B │ B │ B │ B │   │       │       │
│ C │ C │ C │ C │ C │ C │ C │ C │ C │ C │   │       │
│   │   │   │ D │ D │ D │ D │ D │ D │ D │ D │ D │   │  ← D joins mid-batch!
│   │   │   │   │   │ E │ E │ E │ E │ E │ E │ E │ E │  ← E joins when A finishes
└───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
        ↑ Requests enter/exit dynamically each step
```

### C) Prefix Cache Radix Tree with Partial Match

```
RADIX TREE (simplified: each node = 1 block of tokens)

                         [ROOT]
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
    ┌─────┴─────┐     ┌─────┴─────┐     ┌─────┴─────┐
    │ "System:" │     │ "Hello," │     │ "[INST]"  │
    │ hash=A1   │     │ hash=B1  │     │ hash=C1   │
    │ KV cached │     │ KV cached│     │ KV cached │
    └─────┬─────┘     └──────────┘     └───────────┘
          │
    ┌─────┴─────┐
    │ "You are" │
    │ hash=A2   │
    │ KV cached │
    └─────┬─────┘
          │
    ┌─────┴─────────────────┐
    │                       │
┌───┴────┐            ┌─────┴────┐
│"a help"│            │"an exper"│
│hash=A3a│            │hash=A3b  │
│KV cache│            │KV cached │
└────────┘            └──────────┘


QUERY: "System: You are a helpful assistant. Answer: France"

LOOKUP PROCESS:
1. Root → "System:" → MATCH (hash A1) ✓ → reuse KV
2. → "You are" → MATCH (hash A2) ✓ → reuse KV
3. → "a help" → PARTIAL MATCH (only "a help" part) ✓ → reuse KV
4. → "ful assistant. Answer: France" → NO MATCH → compute fresh

RESULT: 3 blocks HIT, 1 block MISS → 75% cache hit
```

### D) How Paged KV + Prefix Caching Compose

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SEQUENCE LIFECYCLE                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. NEW REQUEST ARRIVES                                             │
│     ┌─────────────────────────────────────────────────────────┐    │
│     │ Token IDs: [101, 102, 103, 104, 105, 106, 107, 108...]  │    │
│     └─────────────────────────────────────────────────────────┘    │
│                              │                                      │
│                              ▼                                      │
│  2. BLOCK MANAGER: Prefix Cache Lookup                              │
│     ┌─────────────────────────────────────────────────────────┐    │
│     │ Block 0: tokens[0:256]   → hash lookup → HIT! (Block 7) │    │
│     │ Block 1: tokens[256:512] → hash lookup → HIT! (Block 3) │    │
│     │ Block 2: tokens[512:600] → hash lookup → MISS           │    │
│     └─────────────────────────────────────────────────────────┘    │
│                              │                                      │
│                              ▼                                      │
│  3. ALLOCATION RESULT                                               │
│     ┌─────────────────────────────────────────────────────────┐    │
│     │ block_table = [7, 3, 12]  (12 is newly allocated)       │    │
│     │ num_cached_tokens = 512   (blocks 0,1 = 512 tokens)     │    │
│     │ tokens_to_compute = 88    (600 - 512)                   │    │
│     └─────────────────────────────────────────────────────────┘    │
│                              │                                      │
│                              ▼                                      │
│  4. PREFILL: Only compute uncached tokens                          │
│     ┌─────────────────────────────────────────────────────────┐    │
│     │ input_ids = tokens[512:600]  (only 88 tokens!)          │    │
│     │ positions = [512, 513, ..., 599]                        │    │
│     │ Attention reads K,V from blocks 7,3 for cached context  │    │
│     │ New K,V written to block 12                             │    │
│     └─────────────────────────────────────────────────────────┘    │
│                              │                                      │
│                              ▼                                      │
│  5. DECODE: Standard decode loop                                    │
│     ┌─────────────────────────────────────────────────────────┐    │
│     │ Each step: read from all blocks in block_table          │    │
│     │ Append to last block until full → allocate new block    │    │
│     │ Block 12 fills up → allocate Block 15                   │    │
│     │ block_table = [7, 3, 12, 15]                            │    │
│     └─────────────────────────────────────────────────────────┘    │
│                              │                                      │
│                              ▼                                      │
│  6. COMPLETION: Release blocks                                      │
│     ┌─────────────────────────────────────────────────────────┐    │
│     │ Block 7:  ref_count-- (might stay cached for reuse)     │    │
│     │ Block 3:  ref_count-- (might stay cached for reuse)     │    │
│     │ Block 12: ref_count-- → 0 (available for eviction)      │    │
│     │ Block 15: ref_count-- → 0 (available for eviction)      │    │
│     │ Unique blocks: evicted under memory pressure            │    │
│     │ Shared blocks: retained for future prefix matches       │    │
│     └─────────────────────────────────────────────────────────┘    │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 3. Engineering Deep Dive

## PagedAttention: The Core Problem & Solution

### Problem: Memory Fragmentation in LLM Serving

Traditional serving allocates contiguous memory per sequence:
- Must reserve max possible length upfront (wasteful)
- Variable sequence lengths → external fragmentation
- Early termination → internal fragmentation
- Reported waste: **60-80%** of allocated memory unused

> **Citation**: "We find that 60%–80% of memory is wasted due to fragmentation and over-reservation."  
> — [vLLM Paper](https://arxiv.org/abs/2309.06180), Section 2.2

### Solution: Virtual Memory Abstraction for KV Cache

PagedAttention applies OS virtual memory concepts:
- **Physical blocks**: Fixed-size chunks of GPU memory (e.g., 16 tokens × KV size)
- **Logical blocks**: Sequence's view of contiguous storage
- **Block table**: Maps logical → physical (indirection layer)

**Key insight**: Attention computation is **associative over keys**—it doesn't care about physical memory layout, only logical order.

### Implementation Details (from nano-vllm reference)

```python
# Block structure (simplified from block_manager.py)
class Block:
    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0     # Reference counting for sharing
        self.hash = -1          # Content hash for prefix matching
        self.token_ids = []     # Actual tokens (for verification)
```

Block allocation strategy:
1. Check if content hash exists in `hash_to_block_id` → **cache hit**
2. If hit but `token_ids` don't match → **hash collision**, allocate fresh
3. If miss → allocate from `free_block_ids`

## Block Manager: Allocation, Reuse, Eviction

### Allocation Strategy

```python
def allocate(self, seq: Sequence):
    h = -1  # Rolling hash
    cache_miss = False
    for i in range(seq.num_blocks):
        token_ids = seq.block(i)
        h = compute_hash(token_ids, h) if len(token_ids) == block_size else -1
        block_id = self.hash_to_block_id.get(h, -1)
        
        if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
            cache_miss = True  # Once we miss, all subsequent blocks miss
        
        if cache_miss:
            block_id = self.free_block_ids[0]
            block = self._allocate_block(block_id)
        else:
            seq.num_cached_tokens += block_size  # Track how many tokens we skip
            block = self.blocks[block_id]
            block.ref_count += 1
        
        seq.block_table.append(block_id)
```

**Key properties**:
- Hash is **chained**: each block's hash includes previous block's hash
- This ensures prefix matching (can't match middle without matching beginning)
- `ref_count` enables sharing between sequences

### Reuse Mechanism

Blocks with matching content hash can be shared:
- Same system prompt → same prefix blocks
- Multi-turn chat → conversation history blocks reused

```
Sequence A: [Block 0, Block 1, Block 2]
                ↑       ↑       ↑
                │       │       └── unique (user message)
                │       └── shared (ref_count=2)
                └── shared (ref_count=2)
Sequence B: [Block 0, Block 1, Block 5]
```

### Eviction Under Memory Pressure

When `free_block_ids` is empty:
1. **Preemption**: Evict running sequence entirely, requeue it
2. **Priority**: Evict most recently added sequence (scheduler fairness)
3. **Block preservation**: Shared blocks with `ref_count > 0` cannot be evicted

```python
def preempt(self, seq: Sequence):
    seq.status = SequenceStatus.WAITING
    self.block_manager.deallocate(seq)  # Returns blocks to pool
    self.waiting.appendleft(seq)        # Re-queue at front (priority)
```

## Prefix Caching: Deep Mechanics

### Matching Granularity

- **Unit**: Individual blocks (e.g., 256 tokens)
- **Matching**: Token sequence → hash → lookup → verify
- **Requirement**: Must match from the beginning (chained hashes)

### Hash Computation

```python
@classmethod
def compute_hash(cls, token_ids: list[int], prefix: int = -1):
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))  # Include previous block's hash
    h.update(np.array(token_ids).tobytes())
    return h.intdigest()
```

**Why chained hashing?**
- Block 2's hash depends on Block 1's hash
- Cannot match Block 2 without matching Block 1 first
- Guarantees prefix semantics (no middle-of-sequence matching)

### Insert/Lookup/Update Costs

| Operation | Cost | Notes |
|-----------|------|-------|
| **Lookup** | O(1) hash lookup + O(block_size) verification | Very fast |
| **Insert** | O(1) hash insert | Happens during block completion |
| **Update** | O(1) hash update | When block fills up |

### Eviction Policy

From the vLLM design doc:
> "We use an LRU eviction policy, which evicts the KV cache with the least recent access time."  
> — [vLLM APC Design Doc](https://docs.vllm.ai/en/latest/design/automatic_prefix_caching.html)

In practice:
1. Blocks with `ref_count > 0` → cannot evict (in use)
2. Blocks with `ref_count == 0` → candidates for eviction
3. LRU among candidates

## Scheduler Interactions

### Continuous Batching Mechanics

```python
def schedule(self) -> tuple[list[Sequence], bool]:
    # PHASE 1: Prefill scheduling
    scheduled_seqs = []
    num_batched_tokens = 0
    while self.waiting and can_add_more():
        seq = self.waiting[0]
        if can_allocate(seq):
            allocate(seq)  # Prefix cache lookup happens here
            num_batched_tokens += len(seq) - seq.num_cached_tokens  # Only uncached!
            scheduled_seqs.append(seq)
    
    if scheduled_seqs:
        return scheduled_seqs, True  # is_prefill=True
    
    # PHASE 2: Decode scheduling  
    while self.running and can_add_more():
        seq = self.running.popleft()
        if can_append(seq):  # Need space for 1 more token
            may_append(seq)
            scheduled_seqs.append(seq)
        else:
            preempt(victim_seq)  # Make room
    
    return scheduled_seqs, False  # is_prefill=False
```

**Key insight**: Prefill and decode are **separate phases**. vLLM batches them separately because:
- Prefill: Many tokens per sequence, compute-bound
- Decode: One token per sequence, memory-bound

### How Scheduling Affects TTFT vs Throughput

| Strategy | TTFT Impact | Throughput Impact |
|----------|-------------|-------------------|
| **Prefill priority** | Lower TTFT | Lower throughput (starves decode) |
| **Decode priority** | Higher TTFT | Higher throughput (batches more decodes) |
| **Chunked prefill** | Moderate TTFT | Balanced (interleaves prefill/decode) |

### Cache-Aware Batching

**What increases hit rate**:
- Grouping requests with same system prompt
- Processing multi-turn conversations in order
- Batching RAG queries over same document

**What destroys hit rate**:
- Random request ordering
- Prefix diversity exceeds cache capacity
- Eviction rate > insert rate

## Strengths, Weaknesses, Failure Modes

### Strengths ✅

| Strength | Speedup | When |
|----------|---------|------|
| Near-zero memory waste | 2-4x batch size | Always |
| Prefix caching | 50-90% TTFT reduction | Shared prefixes |
| Continuous batching | 2-4x throughput | High concurrency |
| Memory sharing | Linear → sublinear | Parallel sampling, beam search |

### Weaknesses ⚠️

| Weakness | Impact | Mitigation |
|----------|--------|------------|
| Block table indirection | ~5% overhead | Larger blocks, CUDA graphs |
| Hash computation | Microseconds per block | Negligible in practice |
| Eviction churn | Cache thrashing | Larger GPU, better sizing |
| Preemption latency | Spike in TTFT | Adequate memory provisioning |

### Worst-Case Overheads

1. **Zero prefix sharing + small requests**: Block management overhead dominates
2. **Memory pressure → frequent preemption**: Sequences recomputed multiple times
3. **Hash collisions**: Rare but forces re-verification

### Multi-Tenant Pitfalls

| Issue | Symptom | Fix |
|-------|---------|-----|
| **Noisy neighbor** | One user's large context evicts others' cache | Per-user cache quotas |
| **Cache thrash** | Hit rate drops to near-zero | Increase memory, reduce concurrency |
| **Isolation leak** | (Rare) Hash collision + bug | Strict token verification |

### Correctness/Isolation Concerns

- **LoRA adapters**: Different adapters = different KV values for same tokens. Must namespace cache by adapter ID.
- **Per-user prompts**: Privacy concern if cache shared across users. Disable sharing or hash user ID into key.
- **Temperature/sampling**: KV cache is deterministic (pre-sampling). Safe to share.

## Common Failure Modes + Fixes

| Symptom | Likely Cause | Diagnostic | Fix |
|---------|-------------|------------|-----|
| **TTFT spikes randomly** | Preemption events | Check eviction rate metrics | Increase GPU memory or reduce max_num_seqs |
| **Low throughput despite high concurrency** | Memory thrashing | GPU memory utilization >95% | Lower gpu_memory_utilization, add more GPUs |
| **Cache hit rate near 0%** | Prefix diversity too high | Log unique prefix count | Standardize system prompts, batch similar requests |
| **OOM errors** | max_model_len too high | Check max sequence in workload | Set max_model_len to realistic value |
| **CUDA graph failures** | Variable batch sizes | Check batch size distribution | Use enforce_eager=True or pad batches |

---

# 4. Practical Playbook

## Checklist to Maximize Performance

### Prompt/Prefix Design Patterns for High Hit Rate

```
✅ DO:
- Use identical system prompts across all requests
- Place variable content at the END of prompts
- Standardize RAG document formatting
- Use consistent few-shot example ordering

❌ DON'T:
- Embed timestamps/request IDs in system prompts
- Randomize few-shot example order
- Include per-request metadata in prefix
- Use different formatting for same content
```

**Example of good prompt structure**:
```
# CACHEABLE PREFIX (identical across requests)
System: You are a helpful assistant. Your knowledge cutoff is 2024-01.
[Standard few-shot examples...]
[Company policy document...]

# VARIABLE SUFFIX (per-request)
User: {user_query}
```

### Request Shaping for Batching

| Knob | Recommendation | Why |
|------|----------------|-----|
| **max_num_seqs** | 256-512 for high throughput | More concurrent sequences = better batching |
| **max_num_batched_tokens** | 16384-32768 | Balances prefill batch size |
| **max_model_len** | Set to actual max, not model max | Reduces memory reservation |

**Length bucketing**:
```python
# Group requests by expected output length
short_queue = []   # < 100 tokens expected
medium_queue = []  # 100-500 tokens
long_queue = []    # > 500 tokens

# Process each queue separately to reduce decode step variance
```

### When to Separate Prefill-Heavy vs Decode-Heavy Traffic

| Traffic Type | Characteristic | Recommendation |
|--------------|----------------|----------------|
| **Prefill-heavy** | Long prompts, short outputs | Optimize for TTFT, use chunked prefill |
| **Decode-heavy** | Short prompts, long outputs | Optimize for throughput, large batches |
| **Mixed** | Variable | Use disaggregated serving (separate prefill/decode workers) |

## Metrics to Instrument

### Core Latency Metrics

```yaml
metrics:
  # Time to First Token - user-perceived responsiveness
  ttft_p50: histogram
  ttft_p95: histogram
  ttft_p99: histogram
  
  # Tokens per second - throughput
  output_tokens_per_second: gauge
  
  # End-to-end latency
  request_latency_p50: histogram
  request_latency_p95: histogram
  request_latency_p99: histogram
  
  # Inter-token latency (smoothness)
  inter_token_latency_p50: histogram
  inter_token_latency_p99: histogram
```

### GPU & Memory Metrics

```yaml
metrics:
  # Memory utilization
  gpu_memory_used_bytes: gauge
  gpu_memory_total_bytes: gauge
  kv_cache_blocks_used: gauge
  kv_cache_blocks_total: gauge
  
  # Block manager health
  block_utilization_percent: gauge  # used / total
  eviction_rate_per_second: counter
  preemption_count: counter
```

### Cache-Specific Metrics

```yaml
metrics:
  # Prefix cache effectiveness
  prefix_cache_hit_rate: gauge      # hits / (hits + misses)
  prefix_cache_tokens_saved: counter  # tokens not recomputed
  prefix_cache_blocks_reused: counter
  
  # Churn indicators
  cache_insert_rate: counter
  cache_eviction_rate: counter
  # If eviction >> insert → thrashing!
```

## Benchmarking Plan

### Microbenchmark 1: Prefill-Only

**Goal**: Measure peak prefill throughput

```bash
# Generate prompts of fixed length, ignore output
python bench.py \
  --prompt-length 2048 \
  --max-tokens 1 \
  --num-requests 1000 \
  --measure prefill_throughput
```

**Expected metrics**: Tokens/sec, GPU utilization, memory bandwidth

### Microbenchmark 2: Decode-Only

**Goal**: Measure decode throughput at various batch sizes

```bash
# Very short prompts, long outputs
python bench.py \
  --prompt-length 10 \
  --max-tokens 2048 \
  --num-requests 100 \
  --batch-sizes 1,8,32,128,256 \
  --measure decode_throughput
```

**Expected curve**: Throughput should scale ~linearly with batch size until memory-bound

### Microbenchmark 3: Mixed Workload

**Goal**: Simulate realistic traffic with both phases

```bash
python bench.py \
  --prompt-length-distribution "uniform:100:2048" \
  --max-tokens-distribution "uniform:100:1024" \
  --num-requests 500 \
  --arrival-rate poisson:10 \
  --measure e2e_latency,throughput
```

### Realistic Workload 1: Multi-Turn Chat

```python
# Simulate conversation with history accumulation
conversations = [
    {"system": SHARED_SYSTEM_PROMPT, "turns": 5},
    {"system": SHARED_SYSTEM_PROMPT, "turns": 8},
    # ... 100 conversations
]

# Measure:
# - Cache hit rate (should be HIGH for system prompt)
# - TTFT improvement over turns (later turns faster due to history caching)
```

### Realistic Workload 2: Agent/Tool Loops

```python
# Agent with shared context, multiple tool calls
agent_sessions = []
for _ in range(50):
    session = {
        "system_prompt": SHARED_AGENT_PROMPT,  # Cached
        "tool_definitions": SHARED_TOOL_DEFS,   # Cached
        "turns": random.randint(10, 50),
    }
    agent_sessions.append(session)

# Measure:
# - Cache hit rate on tool definitions
# - Total tokens saved
# - TTFT vs non-cached baseline
```

## Tuning Knobs (vLLM Flags)

### Core Performance Flags

```bash
# Start vLLM server with tuned settings
python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 32768 \
    --max-model-len 8192 \
    --enable-prefix-caching \
    --disable-log-requests
```

| Flag | Default | Tuning Guidance |
|------|---------|-----------------|
| `--gpu-memory-utilization` | 0.9 | Lower if OOM; higher if stable |
| `--max-num-seqs` | 256 | Increase for throughput; decrease for latency |
| `--max-num-batched-tokens` | 32768 | Higher = better batching, more memory |
| `--max-model-len` | Model max | Set to actual workload max |
| `--enable-prefix-caching` | Off | Enable for shared prefixes |
| `--block-size` | 16 | Larger = less overhead, coarser caching |
| `--enforce-eager` | False | True for debugging/variable shapes |
| `--enable-chunked-prefill` | False | True for mixed prefill/decode |

### Advanced Flags

```bash
# For speculative decoding (if supported)
--speculative-model $DRAFT_MODEL \
--num-speculative-tokens 5

# For disaggregated serving
--enable-disaggregated-prefill

# For quantization
--quantization awq  # or gptq, fp8
```

---

# 5. Minimal Optimized Starter Snippets

## Running vLLM Server (Optimized Defaults)

```bash
#!/bin/bash
# start_vllm_optimized.sh

MODEL_PATH="/path/to/model"
TP_SIZE=4  # Tensor parallel across 4 GPUs

python -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --tensor-parallel-size $TP_SIZE \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 256 \
    --max-num-batched-tokens 32768 \
    --max-model-len 8192 \
    --enable-prefix-caching \
    --block-size 16 \
    --disable-log-requests \
    --host 0.0.0.0 \
    --port 8000
```

## Client Request Flow (Prefix Caching Benefit)

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="dummy"
)

# Shared system prompt - will be cached after first request
SYSTEM_PROMPT = """You are an expert assistant for Acme Corp.
Our products include: [... 2000 tokens of product catalog ...]
Our policies are: [... 1000 tokens of policy text ...]
Always be helpful and accurate."""

# First request - prefill computes full system prompt
response1 = client.chat.completions.create(
    model="your-model",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},  # <- Cached after this
        {"role": "user", "content": "What is your return policy?"}
    ]
)
# TTFT: ~500ms (full prefill)

# Second request - system prompt is cached!
response2 = client.chat.completions.create(
    model="your-model",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},  # <- Cache HIT
        {"role": "user", "content": "How much does Product X cost?"}
    ]
)
# TTFT: ~50ms (only user query processed, system prompt reused)

# Multi-turn conversation - even more caching
response3 = client.chat.completions.create(
    model="your-model",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},      # <- Cache HIT
        {"role": "user", "content": "What is Product X?"},  # <- Cache HIT (if sent before)
        {"role": "assistant", "content": response2.choices[0].message.content},  # <- Cache HIT
        {"role": "user", "content": "Can I get a discount?"}  # <- Only this computed
    ]
)
```

## Pseudo-Code: Where Key Operations Happen

```python
# ============================================
# SCHEDULER: schedule() - scheduling decisions
# ============================================
def schedule():
    """
    WHERE: Scheduler.schedule()
    WHEN: Every inference step
    WHAT: Decides which sequences to run in next batch
    """
    scheduled = []
    
    # Phase 1: Try to schedule waiting prefills
    for seq in waiting_queue:
        if can_allocate_memory(seq):
            blocks = block_manager.allocate(seq)  # ← Cache lookup here!
            scheduled.append(seq)
    
    if scheduled:
        return scheduled, is_prefill=True
    
    # Phase 2: Schedule running decodes
    for seq in running_queue:
        if can_extend(seq):
            block_manager.maybe_extend(seq)  # ← Allocate block if needed
            scheduled.append(seq)
        else:
            preempt(seq)  # ← Memory pressure: evict
    
    return scheduled, is_prefill=False


# ============================================
# BLOCK MANAGER: allocate() - cache lookup + allocation
# ============================================
def allocate(seq):
    """
    WHERE: BlockManager.allocate()
    WHEN: New sequence enters prefill
    WHAT: Finds cached blocks or allocates new ones
    """
    prefix_hash = -1
    for block_idx in range(seq.num_blocks):
        tokens = seq.tokens_in_block(block_idx)
        
        # Compute hash chained with previous block
        block_hash = xxhash(tokens, prefix=prefix_hash)
        
        # === CACHE LOOKUP ===
        cached_block = hash_to_block.get(block_hash)
        
        if cached_block and cached_block.tokens == tokens:
            # CACHE HIT: Reuse existing block
            seq.block_table.append(cached_block.id)
            cached_block.ref_count += 1
            seq.cached_tokens += block_size
        else:
            # CACHE MISS: Allocate new block
            new_block = free_blocks.pop()
            seq.block_table.append(new_block.id)
            hash_to_block[block_hash] = new_block
        
        prefix_hash = block_hash


# ============================================
# MODEL RUNNER: prepare_prefill() - KV cache setup
# ============================================
def prepare_prefill(sequences):
    """
    WHERE: ModelRunner.prepare_prefill()
    WHEN: Before running prefill forward pass
    WHAT: Prepares inputs, accounting for cached tokens
    """
    input_ids = []
    positions = []
    slot_mapping = []
    
    for seq in sequences:
        # Skip cached tokens - their KV already exists!
        start = seq.num_cached_tokens
        
        input_ids.extend(seq.tokens[start:])
        positions.extend(range(start, len(seq)))
        
        # Map each new token to its KV cache slot
        for block_idx in range(seq.num_cached_blocks, seq.num_blocks):
            block_id = seq.block_table[block_idx]
            for offset in range(block_size):
                slot_mapping.append(block_id * block_size + offset)
    
    return input_ids, positions, slot_mapping


# ============================================
# ATTENTION: forward() - KV cache read/write
# ============================================
def attention_forward(q, k, v, context):
    """
    WHERE: Attention.forward()
    WHEN: Every forward pass
    WHAT: Stores new KV, reads from cache for attention
    """
    # === WRITE new K,V to cache ===
    # slot_mapping tells us exactly where to store
    store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
    
    if context.is_prefill:
        if context.has_cached_prefix:
            # Attention reads from block-based cache
            # (includes both cached and just-written blocks)
            output = flash_attn_varlen(q, k_cache, v_cache, 
                                       block_table=context.block_tables)
        else:
            # Standard contiguous attention
            output = flash_attn_varlen(q, k, v)
    else:
        # Decode: always reads from paged cache
        output = flash_attn_with_kvcache(q, k_cache, v_cache,
                                         block_table=context.block_tables)
    
    return output
```

---

# 6. What I Would Do Next Week

## Onboarding Engineer: First Week Plan

### Day 1-2: Environment + Mental Model

```markdown
□ Clone vLLM repo and run basic inference example
□ Read this guide's Section 1 (CEO) and Section 2 (Intern)
□ Draw your own version of the ASCII diagrams from memory
□ Run nano-vllm example.py to see minimal implementation
```

### Day 3: Understand the Code

```markdown
□ Read vLLM source: vllm/core/block_manager.py
□ Read vLLM source: vllm/core/scheduler.py
□ Read nano-vllm: engine/block_manager.py (cleaner, ~100 lines)
□ Add print statements to trace a request through the system
```

### Day 4: Benchmarking

```markdown
□ Set up prometheus/grafana for vLLM metrics
□ Run the 3 microbenchmarks from Section 4
□ Create baseline performance numbers for your hardware
□ Identify the bottleneck (memory bandwidth? compute? block overhead?)
```

### Day 5: Experiment

```markdown
□ A/B test prefix caching ON vs OFF with your workload
□ Measure cache hit rate with different prompt structures
□ Try different max_num_seqs values, measure throughput curve
□ Document findings for team
```

## Key Questions to Answer by End of Week

1. **What is my workload's prefill:decode ratio?**
   - Determines whether to optimize for TTFT or throughput

2. **What is my prefix sharing opportunity?**
   - Determines value of prefix caching

3. **What is my memory pressure situation?**
   - Determines whether to increase batch size or add GPUs

4. **What is my p99 latency sensitivity?**
   - Determines whether to prioritize tail latency over throughput

## Recommended Reading Order

1. ✅ [vLLM Paper](https://arxiv.org/abs/2309.06180) - Sections 1, 2, 3 (core ideas)
2. ✅ [vLLM APC Design Doc](https://docs.vllm.ai/en/latest/design/automatic_prefix_caching.html) - Full document
3. 📖 [vLLM Performance Tips](https://docs.vllm.ai/en/latest/serving/performance.html) - Production guidance
4. 📖 nano-vllm codebase (this repo) - Clean reference implementation

---

## Summary: Key Takeaways

| Concept | One-Sentence Summary |
|---------|---------------------|
| **PagedAttention** | Eliminates memory fragmentation by treating KV cache like virtual memory with fixed-size blocks |
| **Block Manager** | Allocates, tracks, and evicts KV cache blocks using reference counting and hash-based lookup |
| **Prefix Caching** | Reuses KV cache for shared prompt prefixes using content hashing and radix-tree-like matching |
| **Continuous Batching** | Dynamically adds/removes requests from batches each step for maximum GPU utilization |
| **Trade-off** | Works best with high concurrency and shared prefixes; overhead exists for small/unique requests |

---

## Citations

1. **vLLM Paper**: Kwon, W., et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023. https://arxiv.org/abs/2309.06180

2. **vLLM Automatic Prefix Caching Design Doc**: https://docs.vllm.ai/en/latest/design/automatic_prefix_caching.html

3. **vLLM GitHub Repository**: https://github.com/vllm-project/vllm

4. **vLLM Documentation**: https://docs.vllm.ai/

---

*Document generated for vLLM performance optimization onboarding. Last updated: December 2024.*
