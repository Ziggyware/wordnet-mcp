# WordNetMcp / DolmaMcp

A single-process, single-user [MCP](https://modelcontextprotocol.io) server that fuses Princeton WordNet's relational lexicon with a 300-dimensional Dolma word-embedding space, exposed to LLM clients over stdio via the official `ModelContextProtocol` .NET SDK. Two lexical substrates, one process, four MCP primitive types — Tools, Resources, Prompts, and Completions.

---

## Table of contents

1. [What this is](#1-what-this-is)
2. [Architecture](#2-architecture)
3. [MCP surface](#3-mcp-surface)
4. [Startup sequence](#4-startup-sequence)
5. [The embedding core — `LatentVector`](#5-the-embedding-core--latentvector)
6. [`DolmaSortedIndex` — on-disk vector store](#6-dolmasortedindex--on-disk-vector-store)
7. [`SemanticEngine.SemanticExpandText` — the flagship pipeline](#7-semanticenginesemanticexpandtext--the-flagship-pipeline)
8. [Concurrency model](#8-concurrency-model)
9. [Build and run](#9-build-and-run)
10. [Configuration](#10-configuration)
11. [Example tool calls](#11-example-tool-calls)
12. [Known limitations](#12-known-limitations)
13. [Extending this project](#13-extending-this-project)

---

## 1. What this is

Two independent knowledge sources are fused at the `SemanticEngine` layer:

- **WordNet** (`WordNet/WordNet.cs`) — a symbolic graph: synsets, pointers (hypernym, hyponym, meronym, antonym, derivational, …), glosses, and tag counts. Loaded once at startup from the classic Princeton `dict/` flat files (`index.noun`, `data.noun`, `*.exc`, `cntlist.rev`).
- **Dolma embeddings** (`Dolma/DolmaSortedIndex.cs` + `Dolma/LatentVector.cs`) — a geometric space: a sorted, memory-mapped, binary-searched on-disk token→vector map, read into 64-byte-aligned unmanaged `double[300]` buffers with hand-written AVX2/FMA kernels for the full range of vector operations (dot product, cosine similarity, geodesics, Laplacian diffusion, complex phase rotation, Kendall-tau correlation, Jensen–Shannon divergence, and more).

`SemanticEngine` (`SemanticEngine/SemanticEngine.cs`) is the seam between the two: it performs part-of-speech guessing, lemma resolution, rarity scoring, and expansion-token selection, and orchestrates `ExpansionConfig`-driven text rewriting (`SemanticExpandText`) that walks a sentence, selects a token via a weighted score (direction alignment, information density, rarity), and splices in lexical/semantic neighbors under one of five placement strategies (inline, prepend, parenthetical, comma-separated, em-dash).

The server targets a single interactive user (e.g. an LLM client such as LM Studio) rather than concurrent multi-tenant traffic — see [§8](#8-concurrency-model).

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  MCP client (LM Studio, Claude Desktop, etc.) — stdio transport  │
└───────────────────────────────┬───────────────────────────────────┘
                                 │ JSON-RPC 2.0 / stdio
┌────────────────────────────────▼───────────────────────────────────┐
│  ModelContextProtocol SDK host  (Program.cs → Host.CreateApp...)   │
│    • DolmaTools       (Tools)                                      │
│    • DolmaResources   (Resources)                                  │
│    • DolmaPrompts     (Prompts)                                    │
│    • McpCompletion    (Completions)                                │
└───────────┬─────────────────────────────────────┬─────────────────┘
            │                                     │
┌───────────▼───────────┐          ┌──────────────▼───────────────┐
│  WordNet (dict/*)      │          │  DolmaSortedIndex             │
│  symbolic graph:       │          │  mmap'd, sorted token→vector  │
│  synsets, pointers,    │◄────────►│  binary search + LatentVector │
│  glosses, tag counts   │ Semantic │  AVX2/FMA SIMD kernels        │
└────────────────────────┘  Engine  └────────────────────────────────┘
                          (fuses both)
```

Everything funnels through `EngineGate.Lock`, a single global mutex — see [§8](#8-concurrency-model) for why.

---

## 3. MCP surface

```
Tools        DolmaTools.cs        computation with arguments   → { ok, data | error }
Resources    DolmaResources.cs    addressable read-only data     dolma://, wordnet://
Prompts      DolmaPrompts.cs      server-run workflows handed to the client model
Completions  McpCompletion.cs     lemma-catalog autocomplete for tool/prompt arguments
```

This is the live surface, wired in `Program.cs` via `.WithTools<DolmaTools>().WithResources<DolmaResources>().WithPrompts<DolmaPrompts>().WithCompleteHandler(...)`.

### 3.1 Tools

| Tool | Cost class | Notes |
|---|---|---|
| `semantic_search` | O(index size) | requires `IndexState.Ready` |
| `similarity` | O(1) | pure cosine similarity, no index needed |
| `embed` | O(1) | returns the raw 300-dim Dolma vector — heavy payload |
| `semantic_analogy` | O(index size) | `a : b :: c : ?`, filters the three input ids from results |
| `lemma_lookup` | O(WordNet) | all four parts of speech, unconditionally |
| `wordnet_find` | O(pointer fanout) | `sense` parameter pins one sense by frequency rank |
| `wordnet_relations` | O(pointer fanout) | curated relation surface, deduplicated against near-echoes of the input |
| `semantic_wordnet_search` | **O(all lemmas × all senses)** | full re-embed of every synset on every call — see [§7](#7-semanticenginesemanticexpandtext--the-flagship-pipeline) |
| `semantic_expand_text` | O(tokens × neighbors) | the flagship — obscure-vocabulary rewriting |
| `index_document` | O(1), in-memory only | lost on restart; duplicate ids are rejected |
| `index_status` | O(1) | also exposed as the `dolma://index/status` resource |

Every tool response is a uniform envelope: `{ ok: true, data }` or `{ ok: false, error: { code, message } }`.

### 3.2 Resources

Resources are template-addressed (`wordnet://synset/{pos}/{lemma}/{sense}`), so a client can list and browse the lexicon without a tool round-trip. Synsets are documents, not RPC results — they're cacheable by URI on the client side.

| URI template | Description |
|---|---|
| `dolma://index/status` | current embedding index size and model metadata |
| `wordnet://lemma/{lemma}` | all synsets for a lemma across every part of speech |
| `wordnet://synset/{pos}/{lemma}/{sense}` | a single synset with resolved pointer relations |
| `wordnet://grep/{pattern}` | lemmas matching a star pattern (`*lith*`), capped at 200 |

### 3.3 Prompts

Prompts pre-run the expensive engine work server-side and hand the client model a *framed task* instead of raw data — one prompt invocation replaces a multi-step tool conversation.

| Prompt | Purpose |
|---|---|
| `obscure_rewrite` | expand text toward rare/obscure vocabulary in a chosen semantic direction, then ask the model to smooth the raw expansion into fluent prose |
| `lemma_dossier` | assemble a lemma's full lexical neighborhood and ask the model to write a usage dossier |
| `analogy_probe` | run `a : b :: c : ?` server-side and ask the model to classify each candidate as a genuine analogy, a near-synonym echo, or an embedding-space artifact — a judgment the raw `semantic_analogy` tool cannot make on its own, since it has no model in the loop |

### 3.4 Completions

`McpCompletion.Complete` backs argument autocomplete for `lemma`/`a`/`b`/`c`/`query` parameters against the full sorted WordNet lemma catalog, and for enum-typed parameters (`pos`, `pointer`, `direction`, `intensity`, `rarity`, `relation`, `morphology`, `drift`, `embedding_space`, `placement`, `token_selection`) against their declared enum names.

---

## 4. Startup sequence

```
Program.Main
 ├─ Directory.SetCurrentDirectory(AppSettings["StartupPath"])
 ├─ new DolmaSortedIndex(txtPath, indexPath)     # sync, blocking: loads valid .bin cache or rebuilds
 ├─ new SemanticEngine(new WordNet(dictPath), dolma, new EmbeddingIndex())
 ├─ lemmaCatalog = WordNet.GetAllLemmas() sorted  # backs completions
 ├─ Task.Run(...)  ⇐ BACKGROUND, fire-and-forget
 │     foreach lemma in WordNet.GetAllLemmas():
 │         lock(EngineGate.Lock): engine.Index.Add(lemma, EmbedText(lemma), …)
 │     IndexState.Ready = true
 └─ builder.Build().RunAsync()                    # MCP handshake answers immediately
```

The MCP `initialize` handshake returns **before** the embedding index is populated. This is deliberate: LM Studio's spawn-and-wait client blocks on the handshake, so a synchronous full-vocabulary embed at startup would look like a hang. The tradeoff: every tool that touches `Index` (`semantic_search`, `semantic_analogy`, `semantic_expand_text`, `index_document`) checks `IndexState.Ready` and returns a `NOT_READY` envelope until the background loop finishes. WordNet-only tools (`lemma_lookup`, `wordnet_relations`, resource-based `grep`) work immediately, because WordNet is loaded synchronously before the handshake.

**Cache invalidation:** `DolmaSortedIndex` stamps the source `.txt` corpus's length and UTC last-write time into the `.bin` index header at build time. On startup it compares those against the current source file and only trusts the cache if both match; otherwise it transparently rebuilds. This means swapping in a new embedding corpus is safe — you don't need to manually delete `dolma_sorted_index.bin` / `dolma_vectors.bin` first.

---

## 5. The embedding core — `LatentVector`

`LatentVector` is a `readonly record struct` wrapping a raw `double*` from `NativeMemory.AlignedAlloc(2400, 64)` — 300 doubles, 64-byte aligned, so every load in the codebase can use `Avx.LoadAlignedVector256` (VMOVAPD) rather than the unaligned variant. It is `IDisposable` with no finalizer: if a `using` is forgotten, that 2400-byte block is not reclaimed until process exit. Static singletons (`Zero`, `One`, `PI`, `PIo2`, `PIo4`, `TwoPI`, `FourPI`) allocate once at type-init and are process-lifetime; they are never disposed by convention, but nothing prevents a caller from mistakenly disposing one.

A static type-initializer verifies AVX2, FMA3, and SSE2 support before the first `LatentVector` is ever constructed, so unsupported hardware fails immediately with a clear `PlatformNotSupportedException` rather than a confusing deep-stack crash on the first embed call — this engine has no scalar fallback path and is not intended to run on hardware lacking these instruction sets.

### The 288 + 12 split

Every hot loop over the 300-dimensional vector is unrolled as:

```
for (i = 0; i < 288; i += 16)   // 18 iterations × 4 interleaved Vector256<double> = 16 doubles/iter
    acc0 += a[i:i+4]    * b[i:i+4]
    acc1 += a[i+4:i+8]  * b[i+4:i+8]
    acc2 += a[i+8:i+12] * b[i+8:i+12]
    acc3 += a[i+12:i+16]* b[i+12:i+16]
// remainder: exactly 12 elements left (300 - 288), which is exactly 3 more Vector256<double> registers
r0 = a[288:292] * b[288:292] + acc_total
r1 = a[292:296] * b[292:296]
r2 = a[296:300] * b[296:300]
```

288 is the largest multiple of 16 below 300, and the remainder (12) happens to be exactly three more `Vector256<double>` lanes — so there is no scalar tail loop anywhere in `LatentVector`. The dimension constant (`LatentDim.Dolma = 300`) is the single source of truth: `LatentVector.Dimensions` and `LatentVectorComplex.Dimensions` both derive from it rather than hardcoding `300` independently. Changing the embedding dimensionality still requires re-deriving the `288`/`12` unroll split by hand, since that split is only valid for 300.

### Operation catalogue

`LatentVector` and `LatentVectorComplex` implement, all AVX2/FMA-accelerated:

- **Core algebra:** add, subtract, scale, Hadamard multiply/divide, dot product, normalization, analogy vector (`b - a + c`)
- **Distance metrics:** Euclidean, Manhattan, Chebyshev, Minkowski, Hamming, Jaccard
- **Central tendency / dispersion:** mean, median, geometric mean, harmonic mean, variance, standard deviation, min, max
- **Correlation:** Pearson, Spearman, Kendall-tau
- **Information theory:** Kullback–Leibler divergence, Jensen–Shannon divergence
- **Differential-geometric operators:** semantic flow (directional derivative via finite differences), Laplacian diffusion, geodesic interpolation, parallel transport, curvature estimation, projection/residual onto a basis
- **Complex-space operations** (`LatentVectorComplex`): add, subtract, scale, Hadamard multiply, conjugate, magnitude, normalize, Hermitian product, `exp`, phase promotion, and broadcast-style Euler/quaternion rotation applied across all 300 dimensions

---

## 6. `DolmaSortedIndex` — on-disk vector store

Build path (cold start, no valid `.bin` cache present):

1. Memory-map the source `.txt` corpus (`word d0 d1 … d299\n` per line).
2. Read the first line's field count minus one to determine `Dim`.
3. `BuildLineOffsetsSimd` chunks the file into 64 KB blocks and, within each block, performs a `Vector256<byte>` compare-against-`\n` + `MoveMask` + `TrailingZeroCount` scan (`Avx2FindNewline`) to find every newline without ever calling `string.Split` or regex on gigabyte-scale text. `Avx2FindNewline` falls back to a scalar byte scan when `Avx2.IsSupported` is false.
4. Token/line-index pairs are extracted, then sorted by token (`string.CompareOrdinal`) — this is what makes the runtime `_tokens.BinarySearch(key)` valid. The sort key is the token; the vector data stays in original file order via a parallel `_vectorIndex[]` array mapping sorted position → original line index.
5. `ParseVectorUtf8ToDoubles` parses the space-separated ASCII floats directly from the memory-mapped UTF-8 bytes into a `double*` slab with no intermediate `string[]` allocation, writing the binary vector slab (`dolma_vectors.bin`) via a `Parallel.For` over line offsets.
6. The token index — including the source file's length and last-write timestamp for cache validation — is written to `dolma_sorted_index.bin`.

Runtime read path: `ReadVector(index)` reads through `MemoryMappedViewAccessor.ReadArray`, which is bounds-checked and safe but not itself SIMD-aligned; each `EmbedToken` call pays a managed-array read plus a `LatentVector` copy-construction into an aligned unmanaged buffer. `_cache` memoizes token → vector-line-index (not the vector itself), so repeated lookups of the same token skip the binary search but still pay the mmap read and copy.

---

## 7. `SemanticEngine.SemanticExpandText` — the flagship pipeline

```
text → SplitWords → for ~half the tokens (skip stopwords, below MinTokenLength):
    idx = SelectBestToken(candidates)          # weighted: alignment 40% + info-density 30% + rarity 30%, POS-gated
    neighbors = ExpandToken(tokens[idx], cfg)  # lexical (WordNet relations) ∪ semantic (embedding-space kNN)
                                                 # scored: coherence 50% + direction-alignment 30% + rarity 10% + diversity 10%
    tokens[idx] = ApplySyntacticPlacement(...)  # hoists adjectives before a noun / adverbs before a verb or
                                                 # adjective, then places any remaining neighbors per cfg.Placement
                                                 # (Inline / Prepend / Parenthetical / CommaSeparated / MultiPhrase)
```

`ApplySyntacticPlacement` is the single placement decision for each expanded token: modifiers whose part of speech agrees with the target token's role are hoisted directly in front of it (adjectives before a noun, adverbs before a verb or adjective), and any remaining neighbors are placed using the configured `ExpansionPlacement` strategy — the two compose rather than one silently overwriting the other.

**Direction vector cost:** `SelectBestToken` calls `GetDirectionVector(cfg)` once per candidate-selection round, and `ExpandToken` calls it again independently per token. `GetDirectionVector` embeds a steering sentence (e.g. `"technical scientific engineering specification algorithmic"` for `SemanticDirection.Technical`) and applies drift/embedding-space transforms on top. This is not cached across the two call sites within a single `SemanticExpandText` invocation — a caller optimizing for latency on long inputs should be aware the direction vector is recomputed proportionally to token count.

**`semantic_wordnet_search` cost:** this tool performs a full nested scan — every synset of every lemma in the entire dictionary is re-embedded on every call, with no caching and no early termination. On a ~150k-lemma WordNet this is the single most expensive tool in the surface; `policies/mcp.yaml` rate-limits it to `10/minute` for exactly this reason, versus `60/minute` for `semantic_expand_text`.

---

## 8. Concurrency model

```csharp
internal static class EngineGate { public static readonly object Lock = new(); }
```

One lock guards all engine access from every tool, resource, and prompt handler. `SemanticEngine`'s internal caches (`_glossCache`, `_frequencyCache`, `_posCache`, `_recentStems`) are not independently thread-safe — they're read unlocked and written under the caller's lock — so `EngineGate` is a coarse global mutex compensating for fine-grained caches that were never made concurrent. This is a deliberate tradeoff for a local, single-user lexical server: correctness over throughput. Every concurrent MCP client request serializes completely; there is no read/write lock or per-cache lock.

`_recentStems` (a bounded `Queue<string>`, capacity 64) is diversity memory that persists across calls within the same server process for the lifetime of the `SemanticEngine` instance — two unrelated `semantic_expand_text` invocations from the same session can suppress each other's candidate words if they share a stem, since there is no per-request isolation.

---

## 9. Build and run

Requirements: .NET 10 SDK and an x64 CPU with AVX2 + FMA3 + SSE2. The project targets `net10.0`/`AnyCPU`, so `dotnet build`/`dotnet run` work unmodified on Windows, Linux, and macOS — but the AVX2/FMA3/SSE2 requirement is a *runtime* constraint enforced by `LatentVector`'s static type-initializer (see [§5](#5-the-embedding-core--latentvector)), not a build-time one. There is no scalar fallback: on ARM64 (Apple Silicon, ARM servers) or any x64 CPU lacking these instruction sets, the process builds and starts fine but throws `PlatformNotSupportedException` the moment the first `LatentVector` is allocated.

```bash
# restore & build
dotnet build WordNetMcp.csproj -c Release

# run directly, using the paths configured in app.config / passed as args
dotnet run --project WordNetMcp.csproj -- <path-to-dict> <path-to-corpus.txt> <path-to-index.bin>
```

Command-line arguments are matched by file extension/suffix rather than position:

| Argument | Matched by | Default (relative to `StartupPath`) |
|---|---|---|
| WordNet dictionary directory | ends with `dict` | `dict` |
| Dolma embedding corpus | ends with `.txt` | `dolma_300_2024_1.2M.100_combined.txt` |
| Sorted vector index cache | ends with `.bin` | `dolma_sorted_index.bin` |

Point an MCP-capable client (LM Studio, Claude Desktop, etc.) at the built executable over stdio.

---

## 10. Configuration

`app.config` sets the working directory via `StartupPath`:

```xml
<configuration>
  <appSettings>
    <add key="StartupPath" value="c:\dev\mcp\"/>
  </appSettings>
</configuration>
```

This is a hardcoded, machine-specific absolute path, applied unconditionally via `Directory.SetCurrentDirectory` before command-line arguments are even parsed. Edit `app.config` (or provide a fully-qualified `dict`/`.txt`/`.bin` path as an argument) before deploying to a different machine. Note this path is Windows-shaped (backslashes, drive letter) even though the project itself now targets `net10.0`/`AnyCPU` rather than a Windows-specific TFM — on Linux or macOS, `StartupPath` must be replaced with a POSIX path before the server will start. The `.gitignore` covers `bin/`, `obj/`, and `.vs/` only — the multi-gigabyte Dolma corpus, the derived `.bin` index/vector files, and the WordNet `dict/` tree are not excluded and should be added to source-control ignore rules or handled via external asset management before committing.

`policies/mcp.yaml` defines optional rate-limit governance (`10/minute` on `semantic_wordnet_search`, `60/minute` on `semantic_expand_text`) but is only loaded when the process is started with a `--governed` flag; it is inert by default. Its schema is marked `UNVERIFIED` in its own header and should be validated on first governed run.

---

## 11. Example tool calls

```jsonc
// lemma_lookup — WordNet only, works before IndexState.Ready
{"name": "lemma_lookup", "arguments": {"lemma": "bank"}}

// wordnet_relations — curated, deduplicated
{"name": "wordnet_relations", "arguments": {"lemma": "dog", "relation": "hypernyms", "pos": "Noun"}}

// semantic_analogy — king : queen :: man : ?
{"name": "semantic_analogy", "arguments": {"a": "king", "b": "queen", "c": "man", "top_k": 5}}

// semantic_expand_text — the obscure-rewrite engine
{"name": "semantic_expand_text", "arguments": {
  "text": "the machine learns from data",
  "direction": "Mystical",
  "rarity": "Obscure",
  "relation": "AllRelations",
  "placement": "Parenthetical"
}}
```

Resource addressing (no tool round-trip required):

```
wordnet://lemma/bank
wordnet://synset/Noun/bank/0
wordnet://grep/*lith*
dolma://index/status
```

---

## 12. Known limitations

- **No scalar fallback.** `LatentVector` requires AVX2 + FMA3 + SSE2 and fails fast at type-init if unavailable; there is no degraded-but-functional path for older or non-x86 hardware. The `.csproj` targets `net10.0`/`AnyCPU`, so this is enforced at runtime rather than blocked at build time — a build for ARM64 or a non-AVX2 x64 CPU will compile and start, then throw `PlatformNotSupportedException` on the first embedding call.
- **No multi-tenant concurrency.** `EngineGate.Lock` serializes all engine access; this server is designed for one interactive client, not concurrent high-throughput use.
- **`semantic_wordnet_search` is O(all lemmas × all senses) per call.** Keep `top_k` small; prefer `semantic_search` when synset structure isn't required.
- **Diversity memory (`_recentStems`) is process-global, not per-request.** Back-to-back unrelated expansions can suppress each other's candidates.
- **Dimension changes require coordinated edits.** `LatentDim.Dolma` is the single declared constant, but the `288`/`12` SIMD unroll split throughout `LatentVector`/`LatentVectorComplex` is only valid for 300 dimensions and must be re-derived by hand for any other value.
- **The default configuration is Windows-shaped despite the cross-platform TFM.** `app.config`'s `StartupPath` is a hardcoded Windows path (`c:\dev\mcp\`); the project itself no longer targets Windows specifically, but startup will fail on Linux/macOS until that value is replaced.
- **`policies/mcp.yaml` governance is opt-in and unverified.** It only takes effect with an undocumented `--governed` flag and has not been validated against the real policy engine schema.

---

## 13. Extending this project

- Any new AVX2 code path added to `LatentVector` should follow the `Avx2.IsSupported`-guard precedent set by `DolmaSortedIndex.Avx2FindNewline`, or rely on the static type-initializer's upfront hardware check rather than assuming support silently.
- `Dimensions` in `LatentVector`, `LatentVectorComplex`, and `LatentDim.Dolma` are now unified behind `LatentDim.Dolma`; a change in embedding dimensionality still requires re-deriving every `288`/`12` unroll boundary in the SIMD kernels by hand.
- `Mcp/McpServer.cs` and its supporting types (`McpToolRegistry`, `McpTools`, `McpSchemaGenerator`, `McpArgAttribute`) implement a complete, self-consistent, hand-rolled JSON-RPC-over-stdio MCP server that is never instantiated from `Main` — the live server uses the official SDK exclusively via `DolmaTools`/`DolmaResources`/`DolmaPrompts`. `McpToolRegistry`'s argument deserialization is case-insensitive, so the hand-rolled surface is now safe to wire back in if desired, but note it implements a genuinely different tool-name schema than the SDK surface (compare `McpTools.RegisterAll`'s `lookup`/`find`/`grep` against `DolmaResources`' `wordnet_lemma`/`wordnet_synset`/`wordnet_grep`) — they are not drop-in equivalents.
- `EmbeddingIndex.Add`/`.Search` store each vector twice — once as an unmanaged `LatentVector` and once as a managed `double[]` in the result metadata — for the lifetime of the index. A future optimization pass could eliminate the redundant managed copy.
- `GetDirectionVector(cfg)` is recomputed independently by `SelectBestToken` and `ExpandToken` within a single `SemanticExpandText` call; caching it per-invocation would reduce embedding calls proportionally to token count on long inputs.