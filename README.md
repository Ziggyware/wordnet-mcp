\# WordNetMcp / DolmaMcp



A single-process, single-user MCP server fusing Princeton WordNet's relational lexicon with a 300-dimensional Dolma word-embedding space, exposed to LLM clients over stdio via the official `ModelContextProtocol` SDK. Two lexical substrates, one process, four MCP primitive types (Tools / Resources / Prompts / Completions).



\---



\## 1. What this actually is



Two independent knowledge sources are fused at the `SemanticEngine` layer:



\- \*\*WordNet\*\* (`WordNet.cs`) — a symbolic graph: synsets, pointers (hypernym/hyponym/meronym/antonym/derivational/…), glosses, tag counts. Loaded once at startup from the classic Princeton `dict/` flat files (`index.noun`, `data.noun`, `\*.exc`, `cntlist.rev`).

\- \*\*Dolma embeddings\*\* (`DolmaSortedIndex` + `LatentVector`) — a geometric space: a sorted on-disk token→vector map, memory-mapped, binary-searched, read into 64-byte-aligned unmanaged `double\[300]` buffers with hand-written AVX2/FMA kernels for every vector op you'd expect (dot, cosine, geodesic, Laplacian diffusion, complex phase rotation, Kendall-tau, JS-divergence — this file is \*not\* shy about scope).



`SemanticEngine` is the seam: it does POS-guessing, lemma resolution, rarity scoring, expansion-token selection, and orchestrates `ExpansionConfig`-driven text rewriting (`SemanticExpandText`) that walks a sentence, picks a token via a weighted score (direction alignment + info density + rarity), and splices in lexical/semantic neighbors under one of five placement strategies (inline, prepend, parenthetical, comma, em-dash).



\---



\## 2. MCP surface map



```

Tools        DolmaTools.cs        computation w/ args   → { ok, data | error }

Resources    DolmaResources.cs    addressable read-only  dolma://, wordnet://

Prompts      DolmaPrompts.cs      server-run workflows handed to the client model

Completions  McpCompletion.cs     lemma-catalog autocomplete for tool/prompt args

```



This is the \*live\* surface, wired in `Program.cs` via `.WithTools<DolmaTools>().WithResources<DolmaResources>().WithPrompts<DolmaPrompts>().WithCompleteHandler(...)`.



| Tool | Cost class | Notes |

|---|---|---|

| `semantic\_search` | O(index size) | requires `IndexState.Ready` |

| `similarity` | O(1) | pure cosine, no index needed |

| `embed` | O(1) | returns raw 300-dim vector — heavy payload |

| `semantic\_analogy` | O(index size) | `a:b::c:?`, filters out the three input ids from results |

| `lemma\_lookup` | O(WordNet) | all 4 POS categories, unconditionally |

| `wordnet\_find` | O(pointer fanout) | `sense` param lets you pin one sense by frequency rank |

| `wordnet\_relations` | O(pointer fanout) | the \*curated\* relation surface (dedups near-echoes of the input) |

| `semantic\_wordnet\_search` | \*\*O(all lemmas × all senses)\*\* | full re-embed of every synset every call — see §6 |

| `semantic\_expand\_text` | O(tokens × neighbors) | the flagship — obscure-vocabulary rewriting |

| `index\_document` | O(1), in-memory only | lost on restart, duplicate ids rejected |

| `index\_status` | O(1) | also exposed as `dolma://index/status` resource |



Resources are template-addressed (`wordnet://synset/{pos}/{lemma}/{sense}`), which means a client can \*list and browse\* the lexicon without a tool round-trip — the non-obvious payoff is that synsets are documents, not RPC results, so they're cacheable by URI on the client side.



Prompts (`obscure\_rewrite`, `lemma\_dossier`, `analogy\_probe`) pre-run the expensive engine call server-side and hand the model a \*framed task\* instead of raw data — e.g. `analogy\_probe` classifies each embedding-space hit as genuine analogy / near-synonym echo / artifact, which the raw `semantic\_analogy` tool cannot do for itself (it has no model in the loop).



\---



\## 3. Startup sequence — and the race condition baked into it



```

Program.Main

&#x20;├─ Directory.SetCurrentDirectory(AppSettings\["StartupPath"])   # c:\\dev\\mcp\\ — hardcoded, Windows-only

&#x20;├─ new DolmaSortedIndex(txtPath, indexPath)                    # sync, blocking, builds or loads .bin

&#x20;├─ new SemanticEngine(new WordNet(dictPath), dolma, new EmbeddingIndex())

&#x20;├─ lemmaCatalog = WordNet.GetAllLemmas() sorted                # backs completions

&#x20;├─ Task.Run(...)  ⇐ BACKGROUND, fire-and-forget

&#x20;│     foreach lemma in WordNet.GetAllLemmas():

&#x20;│         lock(EngineGate.Lock): engine.Index.Add(lemma, EmbedText(lemma), …)

&#x20;│     IndexState.Ready = true

&#x20;└─ builder.Build().RunAsync()                                   # MCP handshake answers immediately

```



The MCP `initialize` handshake returns \*\*before\*\* the embedding index is populated — this is deliberate (LM Studio's spawn-and-wait client blocks on the handshake, so a synchronous full-vocabulary embed at startup would look like a hang). The tradeoff: every tool that touches `Index` — `semantic\_search`, `semantic\_analogy`, `semantic\_expand\_text`, `index\_document` — checks `IndexState.Ready` and returns a `NOT\_READY` envelope until the background loop finishes. WordNet-only tools (`lookup`, `wordnet\_relations`, `grep`) work immediately because WordNet is loaded synchronously before the handshake.



Non-obvious: \*\*there is no cache invalidation on the `.bin` files.\*\* `DolmaSortedIndex`'s constructor is:



```csharp

if (File.Exists(IndexPath) \&\& File.Exists(VectorPath))

&#x20;   LoadIndex();

else

&#x20;   BuildIndexAndVectors();

```



No hash, no mtime comparison against the source `.txt`. Swap in a new embedding corpus without deleting `dolma\_sorted\_index.bin` / `dolma\_vectors.bin` and the server will silently keep serving the \*old\* vector space forever.



\---



\## 4. `LatentVector` — the SIMD core



A `readonly record struct` wrapping a raw `double\*` from `NativeMemory.AlignedAlloc(2400, 64)` — 300 doubles, 64-byte aligned so every load in the codebase can be `Avx.LoadAlignedVector256` (VMOVAPD) instead of the unaligned variant. `IDisposable`; no finalizer. \*\*If you forget `using`, that 2400-byte block is gone until process exit\*\* — there's no GC tracking of unmanaged memory here at all. Every static singleton (`Zero`, `One`, `PI`, `PIo2`, …) allocates at type-init and is never disposed — acceptable because they're process-lifetime, but it establishes a pattern: nothing stops a caller from calling `.Dispose()` on `LatentVector.Zero` itself and corrupting every subsequent use of that shared instance. Nothing enforces "static singletons are immutable read-only" except convention.



\### The 288 + 12 split



Every hot loop over 300 doubles is unrolled as:



```

for (i = 0; i < 288; i += 16)   // 18 iterations × 4 interleaved Vector256<double> = 16 doubles/iter

&#x20;   acc0 += a\[i:i+4]   \* b\[i:i+4]

&#x20;   acc1 += a\[i+4:i+8] \* b\[i+4:i+8]

&#x20;   acc2 += a\[i+8:i+12]\* b\[i+8:i+12]

&#x20;   acc3 += a\[i+12:i+16]\*b\[i+12:i+16]

// remainder: exactly 12 elements left (300-288), which is exactly 3 more Vector256<double> registers

r0 = a\[288:292]\*b\[288:292] + acc\_total

r1 = a\[292:296]\*b\[292:296]

r2 = a\[296:300]\*b\[296:300]

```



288 is chosen because it's the largest multiple of 16 below 300, and the remainder (12) happens to be \*exactly\* three more `Vector256<double>` lanes — meaning \*\*there is no scalar tail loop anywhere in `LatentVector`\*\*. This only works because the dimension is fixed at 300 and hardcoded; changing `LatentDim.Dolma` would silently misbehave (`Dimensions` is a separate `private const int` inside `LatentVector`, not derived from `LatentDim.Dolma` — the two constants are unlinked and could drift).



\### No CPU feature gate



Contrast `DolmaSortedIndex.Avx2FindNewline`, which checks `Avx2.IsSupported` and falls back to a scalar byte scan — versus every AVX path inside `LatentVector` and `VectorEngineDouble`, which calls `Avx.LoadAlignedVector256` unconditionally. On any CPU without AVX2 (older Xeons, ARM-via-emulation, some cloud SKUs), the \*entire embedding engine\* throws `PlatformNotSupportedException` on the first `EmbedText` call — not a graceful degradation, a hard crash. `VectorEngineFloat.ComputeDotProduct300` is unused elsewhere in the codebase (dead — `LatentVector` is all-double), so the one path that \*did\* get an `IsSupported`-style discipline applied to it (`VectorEngineDouble` has none either, actually — only the newline scanner does) never runs.



\### `IsZero` is broken



```csharp

public bool IsZero => Dimensions == 0 || this.Length() < double.MinValue;

```



`Dimensions` is `private const int Dimensions = 300`, so `Dimensions == 0` is always `false`. `Length()` is `Math.Sqrt(Dot(this))`, which is non-negative by construction, so it can never be less than `double.MinValue` (≈ -1.8×10³⁰⁸). \*\*`IsZero` always evaluates to `false`\*\*, for every vector including an actual zero vector. Nothing in the codebase currently branches on it, so this is dormant rather than actively harmful — but it's a landmine for the next feature that trusts it.



\---



\## 5. `DolmaSortedIndex` — mmap, AVX2 newline scan, parallel parse



Build path (cold start, no `.bin` present):



1\. `MemoryMappedFile` over the source `.txt` (`word d0 d1 … d299\\n` per line).

2\. First line's field count minus one → `Dim`.

3\. `BuildLineOffsetsSimd` — chunks the file into 64 KB blocks, and within each block does a `Vector256<byte>` compare-against-`\\n` + `MoveMask` + `TrailingZeroCount` scan (`Avx2FindNewline`) to find every newline without ever calling `string.Split` or regex on gigabyte-scale text.

4\. Token/line-index pairs are extracted, then \*\*sorted by token\*\* (`string.CompareOrdinal`) — this is what makes `EmbedToken`'s later `\_tokens.BinarySearch(key)` valid. The sort key is the \*token\*, but the \*vector data\* stays in original file order — a separate `\_vectorIndex\[]` parallel array maps sorted-position → original-line-index, so the binary slab (`dolma\_vectors.bin`) is written in original order via a `Parallel.For` over line offsets, decoupled from the sort.

5\. `ParseVectorUtf8ToDoubles` parses the space-separated ASCII floats directly from mmap'd UTF-8 bytes into a `double\*` slab, no intermediate `string\[]` allocation, no `double.Parse` on managed strings except inside `ParseDouble` (which \*does\* materialize a small `stackalloc`-backed string per number — a residual allocation inside an otherwise allocation-free hot path).



Runtime read path: `ReadVector(index)` does `\_accessor.ReadArray(offset, buffer, 0, Dim)` — this is \*\*not\*\* the aligned-pointer path; it goes through `MemoryMappedViewAccessor.ReadArray`, which is bounds-checked and safe but not SIMD-friendly. Every `EmbedToken` call therefore pays a managed-array read + a `LatentVector` copy-construction (which itself is `NativeMemory.Copy` under an aligned alloc) — there's an alignment/perf seam between the on-disk mmap layer and the in-memory SIMD layer that the code never tries to bridge (e.g. no mmap-the-slab-and-cast-to-aligned-pointer trick, which would require guaranteeing OS page alignment matches the 64-byte SIMD alignment — nontrivial, so the seam is arguably the correct call, just worth knowing it's there).



`\_cache` memoizes token → vector-line-index (not the vector itself) — repeated lookups of the same token skip the binary search but still pay the mmap read + copy.



\---



\## 6. `SemanticEngine.SemanticExpandText` — the flagship pipeline



```

text → SplitWords → for \~half the tokens (skip stopwords, min length):

&#x20;   idx = SelectBestToken(candidates)          # weighted: alignment 40% + info-density 30% + rarity 30%, POS-gated

&#x20;   neighbors = ExpandToken(tokens\[idx], cfg)  # lexical (WordNet relations) ∪ semantic (embedding-space kNN)

&#x20;                                                # scored: coherence 50% + direction-alignment 30% + rarity 10% + diversity 10%

&#x20;   tokens\[idx] = ApplySyntacticPlacement(...)  # adjectives-before-noun / adverbs-before-verb heuristic first,

&#x20;                                                # falls through to cfg.Placement (Inline/Prepend/Parenthetical/…)

&#x20;   tokens\[idx] = <placement-formatted string, OVERWRITING the syntactic-placement result above>

```



\*\*Non-obvious control-flow detail\*\*: `ApplySyntacticPlacement` computes a POS-aware placement (adjectives hoisted before the noun, adverbs before the verb) and assigns it to `tokens\[idx]` — then the very next statement recomputes `expansion` and reassigns `tokens\[idx]` again via the `cfg.Placement` switch, \*\*unconditionally discarding the syntactic placement\*\*. The syntactic-placement call executes, costs a `GuessPos` + neighbor POS-filter pass, and its result is thrown away every single time. This reads like an unfinished merge — the intended design (PC-agreement-aware placement as the default, config-driven placement as override) never got wired to actually branch.



\*\*Direction vector cost\*\*: `SelectBestToken` calls `GetDirectionVector(cfg)` once per candidate-selection round (i.e., once per \~half-token iteration of the outer loop) \*and\* `ExpandToken` calls it again independently per token. `GetDirectionVector` embeds a whole steering sentence (`"technical scientific engineering specification algorithmic"`, etc.) and applies drift/embedding-space transforms — none of it is cached across the two call sites within the same `SemanticExpandText` invocation, so a single expansion call redundantly recomputes an identical direction vector `2 × (tokens/2)` times.



\*\*`semantic\_wordnet\_search` cost\*\*: unlike everything above, this tool does a full nested scan — `foreach lemma in WordNet.GetAllLemmas() { foreach syn in WordNet.Lookup(lemma) { EmbedSynset(syn) } }` — re-embedding \*every synset of every lemma in the entire dictionary\* on every call, no caching, no early termination. On a \~150k-lemma WordNet this is the single most expensive tool in the surface; the `policies/mcp.yaml` governance file rate-limits it to `10/minute` specifically because of this, while `semantic\_expand\_text` gets `60/minute`.



\*\*Debug scaffolding left in production\*\*: 



```csharp

if (text.EqualsEx("explore semantic relations")) { }

```



An empty-body conditional at the top of `SemanticExpandText` — this is a dead breakpoint anchor (set a debugger breakpoint inside the braces, trigger by sending that exact literal string) that never got stripped. Combined with `DebugUtil.OutputDebug()` calls sprinkled through the expansion pipeline (`Break()`, `GetSourceFilePath`, `GetLineNumber` via `CallerFilePath`/`CallerLineNumber`), the whole engine is instrumented for interactive debugging in a way that's invisible unless you're attached — `Debug.WriteLine` is a no-op in Release without a listener, but `DebugUtil.Break()` calls `Debugger.Break()` unconditionally if ever invoked (it currently isn't called anywhere in the shown files, but the hook exists).



\---



\## 7. Two parallel MCP implementations — one of them is dead



`Mcp/McpServer.cs`, `McpToolRegistry.cs`, `McpTools.cs`, `McpSchemaGenerator.cs`, `McpArgAttribute.cs` implement a \*\*hand-rolled JSON-RPC-over-stdio MCP server\*\* — manual `tools/call` dispatch, manual JSON schema generation via reflection + `McpArgAttribute`, manual `Console.In.ReadLineAsync()` loop.



`Program.cs` never constructs or calls `McpServer`. It uses the official SDK exclusively (`AddMcpServer().WithStdioServerTransport().WithTools<DolmaTools>()...`). `McpServer` is fully wired internally (its constructor calls `McpTools.RegisterAll`) but \*\*nothing in `Main` ever instantiates it\*\* — it's a complete, self-consistent, entirely orphaned implementation of the same surface the SDK-based `DolmaTools` class already provides, apparently an earlier iteration kept in-tree.



Bonus: `McpServer.RunAsync()` — if it \*were\* called — executes roughly twenty hardcoded JSON-RPC smoke-test strings synchronously before ever reading from stdin, several of which construct `ExpansionConfig` payloads with \*\*all-lowercase JSON keys\*\* (`"raritypreference"`, `"semanticintensity"`, `"tokenneighbors"`) against a C# record with PascalCase constructor parameters (`RarityPreference`, `SemanticIntensity`, `TokenNeighbors`) and a `\[JsonConstructor]`. Default `System.Text.Json` property matching is case-sensitive unless `PropertyNameCaseInsensitive` is set on the deserializer — and no `JsonSerializerOptions` are visible anywhere in this file for that deserialization path. If this code path were ever exercised, most of those fields would silently fall back to their C# default values (`0` / first enum member) rather than throwing, because `\[JsonConstructor]` parameters not found in the payload just take `default(T)` — a silent-wrong-value failure mode, not a loud one.



\---



\## 8. Concurrency model



```csharp

internal static class EngineGate { public static readonly object Lock = new(); }

```



One lock, guarding all engine access from every tool/resource/prompt handler. The doc comment at the top of every `Dolma\*.cs` file states the reason explicitly: `SemanticEngine`'s internal caches (`\_glossCache`, `\_frequencyCache`, `\_posCache`, `\_recentStems`) are read unlocked and written locked — i.e. \*\*not actually thread-safe on their own\*\*, so `EngineGate` is a coarse global mutex compensating for fine-grained caches that were never made concurrent. This is a legitimate, stated tradeoff ("correctness > throughput for a local single-user lexical server") but it means every concurrent MCP client request serializes completely — there is no read/write lock, no per-cache lock, just one exclusive critical section for the whole engine, index, and WordNet graph.



`\_recentStems` (a bounded `Queue<string>`, cap 64) is the diversity memory across an entire `SemanticExpandText` call \*and\* persists across calls within the same server process — meaning two unrelated `semantic\_expand\_text` invocations from the same session can suppress each other's candidate words if they share stems, with no per-request isolation.



\---



\## 9. Other landmines worth knowing before you touch this



\- \*\*`SemanticGeodesic` leaks two buffers per call.\*\* `pA`/`pB` come from `LatentManifoldOperators.EmbedTextProvider`, which (per the `Program.cs` lambda) does `NativeMemory.AlignedAlloc` directly and returns a raw `VectorBufferPointer` — nothing in `SemanticGeodesic`'s iterator disposes them after the loop. Every geodesic call permanently loses 4800 bytes.

\- \*\*`.gitignore` covers `bin/`, `obj/`, `.vs/` only.\*\* The multi-GB `dolma\_\*.txt` embedding corpus, the derived `dolma\_sorted\_index.bin` / `dolma\_vectors.bin`, and the WordNet `dict/` tree are not excluded — a naive `git add .` will attempt to commit gigabytes of binary/data artifacts.

\- \*\*`app.config`'s `StartupPath` is a hardcoded absolute Windows path\*\* (`c:\\dev\\mcp\\`), and the `.csproj` targets `net10.0-windows10.0.26100.0` with `PlatformTarget=x64` — this is not a portable server despite the generic "local MCP server" framing; it's bound to one machine's directory layout by default (overridable via `args`, but only for `dict`, `.txt`, `.bin` — not for the working directory itself, which `Directory.SetCurrentDirectory` sets unconditionally from config before `args` is even parsed).

\- \*\*`EmbeddingIndex.Search`/`.Add` double-store each vector\*\*: `Add` copies+normalizes into a `LatentVector` kept in `\_items`, \*and\* the caller (see `Program.cs`'s background indexer) also stuffs the same vector as a managed `double\[]` into the `meta` dictionary under `"vec"`, which `Search`'s result projection then reads back out via `x.meta\["vec"]` as `.Vector` — the same 300 doubles exist as both an unmanaged aligned buffer and a managed array, in parallel, for the lifetime of the index.

\- \*\*`policies/mcp.yaml`\*\* is explicitly annotated `UNVERIFIED SCHEMA` in its own header comment — it's written against a documented-but-unconfirmed rule shape and is only loaded with a `--governed` flag (not present in `Program.cs`'s `Main` as shown), so as-is it's inert.



\---



\## 10. Example tool calls (SDK surface, as actually wired)



```jsonc

// lemma\_lookup — WordNet only, works before IndexState.Ready

{"name":"lemma\_lookup","arguments":{"lemma":"bank"}}



// wordnet\_relations — curated, dedup'd

{"name":"wordnet\_relations","arguments":{"lemma":"dog","relation":"hypernyms","pos":"Noun"}}



// semantic\_analogy — king : queen :: man : ?

{"name":"semantic\_analogy","arguments":{"a":"king","b":"queen","c":"man","top\_k":5}}



// semantic\_expand\_text — the obscure-rewrite engine

{"name":"semantic\_expand\_text","arguments":{

&#x20; "text":"the machine learns from data",

&#x20; "direction":"Mystical",

&#x20; "rarity":"Obscure",

&#x20; "relation":"AllRelations",

&#x20; "placement":"Parenthetical"

}}

```



Resource addressing (no tool round-trip):



```

wordnet://lemma/bank

wordnet://synset/Noun/bank/0

wordnet://grep/\*lith\*

dolma://index/status

```



\---



\## 11. If you're extending this



\- Any new AVX2 path added to `LatentVector` should get the `Avx2.IsSupported` guard that only `Avx2FindNewline` currently has — there's precedent in-tree, it's just inconsistently applied.

\- If you fix the `ApplySyntacticPlacement` dead-write in `SemanticExpandText`, decide \*first\* whether syntactic placement should compose with `cfg.Placement` or override it — right now the code implies composition was intended and never happened.

\- Before wiring `McpServer.cs` back in (or deleting it), note it and the SDK-based surface implement genuinely different schemas for the same tool names (compare `McpTools.RegisterAll`'s `"grep"`/`"lookup"`/`"find"` against `DolmaResources`' `wordnet\_grep`/`wordnet\_lemma`/`wordnet\_synset`) — they are not drop-in equivalents, just overlapping in intent.

\- `Dimensions` in `LatentVector`/`LatentVectorComplex` and `LatentDim.Dolma` are three unlinked `300`s. Changing the embedding dimensionality means hunting all three (plus every `288`/`12` hardcode in the unrolled loops).

