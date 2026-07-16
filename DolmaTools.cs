// DolmaMcp MCP surface — attribute-discovered by the ModelContextProtocol SDK.
//
// Distribution across MCP primitives:
//   Tools       — computation with arguments (embed, search, expand, analogy).
//   Resources   — addressable read-only lexical data (synsets, grep, status).
//   Prompts     — LLM-facing workflows that pre-run engine work server-side.
//   Completions — lemma-catalog autocomplete for prompt/resource arguments
//                 (handler wired in Program.cs, logic in McpCompletion below).
//
// Every tool returns a JSON-serializable envelope { ok, data | error } so clients
// (and models) get truthful, uniform results — same convention as the rojs layer.
//
// Concurrency: SemanticEngine's internal caches (_glossCache, _frequencyCache,
// _posCache, _recentStems) are not safe under the SDK's concurrent dispatch —
// reads are unlocked during locked writes. EngineGate serializes all engine
// access. Correctness > throughput for a local single-user lexical server.

using System.ComponentModel;
using ModelContextProtocol.Server;
using WordNetMcp;
using WordNetMcp.Dolma;

namespace DolmaMcp;

// ============================================================================
// TOOLS
// ============================================================================

[McpServerToolType]
public sealed class DolmaTools
{
    private readonly SemanticEngine _engine;
    public DolmaTools(SemanticEngine engine) => _engine = engine;   // DI singleton from Program

    private static object Ok(object data) => new { ok = true, data };
    private static object Err(string code, string message) => new { ok = false, error = new { code, message } };

    // ------------------------------------------------------------ embeddings

    [McpServerTool(Name = "semantic_search")]
    [Description("Nearest-neighbor search over the indexed lemma/document space. Embeds the query with the Dolma model and returns the top_k closest entries with scores.")]
    public object SemanticSearch(
        [Description("Text to search with")] string query,
        [Description("Number of results (default 10)")] int top_k = 10)
    {
        if (string.IsNullOrWhiteSpace(query)) return Err("BAD_ARGS", "query is required");
        if (!IndexState.Ready) return Err("NOT_READY", "embedding index is still building; retry shortly (WordNet tools work immediately)");
        lock (EngineGate.Lock)
        {
            var vec = _engine.EmbedText(query);
            var hits = _engine.Index.Search(vec, Math.Clamp(top_k, 1, 100));
            return Ok(hits.Select(h => new { id = h.Id, score = h.Score }).ToArray());
        }
    }

    [McpServerTool(Name = "similarity")]
    [Description("Cosine similarity between two texts in the Dolma embedding space, in [-1,1].")]
    public object Similarity(
        [Description("First text")] string a,
        [Description("Second text")] string b)
    {
        if (string.IsNullOrWhiteSpace(a) || string.IsNullOrWhiteSpace(b)) return Err("BAD_ARGS", "a and b are required");
        lock (EngineGate.Lock)
        {
            var va = _engine.EmbedText(a).ToManagedArray();
            var vb = _engine.EmbedText(b).ToManagedArray();
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < va.Length; i++) { dot += va[i] * vb[i]; na += va[i] * va[i]; nb += vb[i] * vb[i]; }
            double denom = Math.Sqrt(na) * Math.Sqrt(nb);
            return denom == 0 ? Err("ZERO_VECTOR", "one of the embeddings is zero") : Ok(new { cosine = dot / denom });
        }
    }

    [McpServerTool(Name = "embed")]
    [Description("Embed a text and return the raw 300-dim Dolma vector. Heavy output — prefer semantic_search or similarity unless the vector itself is needed.")]
    public object Embed([Description("Text to embed")] string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return Err("BAD_ARGS", "text is required");
        lock (EngineGate.Lock)
            return Ok(new { dim = LatentDim.Dolma, vector = _engine.EmbedText(text).ToManagedArray() });
    }

    [McpServerTool(Name = "semantic_analogy")]
    public object SemanticAnalogy(string a, string b, string c, int top_k = 5)
    {
        if (string.IsNullOrWhiteSpace(a) || string.IsNullOrWhiteSpace(b) || string.IsNullOrWhiteSpace(c))
            return Err("BAD_ARGS", "a, b, and c are required");
        if (!IndexState.Ready) return Err("NOT_READY", "embedding index is still building; retry shortly");
        lock (EngineGate.Lock)
        {
            int k = Math.Clamp(top_k, 1, 50);
            var candidates = _engine.Analogy(a, b, c, k + 3)
                .Where(h => !h.Id.EqualsEx(a) && !h.Id.EqualsEx(b) && !h.Id.EqualsEx(c))
                .Take(k)
                .Select(h => new { id = h.Id, score = h.Score })
                .ToArray();
            return Ok(new { analogy = $"{a} is to {b} as {c} is to ?", a, b, c, candidates });
        }
    }

    // ------------------------------------------------------------ wordnet

    [McpServerTool(Name = "lemma_lookup")]
    public object LemmaLookup(string lemma)
    {
        if (string.IsNullOrWhiteSpace(lemma)) return Err("BAD_ARGS", "lemma is required");
        lock (EngineGate.Lock)
        {
            var synsets = new[] { WnPos.Noun, WnPos.Verb, WnPos.Adjective, WnPos.Adverb }
                .SelectMany(p => _engine.WordNet.LookupAllForms(lemma, p))
                .ToList();
            if (synsets.Count == 0) return Err("NOT_FOUND", $"no synsets for '{lemma}'");
            return Ok(synsets.Select(s => new
            {
                offset = s.Offset,
                pos = s.Pos.ToString(),
                gloss = s.Gloss,
                words = s.Words,
                tagCount = s.TagCount,
                relations = s.Pointers.Select(p => new { type = TryPtrName(p.Symbol), word = p.TargetWord }).ToArray()
            }).ToArray());
        }
    }

    private static string TryPtrName(string symbol)
    {
        try { return symbol.WnPtrFromSymbol().ToString(); }
        catch { return symbol; }
    }

    [McpServerTool(Name = "wordnet_find")]
    public object WordNetFind(string lemma, string pos = null, string pointer = null, int sense = -1)
    {
        if (string.IsNullOrWhiteSpace(lemma)) return Err("BAD_ARGS", "lemma is required");
        var p = Parse.EnumOr(pos, WnPos.Noun);
        var ptr = Parse.EnumOr(pointer, WnPtr.Hypernym);
        lock (EngineGate.Lock)
        {
            if (!_engine.WordNet.LookupAllForms(lemma, p).Any())
                return Err("NOT_FOUND", $"no {p} sense of '{lemma}'");

            var results = _engine.WordNet.Find(lemma, p, ptr, sense)
                .Select(s => new { offset = s.Offset, pos = s.Pos.ToString(), gloss = s.Gloss, words = s.Words })
                .ToArray();

            return results.Length == 0
                ? Err("NO_RELATIONS", $"'{lemma}' ({p}) has no {ptr} relations")
                : Ok(results);
        }
    }

    [McpServerTool(Name = "wordnet_relations")]
    [Description("Curated relation extraction for a lemma: synonyms, antonyms, hypernyms, hyponyms, meronyms, holonyms, coordinate, derivational. Filtered for cleanliness (no near-duplicates of the input).")]
    public object WordNetRelations(
        [Description("Source lemma")] string lemma,
        [Description("Relation: synonyms|antonyms|hypernyms|hyponyms|meronyms|holonyms|coordinate|derivational")] string relation,
        [Description("Part of speech: Noun|Verb|Adjective|Adverb (default Noun)")] string pos = null)
    {
        if (string.IsNullOrWhiteSpace(lemma) || string.IsNullOrWhiteSpace(relation))
            return Err("BAD_ARGS", "lemma and relation are required");
        var p = Parse.EnumOr(pos, WnPos.Noun);
        lock (EngineGate.Lock)
        {
            List<string> words = relation.ToLowerInvariant() switch
            {
                "synonyms" => _engine.GetWordNetSynonyms(lemma, p, maxOut: 25),
                "antonyms" => _engine.GetWordNetAntonyms(lemma, p),
                "hypernyms" => _engine.GetWordNetHypernyms(lemma, p),
                "hyponyms" => _engine.GetWordNetHyponyms(lemma, p),
                "meronyms" => _engine.GetWordNetMeronyms(lemma, p),
                "holonyms" => _engine.GetWordNetHolonyms(lemma, p),
                "coordinate" => _engine.GetWordNetCoordinateTerms(lemma, p),
                "derivational" => _engine.GetWordNetDerivationalForms(lemma, p),
                _ => null
            };
            return words is null ? Err("BAD_ARGS", $"unknown relation '{relation}'") : Ok(words);
        }
    }

    // ------------------------------------------------------------ hybrid

    [McpServerTool(Name = "semantic_wordnet_search")]
    [Description("Hybrid search: embeds the query and ranks WordNet synsets by cosine similarity. EXPENSIVE — full scan embedding every synset of every lemma per call; keep top_k small and prefer semantic_search when synset structure isn't needed.")]
    public object SemanticWordNetSearch(
        [Description("Query text")] string query,
        [Description("Number of results (default 5, max 25)")] int top_k = 5)
    {
        if (string.IsNullOrWhiteSpace(query)) return Err("BAD_ARGS", "query is required");
        lock (EngineGate.Lock)
            return Ok(_engine.SemanticSearchSynsets(query, Math.Clamp(top_k, 1, 25))
                .Select(x => new { offset = x.syn.Offset, score = x.score, words = x.syn.Words, gloss = x.syn.Gloss })
                .ToArray());
    }

    [McpServerTool(Name = "semantic_expand_text")]
    [Description("Rewrite text by expanding selected tokens with lexically and semantically related words, steered by direction/rarity/relation controls. All steering args are optional enum names; unknown values fall back to defaults.")]
    public object SemanticExpandText(
        [Description("Text to expand")] string text,
        [Description("SemanticDirection: None|Technical|Poetic|Gothic|Academic|Legalistic|Mathematical|Biological|Mystical|Mechanical|Abstract|Concrete")] string direction = null,
        [Description("SemanticIntensity: Minimal|Light|Moderate|Strong|Extreme")] string intensity = null,
        [Description("SemanticRelationMode: Synonym|Hypernym|Hyponym|Meronym|Holonym|Coordinate|AllRelations")] string relation = null,
        [Description("MorphologyMode: None|LemmaOnly|DerivationalForms|Nominalization|Verbalization")] string morphology = null,
        [Description("RarityPreference: None|Common|Uncommon|Rare|ExtremelyRare|Obscure")] string rarity = null,
        [Description("ConceptualDriftMode: None|Linear|Exponential|Oscillating|Chaotic|Anchored")] string drift = null,
        [Description("EmbeddingSpaceMode: DolmaOnly|WordNetGloss|HybridAverage|HybridWeighted|ComplexSpace|PhaseShifted|Diffused")] string embedding_space = null,
        [Description("ExpansionPlacement: Inline|Prepend|Parenthetical|CommaSeparated|MultiPhrase")] string placement = null,
        [Description("TokenSelectionMode: ContentWordsOnly|NounsOnly|VerbsOnly|AdjectivesOnly|AdverbsOnly|HighInformationWords")] string token_selection = null,
        [Description("Candidate neighbors per token (default 16)")] int token_neighbors = 16,
        [Description("Max expansions kept per token (default 3)")] int max_token_neighbors = 3,
        [Description("Minimum token length considered (default 3)")] int min_token_length = 3)
    {
        if (string.IsNullOrWhiteSpace(text)) return Err("BAD_ARGS", "text is required");
        if (!IndexState.Ready) return Err("NOT_READY", "embedding index is still building; retry shortly");
        var dflt = new ExpansionConfig();
        var cfg = new ExpansionConfig
        {
            SemanticDirection = Parse.EnumOr(direction, dflt.SemanticDirection),
            SemanticIntensity = Parse.EnumOr(intensity, dflt.SemanticIntensity),
            RelationMode = Parse.EnumOr(relation, dflt.RelationMode),
            MorphologyMode = Parse.EnumOr(morphology, dflt.MorphologyMode),
            RarityPreference = Parse.EnumOr(rarity, dflt.RarityPreference),
            DriftMode = Parse.EnumOr(drift, dflt.DriftMode),
            EmbeddingSpace = Parse.EnumOr(embedding_space, dflt.EmbeddingSpace),
            Placement = Parse.EnumOr(placement, dflt.Placement),
            TokenSelection = Parse.EnumOr(token_selection, dflt.TokenSelection),
            TokenNeighbors = token_neighbors,
            MaxTokenNeighbors = max_token_neighbors,
            MinTokenLength = min_token_length
        };
        lock (EngineGate.Lock)
            return Ok(new { expanded = _engine.SemanticExpandText(text, cfg) });
    }

    // ------------------------------------------------------------ index

    [McpServerTool(Name = "index_document")]
    [Description("Embed and add a document to the search index under the given id (in-memory; lost on restart). Overwrites nothing — duplicate ids are rejected.")]
    public object IndexDocument(
        [Description("Stable id for the document")] string id,
        [Description("Document text")] string text)
    {
        if (string.IsNullOrWhiteSpace(id) || string.IsNullOrWhiteSpace(text)) return Err("BAD_ARGS", "id and text are required");
        if (!IndexState.Ready) return Err("NOT_READY", "embedding index is still building; retry shortly");
        lock (EngineGate.Lock)
        {
            var vec = _engine.EmbedText(text);
            _engine.Index.Add(id, vec, new Dictionary<string, object> { ["vec"] = vec.ToManagedArray() });
            return Ok(new { indexed = id });
        }
    }

    [McpServerTool(Name = "index_status")]
    [Description("Index size and model info. Also available as the dolma://index/status resource.")]
    public object IndexStatus()
    {
        lock (EngineGate.Lock)
            return Ok(new { ready = IndexState.Ready, entries = _engine.Index.Count, model = "dolma-300", dim = LatentDim.Dolma });
    }
}
