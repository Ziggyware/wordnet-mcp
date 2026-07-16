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

namespace DolmaMcp;

// ============================================================================
// RESOURCES — addressable read-only lexical data.
// Synsets are documents, not computations: exposing them as resources lets
// clients list, browse, and template-address them without tool round-trips.
// ============================================================================

[McpServerResourceType]
public sealed class DolmaResources
{
    private readonly SemanticEngine _engine;
    public DolmaResources(SemanticEngine engine) => _engine = engine;

    [McpServerResource(UriTemplate = "dolma://index/status", Name = "index_status", MimeType = "application/json")]
    [Description("Current embedding index size and model metadata.")]
    public string IndexStatus()
    {
        lock (EngineGate.Lock)
            return Parse.Json(new { ready = IndexState.Ready, entries = _engine.Index.Count, model = "dolma-300", dim = 300 });
    }

    [McpServerResource(UriTemplate = "wordnet://lemma/{lemma}", Name = "wordnet_lemma", MimeType = "application/json")]
    [Description("All WordNet synsets for a lemma across every part of speech: offsets, glosses, member words, tag counts.")]
    public string LemmaSynsets(string lemma)
    {
        lock (EngineGate.Lock)
        {
            var synsets = new[] { WnPos.Noun, WnPos.Verb, WnPos.Adjective, WnPos.Adverb }
                .SelectMany(p => _engine.WordNet.LookupAllForms(lemma, p))
                .Select(s => new { offset = s.Offset, pos = s.Pos.ToString(), gloss = s.Gloss, words = s.Words, tagCount = s.TagCount })
                .ToArray();
            return Parse.Json(new { lemma, count = synsets.Length, synsets });
        }
    }

    [McpServerResource(UriTemplate = "wordnet://synset/{pos}/{lemma}/{sense}", Name = "wordnet_synset", MimeType = "application/json")]
    [Description("A single WordNet synset addressed by part of speech, lemma, and zero-based sense index, including its outgoing pointer relations.")]
    public string Synset(string pos, string lemma, string sense)
    {
        var p = Parse.EnumOr(pos, WnPos.Noun);
        int idx = int.TryParse(sense, out var i) ? i : 0;
        lock (EngineGate.Lock)
        {
            var syn = _engine.WordNet.LookupAllForms(lemma, p).Skip(idx).FirstOrDefault();
            if (syn == null) return Parse.Json(new { error = $"no sense {idx} for '{lemma}' as {p}" });
            return Parse.Json(new
            {
                offset = syn.Offset,
                pos = syn.Pos.ToString(),
                gloss = syn.Gloss,
                words = syn.Words,
                tagCount = syn.TagCount,
                pointers = syn.Pointers.Select(ptr => new { symbol = ptr.Symbol, targetOffset = ptr.TargetOffset, targetPos = ptr.TargetPos.ToString() }).ToArray()
            });
        }
    }

    [McpServerResource(UriTemplate = "wordnet://grep/{pattern}", Name = "wordnet_grep", MimeType = "application/json")]
    [Description("Lemmas matching a star pattern, e.g. *lith* matches monolith, lithography. Capped at 200 results.")]
    public string Grep(string pattern)
    {
        lock (EngineGate.Lock)
        {
            var hits = _engine.WordNet.GetAllLemmas()
                .Where(l => l.ContainsExStar(pattern))
                .Take(200)
                .ToArray();
            return Parse.Json(new { pattern, count = hits.Length, lemmas = hits });
        }
    }
}
