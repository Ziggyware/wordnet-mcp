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

using ModelContextProtocol.Protocol;
using WordNetMcp;

namespace DolmaMcp;

// ============================================================================
// COMPLETIONS — argument autocomplete backed by the WordNet lemma catalog.
// Called from the WithCompleteHandler lambda in Program.cs.
// ============================================================================

public static class McpCompletion
{
    private static readonly HashSet<string> LemmaArgs = new(StringComparer.OrdinalIgnoreCase)
        { "lemma", "a", "b", "c", "query" };

    public static CompleteResult Complete(CompleteRequestParams p, string[] lemmaCatalog)
    {
        string name = p?.Argument?.Name ?? "";
        string prefix = p?.Argument?.Value ?? "";

        string[] matches;
        if (LemmaArgs.Contains(name))
        {
            matches = lemmaCatalog
                .Where(l => l.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                .Take(101)
                .ToArray();
        }
        else
        {
            matches = name.ToLowerInvariant() switch
            {
                "pos" => Enum.GetNames(typeof(WnPos)),
                "pointer" => Enum.GetNames(typeof(WnPtr)),
                "direction" => Enum.GetNames(typeof(SemanticDirection)),
                "intensity" => Enum.GetNames(typeof(SemanticIntensity)),
                "rarity" => Enum.GetNames(typeof(RarityPreference)),
                "relation" => Enum.GetNames(typeof(SemanticRelationMode)),
                "morphology" => Enum.GetNames(typeof(MorphologyMode)),
                "drift" => Enum.GetNames(typeof(ConceptualDriftMode)),
                "embedding_space" => Enum.GetNames(typeof(EmbeddingSpaceMode)),
                "placement" => Enum.GetNames(typeof(ExpansionPlacement)),
                "token_selection" => Enum.GetNames(typeof(TokenSelectionMode)),
                _ => Array.Empty<string>()
            };
            matches = matches
                .Where(m => m.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                .ToArray();
        }

        bool hasMore = matches.Length > 100;
        var values = matches.Take(100).ToArray();
        return new CompleteResult
        {
            Completion = new Completion
            {
                Values = values,
                Total = values.Length,
                HasMore = hasMore
            }
        };
    }
}
