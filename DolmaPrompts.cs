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
// PROMPTS — LLM-facing workflows. Each prompt runs the engine server-side and
// hands the client model pre-computed material plus a task framing, so one
// prompt invocation replaces a multi-step tool conversation.
// ============================================================================

[McpServerPromptType]
public sealed class DolmaPrompts
{
    private readonly SemanticEngine _engine;
    public DolmaPrompts(SemanticEngine engine) => _engine = engine;

    [McpServerPrompt(Name = "obscure_rewrite")]
    [Description("Expand a text toward rare/obscure vocabulary in a chosen semantic direction, then ask the model to smooth the raw expansion into fluent prose.")]
    public string ObscureRewrite(
        [Description("Text to rewrite")] string text,
        [Description("SemanticDirection: Technical|Poetic|Gothic|Academic|Mystical|Mechanical|Abstract|Concrete (default Mystical)")] string direction = null,
        [Description("RarityPreference: Uncommon|Rare|ExtremelyRare|Obscure (default Obscure)")] string rarity = null)
    {
        var cfg = new ExpansionConfig
        {
            SemanticDirection = Parse.EnumOr(direction, SemanticDirection.Mystical),
            SemanticIntensity = SemanticIntensity.Strong,
            RarityPreference = Parse.EnumOr(rarity, RarityPreference.Obscure),
            RelationMode = SemanticRelationMode.AllRelations,
            MorphologyMode = MorphologyMode.DerivationalForms,
            Placement = ExpansionPlacement.Parenthetical
        };
        if (!IndexState.Ready)
            return "The embedding index is still building. Ask the user to retry the obscure_rewrite prompt shortly.";
        string expanded;
        lock (EngineGate.Lock)
            expanded = _engine.SemanticExpandText(text, cfg);
        return
            "Original text:\n" + text + "\n\n" +
            "Machine expansion (original tokens with candidate replacements in parentheses):\n" + expanded + "\n\n" +
            "Rewrite the original as a single fluent passage. Prefer the rarer parenthetical candidates where they preserve meaning; " +
            "discard candidates that distort it. Do not use parentheses in the output. Preserve the original's register and length within ±30%.";
    }

    [McpServerPrompt(Name = "lemma_dossier")]
    [Description("Assemble a lemma's full lexical neighborhood (senses, synonyms, hypernyms, antonyms, derivational forms) and ask the model to write a usage dossier.")]
    public string LemmaDossier(
        [Description("Lemma to profile")] string lemma,
        [Description("Part of speech: Noun|Verb|Adjective|Adverb (default Noun)")] string pos = null)
    {
        var p = Parse.EnumOr(pos, WnPos.Noun);
        object payload;
        lock (EngineGate.Lock)
        {
            payload = new
            {
                lemma,
                pos = p.ToString(),
                senses = _engine.WordNet.LookupAllForms(lemma, p).Select(s => new { s.Gloss, s.Words, s.TagCount }).ToArray(),
                synonyms = _engine.GetWordNetSynonyms(lemma, p, maxOut: 15),
                hypernyms = _engine.GetWordNetHypernyms(lemma, p),
                antonyms = _engine.GetWordNetAntonyms(lemma, p),
                derivational = _engine.GetWordNetDerivationalForms(lemma, p)
            };
        }
        return
            "Lexical data for '" + lemma + "':\n" + Parse.Json(payload) + "\n\n" +
            "Write a concise usage dossier: dominant sense first (by tag count), sense distinctions, register notes, " +
            "one example sentence per major sense, and the nearest synonyms ranked by substitutability.";
    }

    [McpServerPrompt(Name = "analogy_probe")]
    [Description("Run a vector analogy (a:b :: c:?) server-side and ask the model to interpret which candidates are genuine analogical completions versus embedding-space artifacts.")]
    public string AnalogyProbe(
        [Description("Term a")] string a,
        [Description("Term b")] string b,
        [Description("Term c")] string c)
    {
        if (!IndexState.Ready)
            return "The embedding index is still building. Ask the user to retry the analogy_probe prompt shortly.";
        object hits;
        lock (EngineGate.Lock)
            hits = _engine.Analogy(a, b, c, 10).Select(h => new { id = h.Id, score = h.Score }).ToArray();
        return
            $"Analogy query: '{a}' is to '{b}' as '{c}' is to ?\n" +
            "Embedding-space candidates (cosine-ranked):\n" + Parse.Json(hits) + "\n\n" +
            "Classify each candidate: genuine analogical completion, near-synonym echo of an input term, or embedding artifact. " +
            "State the single best completion and the relation the analogy encodes.";
    }
}
