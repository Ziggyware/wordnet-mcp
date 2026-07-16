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

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace DolmaMcp;

internal static class EngineGate
{
    public static readonly object Lock = new();
}

// The embedding index is built in the background after startup so the MCP
// initialize handshake (LM Studio's spawn-and-wait) answers immediately.
// Tools that require the index return NOT_READY until this flips true.
internal static class IndexState
{
    public static volatile bool Ready;
}

internal static class Parse
{
    public static T EnumOr<T>(string s, T dflt) where T : struct, Enum
        => !string.IsNullOrWhiteSpace(s) && Enum.TryParse<T>(s, true, out var v) ? v : dflt;

    public static string Json(object o) => JsonSerializer.Serialize(o);
}
