using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace WordNetMcp.Mcp;

public sealed class McpToolRegistry
{
    private readonly Dictionary<string, ToolEntry> _tools = new();
    private static readonly JsonSerializerOptions ArgOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };
    public void Register<TArg>(
        string name,
        string description,
        object schema,
        Func<TArg, object> handler)
    {
        _tools[name] = new ToolEntry(name, description,
            schema,
            argsNode => handler(argsNode.Deserialize<TArg>(ArgOptions))
        );
    }

    public bool TryInvoke(string name, JsonNode argsNode, out object result)
    {
        if (_tools.TryGetValue(name, out var entry))
        {
            result = entry.Handler(argsNode);
            return true;
        }

        result = null;
        return false;
    }

    public IEnumerable<(string name, object schema)> AllTools()
        => _tools.Select(kv => (kv.Key, kv.Value.Schema));

    private sealed record ToolEntry(string Name, string Description,
        object Schema,
        Func<JsonNode, object> Handler
    );
}
