using System;
using System.Collections.Generic;
using System.Text;
using WordNetMcp.Dolma;
using WordNetMcp.Mcp;

namespace WordNetMcp;


public sealed class EmbeddingResult
{
    public string Id { get; init; }
    public double Score { get; init; }
    public double[] Vector { get; init; }
    public Dictionary<string, object> Meta { get; init; }
}

public sealed class EmbeddingIndex
{
    private readonly Dictionary<string, (LatentVector vec, Dictionary<string, object> meta)> _items =
        new(StringComparer.OrdinalIgnoreCase);

    public void Add(string id, LatentVector vector, Dictionary<string, object> metadata)
    {
        var v = vector.Copy();
        v.NormalizeInPlace();
        _items[id] = (v, metadata);
    }

    public int Count => _items.Count;

    public List<EmbeddingResult> Search(LatentVector query, int topK)
    {
        using var q = query.Copy();
        q.NormalizeInPlace();

        var results = new List<(string id, double score, Dictionary<string, object> meta)>();

        foreach (var kv in _items)
        {
            var score = LatentVector.Cosine(q, kv.Value.vec);
            results.Add((kv.Key, score, kv.Value.meta));
        }

        return results
            .OrderByDescending(x => x.score)
            .Take(topK)
            .Select(x => new EmbeddingResult
            {
                Id = x.id,
                Score = x.score,
                Meta = x.meta,
                Vector = (double[])x.meta["vec"]
            })
            .ToList();
    }

    
}
