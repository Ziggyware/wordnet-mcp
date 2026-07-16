using System;
using System.Collections.Generic;
using System.Text;

using System.Collections.Generic;
using System.Linq;
using WordNetMcp.Dolma;

namespace WordNetMcp;

public static class SemanticSearchExtensions
{
    public static List<(WnSynset syn, double score)> HybridSearch(
        this SemanticEngine engine,
        string query,
        int topK)
    {
        var q = engine.EmbedText(query);
        var results = new List<(WnSynset syn, double score)>();

        foreach (var lemma in engine.WordNet.GetAllLemmas())
        {
            foreach (var syn in engine.WordNet.Lookup(lemma))
            {
                var v = engine.EmbedSynset(syn);
                var score = LatentVector.Cosine(q, v);
                results.Add((syn, score));
            }
        }

        return results
            .OrderByDescending(x => x.score)
            .Take(topK)
            .ToList();
    }
}
