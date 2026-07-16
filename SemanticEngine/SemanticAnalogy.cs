using System;
using System.Collections.Generic;
using System.Text;
using WordNetMcp.Dolma;

namespace WordNetMcp;


public static class SemanticAnalogyExtensions
{
    /// <summary>
    /// Analogy search: "a is to b as c is to ?". For example, "king
    /// </summary>
    /// <param name="engine"></param>
    /// <param name="a"></param>
    /// <param name="b"></param>
    /// <param name="c"></param>
    /// <param name="topK"></param>
    /// <returns></returns>
    public static List<EmbeddingResult> Analogy(
        this SemanticEngine engine,
        string a,
        string b,
        string c,
        int topK)
    {
        var va = engine.EmbedText(a);
        var vb = engine.EmbedText(b);
        var vc = engine.EmbedText(c);

        var vec = LatentVector.AnalogyVector(va, vb, vc);
        return engine.Index.Search(vec, topK);
    }
}
