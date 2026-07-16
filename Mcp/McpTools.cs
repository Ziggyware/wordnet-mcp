using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

using WordNetMcp.Dolma;

namespace WordNetMcp.Mcp;


public static class McpTools
{
    public static unsafe void RegisterAll(McpToolRegistry reg, SemanticEngine engine)
    {
        // ------------------------------------------------------------
        // WORDNET TOOLS
        // ------------------------------------------------------------

        reg.Register<LookupArgs>(
            "lookup", "Lookup all forms of a word",
            McpSchemaGenerator.GenerateInputSchema<LookupArgs>(
                nameof(LookupArgs.lemma),
                nameof(LookupArgs.pos)
            ),
            args => engine.WordNet.LookupAllForms(args.lemma, args.pos ?? WnPos.Noun)
                .Select(s => new { s.Offset, s.Pos, s.Words, s.Gloss })
                .ToList()
        );

        reg.Register<FindArgs>(
            "find", "get the WnSynset of a word or sentence",
            McpSchemaGenerator.GenerateInputSchema<FindArgs>(
                nameof(FindArgs.lemma),
                nameof(FindArgs.pos),
                nameof(FindArgs.pointer),
                nameof(FindArgs.sense)
            ),
            args =>
            {
                var ptr = args.pointer ?? WnPtr.Hypernym;
                return engine.WordNet.Find(args.lemma, args.pos ?? WnPos.Noun, ptr, args.sense ?? -1)
                    .Select(s => new { s.Offset, s.Pos, s.Words, s.Gloss })
                    .ToList();
            }
        );

        
        reg.Register<GrepArgs>(
            "grep", "find all words that contain the star pattern, for example *lith* would match monolith, monolithic, lilith, lithography, etc",
            McpSchemaGenerator.GenerateInputSchema<GrepArgs>(
                nameof(GrepArgs.pattern)
            ),
            args => engine.WordNet.GetAllLemmas()
                .Where(l => l.ContainsExStar(args.pattern))
                .ToList()
        );

        // ------------------------------------------------------------
        // DOLMA / EMBEDDING TOOLS
        // ------------------------------------------------------------
        reg.Register<EmbedTextArgs>(
            "embed_text", "Return the embeddings for the given text",
            McpSchemaGenerator.GenerateInputSchema<EmbedTextArgs>(
                nameof(EmbedTextArgs.text)
            ),
            args => engine.EmbedText(args.text).ToManagedArray()
        );

        reg.Register<SemanticSearchArgs>(
            "semantic_search", "Returns the embeddings for the query result",
            McpSchemaGenerator.GenerateInputSchema<SemanticSearchArgs>(
                nameof(SemanticSearchArgs.query),
                nameof(SemanticSearchArgs.top_k)
            ),
            args => engine.SemanticSearch(args.query, args.top_k ?? 5)
        );

        // ------------------------------------------------------------
        // HYBRID TOOLS
        // ------------------------------------------------------------

        reg.Register<SemanticWordNetSearchArgs>(
            "semantic_wordnet_search", "returns List<(WnSynset synset, double score, List<string> words, string gloss)> for given query",
            McpSchemaGenerator.GenerateInputSchema<SemanticWordNetSearchArgs>(
                nameof(SemanticWordNetSearchArgs.query),
                nameof(SemanticWordNetSearchArgs.top_k)
            ),
            args => engine.SemanticSearchSynsets(args.query, args.top_k ?? 5)
                .Select(x => new
                {
                    synset = x.syn.Offset,
                    score = x.score,
                    words = x.syn.Words,
                    gloss = x.syn.Gloss
                })
                .ToList()
        );

        reg.Register<EmbedSynsetArgs>(
            "embed_synset", "returns the embeddings for a given word",
            McpSchemaGenerator.GenerateInputSchema<EmbedSynsetArgs>(
                nameof(EmbedSynsetArgs.lemma),
                nameof(EmbedSynsetArgs.pos)
            ),
            args =>
            {
                var syn = engine.WordNet.LookupAllForms(args.lemma, args.pos ?? WnPos.Noun).FirstOrDefault();
                var ret = syn == null ? null : engine.EmbedSynset(syn);

                return ret.ToManagedArray();
            }
        );

        reg.Register<SemanticAnalogyArgs>(
            "semantic_analogy", " Given three lemmas (a, b, c), find lemmas d such that a is to b as c is to d.",
            McpSchemaGenerator.GenerateInputSchema<SemanticAnalogyArgs>(
                nameof(SemanticAnalogyArgs.a),
                nameof(SemanticAnalogyArgs.b),
                nameof(SemanticAnalogyArgs.c),
                nameof(SemanticAnalogyArgs.top_k)
            ),
            args =>
            {
                return engine.Analogy(
                    args.a,
                    args.b,
                    args.c,
                    args.top_k ?? 5
                );
            }
        );


        reg.Register<SemanticExpandTextArgs>(
            "semantic_expand_text", "selects similar words from latent space",
            McpSchemaGenerator.GenerateInputSchema<SemanticExpandTextArgs>(
                nameof(SemanticExpandTextArgs.text),
                nameof(SemanticExpandTextArgs.config)
            ),
            args => engine.SemanticExpandText(args.text, args.config)
        );


        /*
        reg.Register<SemanticClusteringArgs>(
            "semantic_clustering",
            McpSchemaGenerator.GenerateInputSchema<SemanticClusteringArgs>(
                nameof(SemanticClusteringArgs.texts),
                nameof(SemanticClusteringArgs.k)
            ),
            args =>
            {
                var embeddings = args.texts.Select(t => engine.EmbedText(t)).ToList();
                var clusters = VectorMath.KMeans(embeddings, args.k ?? 2);
                return clusters.Select(c => c.Select(i => args.texts[i]).ToList()).ToList();
            }
        );
        */
    }

}