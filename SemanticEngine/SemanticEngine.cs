using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using WordNetMcp;
using WordNetMcp.Dolma;
using static System.Net.Mime.MediaTypeNames;

namespace WordNetMcp;


public sealed partial class SemanticEngine
{
    public WordNet WordNet { get; }
    public DolmaSortedIndex Model { get; }
    public EmbeddingIndex Index { get; }


    public SemanticEngine(WordNet wn, DolmaSortedIndex model, EmbeddingIndex index)
    {
        WordNet = wn;
        Model = model;
        Index = index;

    }
    public string LookupEmbedding(LatentVector v, int topK = 1)
    {
        var results = Index.Search(v, topK);

        if (results.Count == 0)
            return null;

        return results[0].Id;
    }
    public List<(string id, double score)> LookupEmbeddingAll(LatentVector v, int topK = 5)
    {
        return Index.Search(v, topK)
            .Select(hit => (hit.Id, hit.Score))
            .ToList();
    }


    public static double Lerp(double a, double b, double t) => a + (b - a) * t;


    // ------------------------------------------------------------
    // Embeddings
    // ------------------------------------------------------------

    // ------------------------------------------------------------
    // Hybrid semantic search
    // ------------------------------------------------------------
    /// <summary>
    /// Semantic search: given a query, embed it and search for the most similar synsets in the embedding space.
    /// </summary>
    /// <param name="query"></param>
    /// <param name="topK"></param>
    /// <returns></returns>
    public List<EmbeddingResult> SemanticSearch(string query, int topK)
        => Index.Search(EmbedText(query), topK);

    /// <summary>
    /// Semantic search synsets: given a query, embed it and search for the most similar synsets in the embedding space.
    /// </summary>
    /// <param name="query"></param>
    /// <param name="topK"></param>
    /// <returns></returns>
    public List<(WnSynset syn, double score)> SemanticSearchSynsets(string query, int topK)
    {
        var q = EmbedText(query);
        var results = new List<(WnSynset syn, double score)>();

        // naive: scan all synsets; you can index them later
        foreach (var lemma in WordNet.GetAllLemmas())
        {
            foreach (var syn in WordNet.Lookup(lemma))
            {
                var v = EmbedSynset(syn);
                var score = LatentVector.Cosine(q, v);
                results.Add((syn, score));
            }
        }

        return results
            .OrderByDescending(x => x.score)
            .Take(topK)
            .ToList();
    }

    // ------------------------------------------------------------
    // Expansion
    // ------------------------------------------------------------
    /// <summary>
    /// Expand lemma: given a lemma, expand it to related synsets using the specified pointer (lexical relation).
    /// </summary>
    /// <param name="lemma"></param>
    /// <param name="pos"></param>
    /// <param name="pointer"></param>
    /// <param name="depth"></param>
    /// <returns></returns>
    public IEnumerable<WnSynset> ExpandLemma(string lemma, WnPos pos, WnPtr pointer, int depth)
    {
        foreach (var syn in WordNet.LookupAllForms(lemma, pos))
        {
            foreach (var s in WordNet.Traverse(syn, pointer, depth))
            {
                yield return s;
            }
        }
    }

    /// <summary>
    /// Expand lemma words: given a lemma, expand it to related synsets and 
    /// return the unique set of words (lemmas) from those synsets.
    /// </summary>
    /// <param name="lemma">Lemma to expand using the specified pointer</param>
    /// <param name="pos">Lexical category (part of speech) of the lemma</param>
    /// <param name="pointer">Lexical relation to traverse (e.g., hypernym, hyponym, antonym)</param>
    /// <param name="depth">Limit the depth of traversal to avoid infinite loops in cyclic graphs</param>
    /// <returns>returns an enumerable of unique lemmas from the expanded synsets</returns>
    public IEnumerable<string> ExpandLemmaWords(string lemma, WnPos pos, WnPtr pointer, int depth)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in ExpandLemma(lemma, pos, pointer, depth))
        {
            foreach (var w in syn.Words)
            {
                if (!IsTooSimilar(w, lemma) && seen.Add(w))
                {
                    yield return w;
                }
            }
        }
    }

    // ------------------------------------------------------------
    // Analogy
    // ------------------------------------------------------------
    /// <summary>
    /// Lemma Query Text Analogy: Given three lemmas (a, b, c), find lemmas d such that a is to b as c is to d.
    /// </summary>
    /// <param name="a"></param>
    /// <param name="b"></param>
    /// <param name="c"></param>
    /// <param name="topK"></param>
    /// <returns></returns>
    public List<EmbeddingResult> Analogy(string a, string b, string c, int topK)
    {
        var va = EmbedText(a);
        var vb = EmbedText(b);
        var vc = EmbedText(c);

        var vec = LatentVector.AnalogyVector(va, vb, vc);
        return Index.Search(vec, topK);
    }

    // ------------------------------------------------------------
    // Embeddings
    // ------------------------------------------------------------

    /// <summary>
    /// Word embedding: you can directly embed a lemma or a word form, which may capture its meaning in the embedding space.
    /// </summary>
    /// <param name="text"></param>
    /// <returns></returns>
    public LatentVector EmbedText(string text)
        => Model.EmbedSentence(text);

    /// <summary>
    /// Synset is a set of words (lemmas) that share a common meaning, along with a gloss (definition).
    /// Synset embedding: a simple approach is to combine the embeddings of the words and the gloss.
    /// You can also use a more sophisticated approach, such as using a transformer model to encode
    /// the synset as a whole.
    /// </summary>
    /// <param name="syn"></param>
    /// <returns></returns>
    public LatentVector EmbedSynset(WnSynset syn)
    {
        // Simple: words + gloss
        var tokens = new List<string>();
        tokens.AddRange(syn.Words);
        tokens.AddRange(WordNet.SplitWords(syn.Gloss));
        return Model.EmbedTokens(tokens);
    }


    // ------------------------------------------------------------
    // Hybrid semantic search
    // ------------------------------------------------------------
    /// <summary>
    /// Semantic search: given a query, embed it and search for the most similar synsets in the embedding space.
    /// Synset similarity: you can compute the cosine similarity between the query embedding and the synset embeddings
    /// </summary>
    /// <param name="query"></param>
    /// <param name="topK"></param>
    /// <returns></returns>
    public List<EmbeddingResult> SemanticSearchText(string query, int topK)
    {
        var q = EmbedText(query);
        return Index.Search(q, topK);
    }


    public List<string> GetWordRelated(string lemma, WnPos wordPos = WnPos.Noun, WnPtr ptr = WnPtr.SimilarTo, int wordnetExpansionDepth = 2)
    {
        return ExpandLemmaWords(lemma, wordPos, ptr, depth: wordnetExpansionDepth)
            .Where(w => !w.EqualsEx(lemma) && !IsTooSimilar(w, lemma))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public List<string> GetWordNetSynonyms(string lemma, WnPos wordPos = WnPos.Noun, int maxOut = 2)
    {
        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in WordNet.LookupAllForms(lemma, wordPos))
        {
            foreach (var w in syn.Words)
            {
                if (!results.Contains(w, StringComparer.OrdinalIgnoreCase) && !w.EqualsEx(lemma) && !IsTooSimilar(w, lemma))
                    results.Add(w);
            }
        }
        return results.Take(maxOut).ToList();
    }



    public List<string> GetWordNetHypernyms(string lemma,
        WnPos wordPos = WnPos.Noun, int wordnetExpansionDepth = 2)
    {
        return GetWordRelated(lemma, wordPos, WnPtr.Hypernym, wordnetExpansionDepth);
    }

    public List<string> GetWordNetHyponyms(string lemma,
        WnPos wordPos = WnPos.Noun, int wordnetExpansionDepth = 2)
    {
        return GetWordRelated(lemma, wordPos, WnPtr.Hyponym, wordnetExpansionDepth);
    }

    // Cache to avoid repeated lookups
    private readonly Dictionary<string, WnPos> _posCache =
        new(StringComparer.OrdinalIgnoreCase);

    public WnPos GuessPos(string token)
    {
        if (string.IsNullOrWhiteSpace(token))
            return WnPos.NotSet;

        token = token.Trim();

        if (_posCache.TryGetValue(token, out var cached))
            return cached;

        // 1. Normalize punctuation
        token = StripPunctuation(token);
        if (token.Length == 0)
            return WnPos.NotSet;

        // 2. Hard lexical overrides (common function words)
        if (IsKnownAdverb(token)) return CacheTokenWnPos(token, WnPos.Adverb);
        if (IsKnownAdjective(token)) return CacheTokenWnPos(token, WnPos.Adjective);
        if (IsKnownVerb(token)) return CacheTokenWnPos(token, WnPos.Verb);
        if (IsKnownNoun(token)) return CacheTokenWnPos(token, WnPos.Noun);

        // 3. Capitalization heuristic (proper nouns)
        if (char.IsUpper(token[0]) && token.Length > 1)
        {
            // Try noun first; if WordNet has it as noun, lock it
            if (HasWordNetEntry(token, WnPos.Noun))
                return CacheTokenWnPos(token, WnPos.Noun);
        }

        // 4. Morphological suffix analysis
        var morphPos = GuessPosBySuffix(token);
        if (morphPos is not null)
        {
            // If WordNet agrees, trust it; otherwise keep as soft guess
            if (HasWordNetEntry(token, morphPos.Value))
                return CacheTokenWnPos(token, morphPos.Value);
        }

        // 5. WordNet distribution analysis across POS
        var wnPos = GuessPosByWordNetDistribution(token);
        if (wnPos is not null)
            return CacheTokenWnPos(token, wnPos.Value);

        // 6. Fallback: if suffix suggests something, use it
        if (morphPos is not null)
            return CacheTokenWnPos(token, morphPos.Value);

        // 7. Final default: noun (most common POS in open‑class vocab)
        return CacheTokenWnPos(token, WnPos.Noun);
    }

    private WnPos CacheTokenWnPos(string token, WnPos pos)
    {
        _posCache[token] = pos;
        return pos;
    }

    public string StripPunctuation(string token)
    {
        int start = 0;
        int end = token.Length - 1;

        while (start <= end && char.IsPunctuation(token[start]))
            start++;
        while (end >= start && char.IsPunctuation(token[end]))
            end--;

        if (start > end) return string.Empty;
        return token.Substring(start, end - start + 1);
    }

    // -----------------------------
    //  Hard lexical lists
    // -----------------------------

    private readonly HashSet<string> _adverbLex =
        new(StringComparer.OrdinalIgnoreCase)
        {
            "very","quite","rather","almost","barely","hardly","nearly",
            "truly","really","simply","merely","highly","deeply","strongly"
        };

    private readonly HashSet<string> _adjectiveLex =
        new(StringComparer.OrdinalIgnoreCase)
        {
            "good","bad","great","small","large","big","little","major",
            "minor","primary","secondary","final","initial","central"
        };

    private readonly HashSet<string> _verbLex =
        new(StringComparer.OrdinalIgnoreCase)
        {
            "be","have","do","make","take","get","go","come","see","know",
            "think","say","use","work","give","find","tell","ask","try"
        };

    private static readonly HashSet<string> _nounLex =
        new(StringComparer.OrdinalIgnoreCase)
        {
            "time","person","year","way","day","thing","man","world","life",
            "hand","part","child","eye","woman","place","work","week","case"
        };

    public bool IsKnownAdverb(string t) => _adverbLex.Contains(t);
    public bool IsKnownAdjective(string t) => _adjectiveLex.Contains(t);
    public bool IsKnownVerb(string t) => _verbLex.Contains(t);
    public bool IsKnownNoun(string t) => _nounLex.Contains(t);

    // -----------------------------
    //  Morphological suffix rules
    // -----------------------------

    private WnPos? GuessPosBySuffix(string token)
    {
        var lower = token.ToLowerInvariant();

        // Adverbs
        if (lower.EndsWith("ly"))
            return WnPos.Adverb;

        // Adjectives
        if (lower.EndsWith("ous") ||
            lower.EndsWith("ive") ||
            lower.EndsWith("able") ||
            lower.EndsWith("ible") ||
            lower.EndsWith("al") ||
            lower.EndsWith("ic") ||
            lower.EndsWith("ish") ||
            lower.EndsWith("less") ||
            lower.EndsWith("ful"))
            return WnPos.Adjective;

        // Verbs (gerunds / participles / infinitive‑like)
        if (lower.EndsWith("ing") ||
            lower.EndsWith("ed") ||
            lower.EndsWith("en") ||
            lower.EndsWith("ify") ||
            lower.EndsWith("ise") ||
            lower.EndsWith("ize"))
            return WnPos.Verb;

        // Nouns (common derivational endings)
        if (lower.EndsWith("tion") ||
            lower.EndsWith("sion") ||
            lower.EndsWith("ment") ||
            lower.EndsWith("ness") ||
            lower.EndsWith("hood") ||
            lower.EndsWith("ship") ||
            lower.EndsWith("ism") ||
            lower.EndsWith("ist") ||
            lower.EndsWith("ity") ||
            lower.EndsWith("ment") ||
            lower.EndsWith("ance") ||
            lower.EndsWith("ence"))
            return WnPos.Noun;

        return null;
    }

    // -----------------------------
    //  WordNet‑based analysis
    // -----------------------------

    public bool HasWordNetEntry(string lemma, WnPos pos)
    {
        return WordNet.LookupAllForms(lemma, pos).Any();
    }

    public WnPos? GuessPosByWordNetDistribution(string lemma)
    {
        var counts = new Dictionary<WnPos, int>();

        void Count(WnPos pos)
        {
            var syns = WordNet.LookupAllForms(lemma, pos);
            int c = 0;
            foreach (var s in syns)
                c++;
            if (c > 0)
                counts[pos] = c;
        }

        Count(WnPos.Noun);
        Count(WnPos.Verb);
        Count(WnPos.Adjective);
        Count(WnPos.Adverb);

        if (counts.Count == 0)
            return null;

        // Prefer the POS with the highest synset count
        var best = counts
            .OrderByDescending(kv => kv.Value)
            .First().Key;

        return best;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public LatentVector RandomUnitVector()
    {
        LatentVector v = LatentVector.RandomUnit();
        v.NormalizeInPlace();
        return v;
    }

    public LatentVector DriftLinear(LatentVector v) => v;

    public LatentVector DriftExponential(LatentVector v)
    {
        v.MultiplyInPlace(1.5);
        return v;
    }


    private LatentVector DriftChaotic(LatentVector v)
    {
        return RandomUnitVector().MultiplyInPlace(0.5).AddInPlace(v);
    }

    public LatentVector DriftAnchored(LatentVector v)
    {
        return v.MultiplyInPlace(0.5);
    }

    // ---------------------------
    // Gloss retrieval + embedding
    // ---------------------------

    private readonly object _glossCacheLock = new();
    private readonly Dictionary<LemmaPosPair, string> _glossCache
        = new(new LemmaPosPair.Comparer());

    private readonly object _rngLock = new();
    private readonly Random _rng = new();

    public string GetGlossForLemma(string lemma, WnPos pos)
    {
        if (string.IsNullOrWhiteSpace(lemma))
            return string.Empty;

        lemma = lemma.Trim().ToLowerInvariant();

        var key = new LemmaPosPair(lemma, pos);
        if (_glossCache.TryGetValue(key, out var cached))
            return cached;

        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
        {
            lock (_glossCacheLock)
                _glossCache[key] = string.Empty;
            return string.Empty;
        }

        // Prefer highest tag count (most frequent sense), then most pointers, then first.
        var best = synsets
            .OrderByDescending(s => s.TagCount)
            .ThenByDescending(s => s.Pointers.Count)
            .First();

        var gloss = best.Gloss ?? string.Empty;

        lock (_glossCacheLock)
            _glossCache[key] = gloss;

        return gloss;
    }


    public LatentVector EmbedGloss(string lemma)
    {
        if (string.IsNullOrWhiteSpace(lemma))
            return LatentVector.Zero;

        var pos = GuessPos(lemma);

        var gloss = GetGlossForLemma(lemma, pos);

        if (string.IsNullOrWhiteSpace(gloss))
            gloss = lemma;

        return EmbedText(gloss);
    }



    private LatentVector ProjectToGlossSpace(LatentVector v)
    => v.AddInPlace(EmbedGloss("definition meaning description")).DivideInPlace(2.0);

    private LatentVector HybridAverage(LatentVector v)
        => v.AddInPlace(EmbedGloss("concept")).DivideInPlace(2.0);

    private LatentVector HybridWeighted(LatentVector v)
        => v.MultiplyInPlace(0.7).AddInPlace(EmbedGloss("concept").MultiplyInPlace(0.3));

    private LatentVector ComplexPhase(LatentVector v)
        => LatentVector.SemanticPhaseShift(v, Math.PI / 4).Real;

    private LatentVector PhaseShift(LatentVector v, double angle)
        => LatentVector.SemanticPhaseShift(v, angle).Real;


    /// <summary>
    /// Computes a semantic direction vector based on the ExpansionConfig.
    /// This is used for SemanticDirection, Drift, and Style steering.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public unsafe LatentVector GetDirectionVector(ExpansionConfig cfg)
    {
        // 1. Base direction from SemanticDirection
        LatentVector dir = cfg.SemanticDirection switch
        {
            SemanticDirection.None => LatentVector.Zero,
            SemanticDirection.Technical => EmbedText("technical scientific engineering specification algorithmic"),
            SemanticDirection.Poetic => EmbedText("poetic lyrical metaphor imagery aesthetic delicate"),
            SemanticDirection.Gothic => EmbedText("gothic shadow cathedral crypt nocturnal brooding"),
            SemanticDirection.Academic => EmbedText("academic scholarly formal rigorous theoretical"),
            SemanticDirection.Legalistic => EmbedText("legal statute contractual binding procedural"),
            SemanticDirection.Mathematical => EmbedText("mathematical abstract algebraic geometric analytic"),
            SemanticDirection.Biological => EmbedText("biological cellular organism genetic metabolic"),
            SemanticDirection.Mystical => EmbedText("mystical arcane esoteric transcendental occult"),
            SemanticDirection.Mechanical => EmbedText("mechanical industrial gear torque machinery"),
            SemanticDirection.Abstract => EmbedText("abstract conceptual intangible theoretical"),
            SemanticDirection.Concrete => EmbedText("concrete physical tangible material real"),
            _ => LatentVector.Zero
        };

        // 2. Normalize base direction
        dir.NormalizeInPlace();

        // 3. Apply SemanticIntensity (scales magnitude)
        double intensity = cfg.SemanticIntensity switch
        {
            SemanticIntensity.Minimal => 0.10,
            SemanticIntensity.Light => 0.25,
            SemanticIntensity.Moderate => 0.50,
            SemanticIntensity.Strong => 0.85,
            SemanticIntensity.Extreme => 1.25,
            _ => 0.50
        };
        dir.MultiplyInPlace(intensity);



        // 6. Apply DriftMode (temporal evolution of direction)
        dir = cfg.DriftMode switch
        {
            ConceptualDriftMode.Linear => DriftLinear(dir),
            ConceptualDriftMode.Exponential => DriftExponential(dir),
            ConceptualDriftMode.Oscillating => DriftOscillating(dir, dir),
            ConceptualDriftMode.Chaotic => DriftChaotic(dir),
            ConceptualDriftMode.Anchored => DriftAnchored(dir),
            _ => dir
        };

        // 7. Apply EmbeddingSpaceMode (project into alternate manifold)
        dir = cfg.EmbeddingSpace switch
        {
            EmbeddingSpaceMode.WordNetGloss => ProjectToGlossSpace(dir),
            EmbeddingSpaceMode.HybridAverage => HybridAverage(dir),
            EmbeddingSpaceMode.HybridWeighted => HybridWeighted(dir),
            EmbeddingSpaceMode.ComplexSpace => ComplexPhase(dir),
            EmbeddingSpaceMode.PhaseShifted => PhaseShift(dir, Math.PI / 3),
            EmbeddingSpaceMode.Diffused => LatentVector.SemanticDiffuse(dir, alpha: 0.05, steps: 2),
            _ => dir
        };
        // 9. Final normalization
        dir.NormalizeInPlace();

        return dir;
    }

    public List<string> ExpandToken(string token, ExpansionConfig cfg)
    {
        if (DebugMode)
        {
            $"{DebugUtil.GetMemberName()}({token},{cfg})".OutputDebug();
        }
        // 1. Get lexical + semantic candidates
        var lexical = GetLexicalCandidates(token, cfg);

        //var semantic = GetSemanticNeighbors(token, cfg.TokenNeighbors, cfg.Richness);
        var semantic = GetSemanticNeighbors(
            token,
            cfg.TokenNeighbors,
            10
        );


        var all = lexical.Concat(semantic).Distinct().ToList();

        // 2. Score each candidate
        var scored = new List<(string w, double score)>();

        var tokenVec = Model.EmbedSentence(token);
        tokenVec.NormalizeInPlace();

        var direction = GetDirectionVector(cfg);
        direction.NormalizeInPlace();

        foreach (var w in all)
        {
            if (IsTooSimilar(token, w) || !IsCleanCandidate(w)) continue;

            RememberStem(w);

            var vec = Model.EmbedSentence(w);
            vec.NormalizeInPlace();

            double alignment = LatentVector.Cosine(vec, direction);
            double coherence = LatentVector.Cosine(vec, tokenVec);
            double rarity = ScoreRarity(w, cfg);
            double diversity = ScoreDiversity(w);

            double score =
                alignment * 0.3 +
                coherence * 0.5 +
                rarity * 0.1 +
                diversity * 0.1;

            scored.Add((w, score));
        }

        // 3. Sort by score
        return scored
            .OrderByDescending(x => x.score)
            .Take(cfg.MaxTokenNeighbors)
            .Select(x => x.w)
            .ToList();
    }

    public static bool IsTooSimilar(string a, string b)
    {
        a = a.ToLowerInvariant();
        b = b.ToLowerInvariant();

        if (a == b) return true;

        // Same stem → reject
        if (GetStem(a) == GetStem(b))
            return true;

        // Very small edit distance → reject
        if (LevenshteinDistance(a, b) <= 2)
            return true;

        // Prefix / suffix echo → reject
        if (a.StartsWith(b) || b.StartsWith(a))
            return true;

        // High-overlap substring → reject
        int overlap = LongestCommonSubstring(a, b);
        if (overlap >= Math.Min(a.Length, b.Length) - 2)
            return true;

        return false;
    }



    public static int LongestCommonSubstring(string a, string b)
    {
        if (string.IsNullOrEmpty(a) || string.IsNullOrEmpty(b))
            return 0;

        int n = a.Length;
        int m = b.Length;

        var prev = new int[m + 1];
        var curr = new int[m + 1];

        int max = 0;

        for (int i = 1; i <= n; i++)
        {
            char ai = a[i - 1];

            for (int j = 1; j <= m; j++)
            {
                if (ai == b[j - 1])
                {
                    curr[j] = prev[j - 1] + 1;
                    if (curr[j] > max)
                        max = curr[j];
                }
                else
                {
                    curr[j] = 0;
                }
            }

            // swap rows
            (prev, curr) = (curr, prev);
        }

        return max;
    }


    public static int LevenshteinDistance(string a, string b)
    {
        if (string.IsNullOrEmpty(a))
            return b?.Length ?? 0;
        if (string.IsNullOrEmpty(b))
            return a.Length;

        int n = a.Length;
        int m = b.Length;

        // Swap to ensure n <= m for better cache behavior
        if (n > m)
        {
            (a, b) = (b, a);
            (n, m) = (m, n);
        }

        var prev = new int[n + 1];
        var curr = new int[n + 1];

        for (int i = 0; i <= n; i++)
            prev[i] = i;

        for (int j = 1; j <= m; j++)
        {
            curr[0] = j;
            char bj = b[j - 1];

            for (int i = 1; i <= n; i++)
            {
                int cost = a[i - 1] == bj ? 0 : 1;

                curr[i] = Math.Min(
                    Math.Min(
                        prev[i] + 1,      // deletion
                        curr[i - 1] + 1), // insertion
                    prev[i - 1] + cost  // substitution
                );
            }

            // swap rows
            (prev, curr) = (curr, prev);
        }

        return prev[n];
    }


    public static bool IsEmbeddingDuplicate(LatentVector a, LatentVector b)
    {
        double sim = LatentVector.Cosine(a, b);
        return sim > 0.92; // threshold tuned for Dolma
    }

    public static bool IsCleanCandidate(string w)
    {
        if (string.IsNullOrWhiteSpace(w)) return false;
        if (w.Length < 3) return false;
        if (!w.All(c=> char.IsLetter(c) || c == '-' || c == '_' || c == ' ')) return false;
        if (IsStopword(w)) return false;
        return true;
    }

    private double ScoreRarity(string w, ExpansionConfig cfg)
    {
        double f = GetFrequency(w);

        return cfg.RarityPreference switch
        {
            RarityPreference.None => 1.0,
            RarityPreference.Common => f,
            RarityPreference.Uncommon => 1.0 / (f + 1),
            RarityPreference.Rare => 1.0 / (f + 0.5),
            RarityPreference.ExtremelyRare => 1.0 / (f + 0.1),
            RarityPreference.Obscure => 1.0 / (f + 0.01),
            _ => 1.0
        };

    }

    public double ScoreDiversity(string w)
    {
        string stem = GetStem(w);
        if (_recentStems.Contains(stem))
            return 0.0;

        return 1.0;
    }
    public void AddIfClean(HashSet<string> set, string w)
    {
        if (string.IsNullOrWhiteSpace(w)) return;
        if (w.Length < 3) return;
        if (w.Contains('_')) return;          // remove multiword lemmas
        if (!w.All(char.IsLetter)) return;    // remove punctuation, numbers
        if (IsStopword(w)) return;
        if (IsRecentlyUsed(w)) return;

        set.Add(w);
    }

    private bool MatchesRarity(string w, ExpansionConfig cfg)
    {
        double f = GetFrequency(w);

        return cfg.RarityPreference switch
        {
            RarityPreference.Common => f > 10,
            RarityPreference.Uncommon => f is > 2 and <= 10,
            RarityPreference.Rare => f is > 0.5 and <= 2,
            RarityPreference.ExtremelyRare => f is > 0.1 and <= 0.5,
            RarityPreference.Obscure => f <= 0.1,
            _ => true
        };
    }

    public static string GetStem(string s)
    {
        if (string.IsNullOrWhiteSpace(s))
            return string.Empty;

        s = s.ToLowerInvariant();

        // Very short words: return as-is
        if (s.Length <= 3)
            return s;

        // Common English suffixes (ordered longest → shortest)
        // This is tuned for semantic expansion, not linguistic purity.
        ReadOnlySpan<string> suffixes = new string[]
        {
            "ization","ational","fulness","ousness","iveness","tional",
            "biliti","lessli","entli","ation","alism","aliti","ousli",
            "iviti","fulli","enci","anci","izer","ator","alli","bli",
            "ogi","li","ing","ed","ly","es","s"
        };

        foreach (var suf in suffixes)
        {
            if (s.EndsWith(suf, StringComparison.Ordinal) &&
                s.Length > suf.Length + 2)
            {
                return s.Substring(0, s.Length - suf.Length);
            }
        }

        return s;
    }
    public string GetLemma(string token)
    {
        if (string.IsNullOrWhiteSpace(token))
            return string.Empty;

        // Normalize
        token = NormalizeHyphens(token)
            .Trim()
            .ToLowerInvariant();

        token = StripPunctuation(token);

        if (token.Length == 0)
            return string.Empty;

        // Try POS in order of likelihood
        var posOrder = new[]
        {
        WnPos.Noun,
        WnPos.Adjective,
        WnPos.Verb,
        WnPos.Adverb
    };

        string bestLemma = null;
        double bestScore = double.NegativeInfinity;

        foreach (var pos in posOrder)
        {
            var synsets = WordNet.LookupAllForms(token, pos);
            if (synsets == null)
                continue;

            foreach (var syn in synsets)
            {
                foreach (var w in syn.Words)
                {
                    if (string.IsNullOrWhiteSpace(w))
                        continue;

                    string lemma = w.ToLowerInvariant();

                    // Reject garbage
                    if (!lemma.All(c => char.IsLetter(c) || c == '-'))
                        continue;

                    // Score lemma quality
                    double score = ScoreLemmaCandidate(token, lemma, pos);

                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestLemma = lemma;
                    }
                }
            }
        }

        // If we found a good lemma, return it
        if (bestLemma != null)
            return bestLemma;

        // Fallback: morphological normalization
        return GetStem(token);
    }

    public double ScoreLemmaCandidate(string token, string lemma, WnPos pos)
    {
        double score = 0;

        // Prefer lemmas close to the token
        int edit = LevenshteinDistance(token, lemma);
        score -= edit * 0.5;

        // Prefer shorter lemmas (canonical)
        score -= lemma.Length * 0.05;

        // Prefer nouns > adjectives > verbs > adverbs
        score += pos switch
        {
            WnPos.Noun => 1.0,
            WnPos.Adjective => 0.8,
            WnPos.Verb => 0.6,
            WnPos.Adverb => 0.4,
            _ => 0.0
        };

        // Prefer lemmas with higher WordNet frequency
        score += GetFrequency(lemma) * 0.1;

        return score;
    }

    public List<string> GetLexicalCandidates(string token, ExpansionConfig cfg)
    {
        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        var pos = GuessPos(token);
        if (pos == WnPos.NotSet)
            return new List<string>();

        // 1. Synonyms
        if (cfg.RelationMode is SemanticRelationMode.Synonym or SemanticRelationMode.AllRelations)
            foreach (var w in GetWordNetSynonyms(token, pos))
                AddIfClean(results, w);

        // 2. Hypernyms
        if (cfg.RelationMode is SemanticRelationMode.Hypernym or SemanticRelationMode.AllRelations)
            foreach (var w in GetWordNetHypernyms(token, pos))
                AddIfClean(results, w);

        // 3. Hyponyms
        if (cfg.RelationMode is SemanticRelationMode.Hyponym or SemanticRelationMode.AllRelations)
            foreach (var w in GetWordNetHyponyms(token, pos))
                AddIfClean(results, w);

        // 4. Meronyms
        if (cfg.RelationMode is SemanticRelationMode.Meronym or SemanticRelationMode.AllRelations)
            foreach (var w in GetWordNetMeronyms(token, pos))
                AddIfClean(results, w);

        // 5. Holonyms
        if (cfg.RelationMode is SemanticRelationMode.Holonym or SemanticRelationMode.AllRelations)
            foreach (var w in GetWordNetHolonyms(token, pos))
                AddIfClean(results, w);

        // 6. Coordinate terms
        if (cfg.RelationMode is SemanticRelationMode.Coordinate or SemanticRelationMode.AllRelations)
            foreach (var w in GetWordNetCoordinateTerms(token, pos))
                AddIfClean(results, w);

        // 7. Derivational forms
        if (cfg.MorphologyMode is MorphologyMode.DerivationalForms or MorphologyMode.Nominalization or MorphologyMode.Verbalization)
            foreach (var w in GetWordNetDerivationalForms(token, pos))
            {
                AddIfClean(results, w);
            }


        // 8. POS‑specific morphology
        if (cfg.MorphologyMode == MorphologyMode.LemmaOnly)
            results.Add(GetLemma(token));

        // 9. Rarity filtering
        if (cfg.RarityPreference != RarityPreference.None)
            results = results
                .Where(w => MatchesRarity(w, cfg))
                .ToHashSet(StringComparer.OrdinalIgnoreCase);

        var related = GetWordRelated(token, pos);
        foreach (var item in related)
        {
            if (!results.Contains(item, StringComparer.OrdinalIgnoreCase))
            {
                if (!IsTooSimilar(token, item))
                {
                    results.Add(item);
                }
            }
        }

        // 10. Diversity filtering
        results = results
            .Where(w => !IsRecentlyUsed(w))
            .ToHashSet(StringComparer.OrdinalIgnoreCase);

        // Remember stems for future diversity
        foreach (var w in results)
            RememberStem(w);

        return results.ToList();
    }

    // Diversity memory: prevents repeated stems across expansions
    private readonly Queue<string> _recentStems = new();
    private const int MaxRecentStems = 64;

    public void RememberStem(string w)
    {
        string stem = GetStem(w);

        if (_recentStems.Contains(stem))
            return;

        _recentStems.Enqueue(stem);

        if (_recentStems.Count > MaxRecentStems)
            _recentStems.Dequeue();
    }

    public bool IsRecentlyUsed(string w)
    {
        string stem = GetStem(w);
        return _recentStems.Contains(stem);
    }

    /// <summary>
    /// Returns true if lemma is in the bottom ~20% of frequency.
    /// </summary>
    public bool IsRare(string lemma)
    {
        double f = GetFrequency(lemma);
        return f < 5.0; // empirically tuned threshold
    }

    /// <summary>
    /// Returns true if lemma is in the bottom ~5% of frequency.
    /// </summary>
    public bool IsExtremelyRare(string lemma)
    {
        double f = GetFrequency(lemma);
        return f < 1.0;
    }



    // ---------------------------------------------
    // Frequency Cache (thread-safe, deterministic)
    // ---------------------------------------------
    private readonly object _freqLock = new();
    private readonly Dictionary<string, double> _frequencyCache =
        new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Computes a frequency score for a lemma using:
    /// - WordNet TagCount (primary)
    /// - Gloss length (secondary)
    /// - Semantic distance from lemma (optional)
    /// </summary>
    public double GetFrequency(string lemma)
    {
        if (string.IsNullOrWhiteSpace(lemma))
            return 0.0;

        lemma = lemma.Trim().ToLowerInvariant();

        if (_frequencyCache.TryGetValue(lemma, out double cached))
            return cached;

        // Guess POS
        var pos = GuessPos(lemma);

        // Lookup synsets
        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
        {
            lock (_freqLock)
                _frequencyCache[lemma] = 0.0;
            return 0.0;
        }

        // 1. TagCount (higher = more common)
        double tagScore = synsets.Sum(s => s.TagCount);

        // 2. Gloss length (longer glosses often correlate with rarer senses)
        double glossScore = synsets.Sum(s => (s.Gloss?.Length ?? 0));

        // 3. Semantic centrality (optional but stable)
        LatentVector lemmaVec = Model.EmbedSentence(lemma);
        lemmaVec.NormalizeInPlace();

        double semanticScore = 0.0;
        foreach (var syn in synsets)
        {
            if (string.IsNullOrWhiteSpace(syn.Gloss))
                continue;

            var glossVec = Model.EmbedSentence(syn.Gloss);
            glossVec.NormalizeInPlace();

            double cos = LatentVector.Cosine(lemmaVec, glossVec);
            semanticScore += cos; // higher = more common
        }

        // Final frequency score
        double freq =
            (tagScore * 1.0) +
            (semanticScore * 0.5) -
            (glossScore * 0.01);

        if (freq < 0) freq = 0;

        lock (_freqLock)
            _frequencyCache[lemma] = freq;

        return freq;
    }



    public List<string> GetWordNetMeronyms(string lemma, WnPos pos)
    {
        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
            return new List<string>();

        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in synsets)
        {
            foreach (var ptr in syn.Pointers)
            {
                if (ptr.Symbol == WnPtr.PartMeronym.ToSymbol() ||
                    ptr.Symbol == WnPtr.MemberMeronym.ToSymbol() ||
                    ptr.Symbol == WnPtr.SubstanceMeronym.ToSymbol())
                {
                    var target = WordNet.GetSynset(ptr.TargetOffset, ptr.TargetPos);

                    foreach (var w in target.Words)
                    {
                        if (!w.EqualsEx(lemma) && !IsTooSimilar(w, lemma) && !results.Contains(w, StringComparer.OrdinalIgnoreCase))
                        {
                            results.Add(w);
                        }
                    }
                }
            }
        }

        return results.ToList();
    }

    public List<string> GetWordNetHolonyms(string lemma, WnPos pos)
    {
        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
            return new List<string>();

        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in synsets)
        {
            foreach (var ptr in syn.Pointers)
            {
                if (ptr.Symbol == WnPtr.PartHolonym.ToSymbol() ||
                    ptr.Symbol == WnPtr.MemberHolonym.ToSymbol() ||
                    ptr.Symbol == WnPtr.SubstanceHolonym.ToSymbol())
                {
                    var target = WordNet.GetSynset(ptr.TargetOffset, ptr.TargetPos);

                    foreach (var w in target.Words)
                    {
                        if (!w.EqualsEx(lemma) && !IsTooSimilar(w, lemma) && !results.Contains(w, StringComparer.OrdinalIgnoreCase))
                        {
                            results.Add(w);
                        }
                    }
                }
            }
        }

        return results.ToList();
    }

    public List<string> GetWordNetCoordinateTerms(string lemma, WnPos pos)
    {
        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
            return new List<string>();

        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in synsets)
        {
            // Step 1: find hypernyms
            foreach (var ptr in syn.Pointers)
            {
                if (ptr.Symbol == WnPtr.Hypernym.ToSymbol())
                {
                    var hyper = WordNet.GetSynset(ptr.TargetOffset, ptr.TargetPos);

                    // Step 2: find hyponyms of that hypernym (siblings)
                    foreach (var hptr in hyper.Pointers)
                    {
                        if (hptr.Symbol == WnPtr.Hyponym.ToSymbol())
                        {
                            var sibling = WordNet.GetSynset(hptr.TargetOffset, hptr.TargetPos);

                            foreach (var w in sibling.Words)
                            {
                                if (!w.EqualsEx(lemma) && !IsTooSimilar(w, lemma) && !results.Contains(w, StringComparer.OrdinalIgnoreCase))
                                {
                                    results.Add(w);
                                }
                            }
                        }
                    }
                }
                else if (ptr.Symbol == WnPtr.SimilarTo.ToSymbol())
                {
                    var hyper = WordNet.GetSynset(ptr.TargetOffset, ptr.TargetPos);

                    // Step 2: find hyponyms of that hypernym (siblings)
                    foreach (var hptr in hyper.Pointers)
                    {
                        if (hptr.Symbol == WnPtr.SimilarTo.ToSymbol())
                        {
                            var sibling = WordNet.GetSynset(hptr.TargetOffset, hptr.TargetPos);

                            foreach (var w in sibling.Words)
                            {
                                if (!w.EqualsEx(lemma) && !IsTooSimilar(w, lemma) && !results.Contains(w, StringComparer.OrdinalIgnoreCase))
                                {
                                    results.Add(w);
                                }
                            }
                        }
                    }
                }
            }
        }

        return results.ToList();
    }

    public List<string> GetWordNetDerivationalForms(string lemma, WnPos pos)
    {
        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
            return new List<string>();

        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in synsets)
        {
            foreach (var ptr in syn.Pointers)
            {
                if (ptr.Symbol == WnPtr.Derivational.ToSymbol())
                {
                    var target = WordNet.GetSynset(ptr.TargetOffset, ptr.TargetPos);

                    foreach (var w in target.Words)
                    {
                        if (!w.EqualsEx(lemma) && !IsTooSimilar(w, lemma) && !results.Contains(w, StringComparer.OrdinalIgnoreCase))
                        {
                            results.Add(w);
                        }
                    }
                }
            }
        }

        return results.ToList();
    }


    // ------------------------------------------------------------
    //  ANTONYMS
    // ------------------------------------------------------------
    public List<string> GetWordNetAntonyms(string lemma, WnPos pos)
    {
        var synsets = WordNet.LookupAllForms(lemma, pos).ToList();
        if (synsets.Count == 0)
            return new List<string>();

        var results = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var syn in synsets)
        {
            foreach (var ptr in syn.Pointers)
            {
                if (ptr.Symbol == WnPtr.Antonym.ToSymbol())
                {
                    var target = WordNet.GetSynset(ptr.TargetOffset, ptr.TargetPos);

                    foreach (var w in target.Words)
                    {
                        if (!w.EqualsEx(lemma) && !IsTooSimilar(w, lemma) && !results.Contains(w, StringComparer.OrdinalIgnoreCase))
                        {
                            results.Add(w);
                        }
                    }
                }
            }
        }

        return results.ToList();
    }
    public static LatentVector DriftOscillating(LatentVector v, LatentVector basis)
    {
        var delta = LatentVector.Scale(basis, 0.5);
        double factor = Math.Sin(Environment.TickCount * 0.001) * 0.5 + 1.0;
        return v.AddInPlace(delta.MultiplyInPlace(factor)).NormalizeInPlace();
    }

    public List<string> GetSemanticNeighbors(string token, int tokenNeighbors, int maxOut)
    {
        if (DebugMode)
        {
            $"{DebugUtil.GetMemberName()}({token},{tokenNeighbors},{maxOut})".OutputDebug();
        }


        var hits = SemanticSearchText(token, tokenNeighbors);

        if (DebugMode)
        {
            $"{DebugUtil.GetMemberName()}({token},{tokenNeighbors},{maxOut}) hits: {hits.Count}".OutputDebug();
        }

        return hits
            .Select(h => h.Id)
            .Where(id => id != null && !id.EqualsEx(token) && !IsTooSimilar(id, token))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Take(maxOut)
            .ToList();
    }


    private static readonly HashSet<string> _stopwords =
    new(StringComparer.OrdinalIgnoreCase)
    {
        "the","a","an","and","or","but","if","then","else","when","while",
        "of","in","on","at","to","for","from","with","by","as","is","are",
        "was","were","be","been","being","that","this","those","these",
        "it","its","it's","i","you","he","she","they","them","we","us",
        "do","does","did","not","so","such","than","too","very"
    };

    public static bool IsStopword(string token)
    {
        if (string.IsNullOrWhiteSpace(token))
            return true;

        return _stopwords.Contains(token);
    }
    public bool ShareStem(string a, string b)
    {
        if (string.IsNullOrWhiteSpace(a) || string.IsNullOrWhiteSpace(b))
            return false;

        a = a.ToLowerInvariant();
        b = b.ToLowerInvariant();

        return GetStem(a) == GetStem(b);
    }



    #region Complex Phase Binding & Subspaces


    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe LatentVectorComplex SemanticBind(string a, string b)
    {
        var za = new LatentVectorComplex(EmbedText(a), new LatentVector());
        var zb = new LatentVectorComplex(EmbedText(b), new LatentVector());

        var result = LatentVectorComplex.ComplexMultiply(za, zb);
        za.Dispose(); zb.Dispose();
        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public unsafe LatentVectorComplex SemanticUnbind(LatentVectorComplex bound, string b)
    {
        var zb = new LatentVectorComplex(new LatentVector(EmbedText(b)), new LatentVector());
        var result = LatentVectorComplex.ComplexProduct(bound, zb);
        zb.Dispose();
        return result;
    }

    #endregion

    #region Geodesic Paths & Linear Projections
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public unsafe IEnumerable<LatentVector> SemanticGeodesic(string a, string b, int steps)
    {
        VectorBufferPointer pA;
        VectorBufferPointer pB;
        unsafe
        {
            pA = LatentManifoldOperators.EmbedTextProvider(a);
            pB = LatentManifoldOperators.EmbedTextProvider(b);
        }
        double stepRecip = 1.0 / steps;

        for (int step = 0; step <= steps; step++)
        {
            double t = step * stepRecip;
            var r = new LatentVector(); // Allocation remains safe and 64-byte aligned
            unsafe
            {
                // Delegate vectorization logic to an isolated unsafe execution block
                LatentVector.ComputeGeodesicStepInternal(pA, pB, r.Ptr, t);
            }
            r.NormalizeInPlace();
            yield return r;
        }
    }


    #endregion

    #region Topology Operators & Field Flow Dynamics

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public unsafe double SemanticDirectionalDerivative(string text, string direction, double eps = 1e-3)
    {
        using var v = new LatentVector(LatentManifoldOperators.EmbedTextProvider(text));
        using var d = new LatentVector(LatentManifoldOperators.EmbedTextProvider(direction)).NormalizeInPlace();

        using var stepVec = LatentVector.Scale(d, eps);
        using var vPlus = LatentVector.Add(v, stepVec);
        using var vMinus = LatentVector.Sub(v, stepVec);

        double fPlus = LatentVector.Cosine(vPlus, v);
        double fMinus = LatentVector.Cosine(vMinus, v);

        return (fPlus - fMinus) / (2.0 * eps);
    }

    #endregion


    private static readonly char[] Hyphens =
    {
        '\u2010', // hyphen
        '\u2011', // non-breaking hyphen
        '\u2012', // figure dash
        '\u2013', // en dash
        '\u2014', // em dash
        '\u2212'  // minus sign
    };

    public static string NormalizeHyphens(string s)
    {
        foreach (var h in Hyphens)
            s = s.Replace(h, '-');
        return s;
    }

    public static bool DebugMode = true;

    public string SemanticExpandText(string text, ExpansionConfig cfg)
    {
        if (text.EqualsEx("explore semantic relations"))
        {
        }
        if (DebugMode)
        {
            $"{DebugUtil.GetMemberName()}({text},{cfg})".OutputDebug();
        }

        cfg = cfg == null ? new ExpansionConfig() : cfg;

        var tokens = WordNet.SplitWords(text).ToList();

        var rng = new Random();

        List<int> skipIndex = new();
        for (int e = 0; e < Math.Max(2, tokens.Count / 2); e++)
        {
            var candidateIndices = Enumerable
                .Range(0, tokens.Count)
                .Where(i =>
                    !skipIndex.Contains(i) &&
                    tokens[i].Length >= cfg.MinTokenLength &&
                    !IsStopword(tokens[i]))
                .ToList();

            if (candidateIndices.Count == 0)
                return text;

            int idx = SelectBestToken(tokens, candidateIndices, cfg);
            string token = tokens[idx];

            var neighbors = ExpandToken(token, cfg);

            ($"Expanded Token: {token} - neighbors: " + string.Join(", ", neighbors)).OutputDebug();

            if (neighbors.Count == 0)
            {
                skipIndex.Add(idx);
                continue;
            }

            var before = tokens[idx];
            tokens[idx] = ApplySyntacticPlacement(token, neighbors, cfg);


            ($"ApplySyntacticPlacement: {before}={tokens[idx]}").OutputDebug();

            string expansion = string.Join(" ", neighbors);
            var beforeExpansion = tokens[idx];

            tokens[idx] = cfg.Placement switch
            {
                ExpansionPlacement.Inline => $"{token} {expansion}",
                ExpansionPlacement.Prepend => $"{expansion} {token}",
                ExpansionPlacement.Parenthetical => $"{token} ({expansion})",
                ExpansionPlacement.CommaSeparated => $"{token}, {expansion}",
                ExpansionPlacement.MultiPhrase => $"{token} — {expansion}",
                _ => $"{token} {expansion}"
            };



            ($"Expansion: {beforeExpansion}={tokens[idx]}").OutputDebug();
        }

        var ret = string.Join(" ", tokens.Select(x =>
            x.Replace('\u2011', '-').Replace("\\u2011", "-")));


        ($"SemanticExpandText: {ret}").OutputDebug();

        return ret;
    }

    public bool IsRealWord(string w)
    {
        if (string.IsNullOrWhiteSpace(w))
            return false;

        // Normalize hyphens and lowercase
        w = NormalizeHyphens(w).ToLowerInvariant();

        // Strip hyphens for lookup (WordNet does not store hyphenated lemmas)
        string lookup = w;

        if (lookup.Length < 3)
            return false;

        // Try all POS categories
        foreach (var pos in new[] { WnPos.Noun, WnPos.Verb, WnPos.Adjective, WnPos.Adverb })
        {
            var syns = WordNet.LookupAllForms(lookup, pos);
            if (syns != null && syns.Any())
                return true;
        }
        lookup = w.Replace("-", "");

        // Try all POS categories
        foreach (var pos in new[] { WnPos.Noun, WnPos.Verb, WnPos.Adjective, WnPos.Adverb })
        {
            var syns = WordNet.LookupAllForms(lookup, pos);
            if (syns != null && syns.Any())
                return true;
        }
        return false;
    }


    public double ScoreWordSubstrings(string token)
    {
        if (string.IsNullOrWhiteSpace(token))
            return 0;

        token = NormalizeHyphens(token).ToLowerInvariant();

        int n = token.Length;
        if (n < 3)
            return 0;

        // Maximum possible substrings of length >= 3
        double maxPossible = (n * (n - 1) / 2.0) - (2 * (n - 2));

        var found = new HashSet<string>();

        for (int i = 0; i < n; i++)
        {
            for (int j = i + 3; j <= n; j++)
            {
                string sub = token.Substring(i, j - i);

                // Allow hyphens, but not at edges
                if (sub[0] == '-' || sub[^1] == '-')
                    continue;

                // Only letters or hyphens
                if (!sub.All(c => char.IsLetter(c) || c == '-'))
                    continue;

                if (IsRealWord(sub) || (sub.Contains('-') && IsRealWord(sub.Replace("-", ""))))
                    found.Add(sub);
            }
        }

        double score = found.Count / maxPossible;
        if (score > 1.0) score = 1.0;
        if (score < 0.0) score = 0.0;

        return score;
    }
    public string ApplySyntacticPlacement(string token, List<string> neighbors, ExpansionConfig cfg)
    {
        var pos = GuessPos(token);

        // Adjectives before nouns
        if (pos == WnPos.Noun)
        {
            var adjs = neighbors.Where(w => GuessPos(w) == WnPos.Adjective).ToList();
            if (adjs.Count > 0)
                return $"{string.Join(" ", adjs)} {token}";
        }

        // Adverbs before verbs/adjectives
        if (pos == WnPos.Verb || pos == WnPos.Adjective)
        {
            var advs = neighbors.Where(w => GuessPos(w) == WnPos.Adverb).ToList();
            if (advs.Count > 0)
                return $"{string.Join(" ", advs)} {token}";
        }

        // Default: use your existing placement
        string expansion = string.Join(" ", neighbors);

        return cfg.Placement switch
        {
            ExpansionPlacement.Inline => $"{token} {expansion}",
            ExpansionPlacement.Prepend => $"{expansion} {token}",
            ExpansionPlacement.Parenthetical => $"{token} ({expansion})",
            ExpansionPlacement.CommaSeparated => $"{token}, {expansion}",
            ExpansionPlacement.MultiPhrase => $"{token} — {expansion}",
            _ => $"{token} {expansion}"
        };
    }

    public int SelectBestToken(List<string> tokens, List<int> candidates, ExpansionConfig cfg)
    {
        // Precompute direction vector once
        var direction = GetDirectionVector(cfg);
        direction.NormalizeInPlace();

        var bestScore = double.NegativeInfinity;
        int bestIndex = candidates[0];

        foreach (int i in candidates)
        {
            string tok = tokens[i];

            // 1. Embed token
            var vec = Model.EmbedSentence(tok);
            vec.NormalizeInPlace();

            // 2. Semantic alignment score
            double alignment = 0.5 + 0.5 * LatentVector.Cosine(vec, direction);
            alignment += ScoreDiversity(tok);
            alignment /= 2.0;
            // 3. Information density (longer words, more content)
            double info = ScoreWordSubstrings(tok);

            // 4. Rarity preference
            double rarity = cfg.RarityPreference switch
            {
                RarityPreference.Common => GetFrequency(tok),
                RarityPreference.Uncommon => 1.0 / (GetFrequency(tok) + 1),
                RarityPreference.Rare => 1.0 / (GetFrequency(tok) + 1),
                RarityPreference.ExtremelyRare => 1.0 / (GetFrequency(tok) + 0.1),
                RarityPreference.Obscure => 1.0 / (GetFrequency(tok) + 0.01),
                _ => 1.0
            };

            var pos = GuessPos(tok);
            // 5. POS preference (content words only, etc.)
            double posWeight = cfg.TokenSelection switch
            {
                TokenSelectionMode.NounsOnly => pos == WnPos.Noun ? 1.0 : 0.0,
                TokenSelectionMode.VerbsOnly => pos == WnPos.Verb ? 1.0 : 0.0,
                TokenSelectionMode.AdjectivesOnly => pos == WnPos.Adjective ? 1.0 : 0.0,
                TokenSelectionMode.AdverbsOnly => pos == WnPos.Adverb ? 1.0 : 0.0,
                TokenSelectionMode.ContentWordsOnly => IsContentWord(tok) ? 1.0 : 0.2,
                _ => 1.0
            };

            // Final score
            double score =
                alignment * 0.4 +
                info * 0.3 +
                rarity * 0.3;

            score *= posWeight;

            if (score > bestScore)
            {
                bestScore = score;
                bestIndex = i;
            }
        }
        string.Join(" ", "Best token: " + tokens.Select((x, ix) => (ix == bestIndex ? ">>" : "") + x)).OutputDebug();
        return bestIndex;
    }

    public bool IsContentWord(string token)
    {
        if (string.IsNullOrWhiteSpace(token))
            return false;

        token = token.ToLowerInvariant();

        // 1. Stopword filter
        if (IsStopword(token))
            return false;

        // 2. Reject punctuation, numbers, symbols
        for (int i = 0; i < token.Length; i++)
        {
            if (!char.IsLetter(token[i]))
                return false;
        }

        // 3. Try WordNet POS lookup
        var pos = GuessPos(token);
        if (pos == WnPos.Noun ||
            pos == WnPos.Verb ||
            pos == WnPos.Adjective ||
            pos == WnPos.Adverb)
            return true;

        // 4. Fallback heuristic:
        //    - nouns: longish words
        //    - verbs: end with common verb suffixes
        //    - adjectives: -ic, -al, -ive, -ous
        //    - adverbs: -ly
        if (token.Length >= 5)
            return true;

        if (token.EndsWith("ly") ||
            token.EndsWith("ing") ||
            token.EndsWith("ed") ||
            token.EndsWith("ive") ||
            token.EndsWith("ous") ||
            token.EndsWith("al") ||
            token.EndsWith("ic"))
            return true;

        return false;
    }


}
