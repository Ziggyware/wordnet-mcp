using System;
using System.Collections.Generic;
using System.Reflection;
using System.Text;
using System.Text.Json.Serialization;

namespace WordNetMcp;

public sealed record WnPointer(
    string Symbol,
    long TargetOffset,
    string Target,
    WnPos TargetPos,
    int SourceWordIndex,
    string SourceWord,
    int TargetWordIndex,
    string TargetWord
);
public sealed record WnSynset
{
    [JsonConstructor]
    public WnSynset(long offset, WnPos pos, IReadOnlyList<string> words, string gloss, IReadOnlyList<WnPointer> pointers, int tagCount)
    {
        Offset = offset;
        Pos = pos;
        Words = words;
        Gloss = gloss;
        Pointers = pointers;
        TagCount = tagCount;
    }

    /// <summary>
    /// The unique offset of this synset in the WordNet database.
    /// </summary>
    public long Offset { get; init; }

    /// <summary>
    /// Part of speech for this synset.
    /// </summary>
    public WnPos Pos { get; init; }

    /// <summary>
    /// All lemmas (words) belonging to this synset.
    /// </summary>
    public IReadOnlyList<string> Words { get; init; }

    /// <summary>
    /// Gloss (definition + examples) for this synset.
    /// </summary>
    public string Gloss { get; init; }

    /// <summary>
    /// Semantic pointers (hypernyms, hyponyms, etc.)
    /// </summary>
    public IReadOnlyList<WnPointer> Pointers { get; init; }

    /// <summary>
    /// Frequency count of this sense in SemCor or tagged corpora.
    /// Higher = more common sense.
    /// </summary>
    public int TagCount { get; init; }
}

