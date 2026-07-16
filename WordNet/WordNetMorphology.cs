using System;
using System.Collections.Generic;
using System.Text;

namespace WordNetMcp;



public static class WordNetMorphology
{
    // ---------- NOUN RULES ----------

    private static readonly (string suffix, string replacement)[] NounRules =
    {
        ("s", ""),          // dogs -> dog
        ("es", ""),         // boxes -> box
        ("ies", "y"),       // puppies -> puppy
        ("ves", "f"),       // wolves -> wolf
        ("ves", "fe"),      // knives -> knife
    };

    private static readonly Dictionary<string, string> NounIrregular = new(StringComparer.OrdinalIgnoreCase)
    {
        ["children"] = "child",
        ["teeth"] = "tooth",
        ["feet"] = "foot",
        ["geese"] = "goose",
        ["mice"] = "mouse",
        ["men"] = "man",
        ["women"] = "woman",
        ["people"] = "person"
    };

    // ---------- VERB RULES ----------

    private static readonly (string suffix, string replacement)[] VerbRules =
    {
        ("s", ""),          // runs -> run
        ("es", ""),         // fixes -> fix
        ("ies", "y"),       // tries -> try
        ("ed", ""),         // walked -> walk
        ("ed", "e"),        // loved -> love
        ("ing", ""),        // running -> run
        ("ing", "e"),       // making -> make
        ("ing", "ie"),      // lying -> lie
        ("en", ""),         // broken -> broke (approx)
    };

    private static readonly Dictionary<string, string> VerbIrregular = new(StringComparer.OrdinalIgnoreCase)
    {
        ["went"] = "go",
        ["gone"] = "go",
        ["saw"] = "see",
        ["seen"] = "see",
        ["was"] = "be",
        ["were"] = "be",
        ["been"] = "be",
        ["did"] = "do",
        ["done"] = "do",
        ["had"] = "have",
        ["made"] = "make",
        ["took"] = "take",
        ["taken"] = "take",
        ["came"] = "come",
        ["came"] = "come",
        ["said"] = "say",
        ["got"] = "get",
        ["gotten"] = "get",
        ["knew"] = "know",
        ["known"] = "know",
        ["thought"] = "think",
        ["told"] = "tell",
        ["became"] = "become",
        ["found"] = "find",
        ["gave"] = "give",
        ["given"] = "give",
        ["left"] = "leave",
        ["felt"] = "feel",
        ["put"] = "put",
        ["brought"] = "bring",
        ["kept"] = "keep",
        ["let"] = "let",
        ["began"] = "begin",
        ["begun"] = "begin",
        ["showed"] = "show",
        ["shown"] = "show",
        ["heard"] = "hear",
        ["ran"] = "run",
        ["paid"] = "pay",
        ["met"] = "meet",
        ["sat"] = "sit",
        ["stood"] = "stand",
        ["lost"] = "lose",
        ["wrote"] = "write",
        ["written"] = "write",
        ["led"] = "lead",
        ["read"] = "read",
        ["grew"] = "grow",
        ["grown"] = "grow",
        ["opened"] = "open",
    };

    // ---------- ADJECTIVE RULES ----------

    private static readonly (string suffix, string replacement)[] AdjRules =
    {
        ("er", ""),         // faster -> fast
        ("est", ""),        // fastest -> fast
        ("ier", "y"),       // happier -> happy
        ("iest", "y"),      // happiest -> happy
        ("er", "e"),        // nicer -> nice
        ("est", "e"),       // nicest -> nice
    };

    // ---------- ADVERB RULES ----------

    private static readonly (string suffix, string replacement)[] AdvRules =
    {
        ("ly", ""),         // quickly -> quick
        ("ily", "y"),       // happily -> happy
        ("ally", "al"),     // logically -> logical
        ("ward", ""),       // backward -> back
        ("wards", ""),      // backwards -> backward
    };

    // ---------- PUBLIC API ----------

    private static bool TryExceptions(string word, WnPos pos, List<string> results)
    {
        Dictionary<string, List<string>> map = pos switch
        {
            WnPos.Noun => WordNetExceptions.Noun,
            WnPos.Verb => WordNetExceptions.Verb,
            WnPos.Adjective => WordNetExceptions.Adj,
            WnPos.Adverb => WordNetExceptions.Adv,
            _ => null
        };

        if (map != null && map.TryGetValue(word, out var lemmas) && lemmas != null)
        {
            foreach (var lemma in lemmas)
                AddUnique(results, lemma);

            return true; // WordNet stops here
        }

        return false;
    }

    private static bool ApplyRulesForPos(string word, WnPos pos, List<string> results)
    {
        switch (pos)
        {
            case WnPos.Noun:
                ApplyIrregular(NounIrregular, word, results);
                ApplyRules(NounRules, word, results);
                break;
            case WnPos.Verb:
                ApplyIrregular(VerbIrregular, word, results);
                ApplyRules(VerbRules, word, results);
                break;
            case WnPos.Adjective:
                ApplyRules(AdjRules, word, results);
                break;
            case WnPos.Adverb:
                ApplyRules(AdvRules, word, results);
                break;
            default:
                return false;
        }
        return true;
    }
    /// <summary>
    /// Return all candidate lemmas for a word and POS, in priority order.
    /// Does NOT check against a dictionary; you plug that in separately.
    /// </summary>
    public static List<string> Lemmatize(string word, WnPos pos)
    {
        if (string.IsNullOrWhiteSpace(word))
            return new List<string>();

        word = word.Trim();

        var results = new List<string>();

        // 1. As-is
        AddUnique(results, word);

        if (TryExceptions(word, pos, results))
            return results;

        if (ApplyRulesForPos(word, pos, results))
        {
            return results;
        }

        return results;
    }

    /// <summary>
    /// Try all POS and return a union of candidates.
    /// </summary>
    public static List<string> LemmatizeAllPos(string word)
    {
        var all = new List<string>();
        foreach (WnPos pos in Enum.GetValues(typeof(WnPos)))
        {
            foreach (var lemma in Lemmatize(word, pos))
                AddUnique(all, lemma);
        }
        return all;
    }

    // ---------- INTERNAL HELPERS ----------

    private static void ApplyIrregular(Dictionary<string, string> irregulars, string word, List<string> results)
    {
        if (irregulars.TryGetValue(word, out var lemma))
            AddUnique(results, lemma);
    }

    private static void ApplyRules((string suffix, string replacement)[] rules, string word, List<string> results)
    {
        foreach (var (suffix, replacement) in rules)
        {
            if (word.Length <= suffix.Length)
                continue;

            if (word.EndsWith(suffix, StringComparison.OrdinalIgnoreCase))
            {
                var stem = word.Substring(0, word.Length - suffix.Length) + replacement;
                if (!string.IsNullOrWhiteSpace(stem))
                    AddUnique(results, stem);
            }
        }
    }

    private static void AddUnique(List<string> list, string value)
    {
        if (!list.Contains(value, StringComparer.OrdinalIgnoreCase))
            list.Add(value);
    }
}
