using System;
using System.Collections.Generic;
using System.Text;

namespace WordNetMcp;


public static class WordNetExceptions
{
    public static readonly Dictionary<string, List<string>> Noun = new();
    public static readonly Dictionary<string, List<string>> Verb = new();
    public static readonly Dictionary<string, List<string>> Adj = new();
    public static readonly Dictionary<string, List<string>> Adv = new();

    public static void Load(string dictPath)
    {
        LoadExcFile(Path.Combine(dictPath, "noun.exc"), Noun);
        LoadExcFile(Path.Combine(dictPath, "verb.exc"), Verb);
        LoadExcFile(Path.Combine(dictPath, "adj.exc"), Adj);
        LoadExcFile(Path.Combine(dictPath, "adv.exc"), Adv);
    }

    private static void LoadExcFile(string file, Dictionary<string, List<string>> map)
    {
        if (!File.Exists(file))
            return;

        foreach (var line in File.ReadLines(file))
        {
            if (string.IsNullOrWhiteSpace(line))
                continue;

            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2)
                continue;

            var inflected = parts[0];
            var lemmas = parts.Skip(1).ToList();

            map[inflected] = lemmas;
        }
    }
}


