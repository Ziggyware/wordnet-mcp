using System;
using System.Collections.Generic;
using System.IO.MemoryMappedFiles;
using System.Text;
using static System.Net.Mime.MediaTypeNames;

namespace WordNetMcp;

public sealed record SynsetRef(long Offset, WnPos Pos);


public sealed class WordNet
{
    private readonly Dictionary<string, List<SynsetRef>> _index = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<long, WnSynset> _synsets = new();
    private readonly Dictionary<long, int> _freq = new();

    public WordNet(string dictPath)
    {
        WordNetExceptions.Load(dictPath);

        LoadIndex(Path.Combine(dictPath, "index.noun"), WnPos.Noun);
        LoadIndex(Path.Combine(dictPath, "index.verb"), WnPos.Verb);
        LoadIndex(Path.Combine(dictPath, "index.adj"), WnPos.Adjective);
        LoadIndex(Path.Combine(dictPath, "index.adv"), WnPos.Adverb);

        LoadData(Path.Combine(dictPath, "data.noun"), WnPos.Noun);
        LoadData(Path.Combine(dictPath, "data.verb"), WnPos.Verb);
        LoadData(Path.Combine(dictPath, "data.adj"), WnPos.Adjective);
        LoadData(Path.Combine(dictPath, "data.adv"), WnPos.Adverb);

        WordNetExceptions.Load(dictPath);

        var cntFile = Path.Combine(dictPath, "cntlist.rev");
        if (File.Exists(cntFile))
            LoadFrequency(cntFile);

        ResolvePointers();
    }


    private readonly Dictionary<(long offset, WnPos pos), WnSynset> _synsetIndex
        = new Dictionary<(long offset, WnPos pos), WnSynset>();
    private void IndexSynset(WnSynset syn)
    {
        var key = (syn.Offset, syn.Pos);

        if (!_synsetIndex.ContainsKey(key))
            _synsetIndex.Add(key, syn);
    }
    public WnSynset GetSynset(long offset, WnPos pos)
    {
        return _synsetIndex[(offset, pos)];
    }



    public IEnumerable<string> GetAllLemmas() => _index.Keys;
    public IEnumerable<WnSynset> Find(string lemma, WnPos pos, WnPtr pointer, int sense = -1)
    {
        var synsets = LookupAllForms(lemma, pos).ToList();

        synsets.Sort((a, b) =>
        {
            _freq.TryGetValue(b.Offset, out var fb);
            _freq.TryGetValue(a.Offset, out var fa);
            return fb.CompareTo(fa);
        });

        if (sense > 0 && sense <= synsets.Count)
            synsets = new() { synsets[sense - 1] };

        foreach (var syn in synsets)
        {
            var symbol = pointer.ToSymbol();
            if (string.IsNullOrEmpty(symbol))
                yield return syn;
            else
                foreach (var rel in Related(syn, pointer))
                    yield return rel;
        }
    }

    public IEnumerable<string> Grep(string pattern)
    {
        pattern = pattern.ToLowerInvariant();
        foreach (var lemma in _index.Keys)
            if (lemma.Contains(pattern, StringComparison.OrdinalIgnoreCase))
                yield return lemma;
    }

    private void LoadIndex(string file, WnPos pos)
    {
        if (!File.Exists(file))
            return;

        foreach (var line in File.ReadLines(file))
        {
            if (line.Length == 0 || line[0] == ' ' || line[0] == '#')
                continue;

            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 5) continue;

            string lemma = parts[0];
            int synsetCount = int.Parse(parts[3]);

            var offsets = new List<SynsetRef>(synsetCount);
            int errCnt = 0;
            for (int i = 0; i < synsetCount; i++)
            {
                try
                {
                    if (parts[parts.Length - synsetCount + i].ToInt64().IsNull())
                        continue;
                    long off = long.Parse(parts[parts.Length - synsetCount + i]);
                    offsets.Add(new SynsetRef(off, pos));
                    errCnt = 0;
                }
                catch
                {
                    errCnt++;
                    if (errCnt > 3)
                        break;
                }
            }

            if (!_index.TryGetValue(lemma, out var list))
                _index[lemma] = list = new();

            list.AddRange(offsets);
        }
    }

    private void LoadData(string file, WnPos pos)
    {
        if (!File.Exists(file))
            return;

        using var mm = MemoryMappedFile.CreateFromFile(file);
        using var view = mm.CreateViewStream();
        using var reader = new StreamReader(view);

        string line = null;
        while ((line = reader.ReadLine()) != null)
        {
            if (line.Length == 0 || line[0] == ' ' || line[0] == '\0' || line[0] == '#')
                continue;

            var syn = ParseSynset(line, pos);
            _synsets[syn.Offset] = syn;
        }

    }

    private void ResolvePointers()
    {
        foreach (var key in _synsetIndex.Keys.ToList())
        {
            var syn = _synsetIndex[key];

            var newPointers = new List<WnPointer>(syn.Pointers.Count);

            foreach (var p in syn.Pointers)
            {
                if (_synsetIndex.TryGetValue((p.TargetOffset, p.TargetPos), out var target))
                {
                    string sourceWord = p.SourceWordIndex > 0 && p.SourceWordIndex <= syn.Words.Count
                        ? syn.Words[p.SourceWordIndex - 1]
                        : null;

                    string targetWord = p.TargetWordIndex > 0 && p.TargetWordIndex <= target.Words.Count
                        ? target.Words[p.TargetWordIndex - 1]
                        : null;

                    newPointers.Add(p with
                    {
                        SourceWord = sourceWord,
                        TargetWord = targetWord
                    });
                }
                else
                {
                    // Keep pointer but without resolved words
                    newPointers.Add(p);
                }
            }

            // Replace the synset with a new one containing updated pointers
            var updated = syn with { Pointers = newPointers };
            _synsetIndex[key] = updated;
        }
    }


    private WnSynset ParseSynset(string line, WnPos pos)
    {
        int pipe = line.IndexOf('|');

        string left = line[..pipe].Trim();
        string gloss = line[(pipe + 1)..].Trim();

        var parts = left.Split(' ', StringSplitOptions.RemoveEmptyEntries);

        long offset = long.Parse(parts[0]);
        int wCount = Convert.ToInt32(parts[3], 16);

        int idx = 4;
        var words = new List<string>(wCount);

        for (int i = 0; i < wCount; i++)
        {
            words.Add(parts[idx]);
            idx += 2;
        }

        int pCount = int.Parse(parts[idx]);
        idx++;

        var pointers = new List<WnPointer>(pCount);

        for (int i = 0; i < pCount; i++)
        {
            string symbol = parts[idx++];
            long targetOffset = parts[idx++].ToInt64(0);
            char targetPos = parts[idx++][0];

            string srcTgt = parts[idx++];
            byte src = Convert.ToByte(srcTgt[..2], 16);
            byte tgt = Convert.ToByte(srcTgt[2..], 16);

            pointers.Add(new WnPointer(symbol, targetOffset, null, targetPos.ToString().WnPosFromSymbol(), src, null, tgt, null));
        }

        var ret = new WnSynset(offset, pos, words, gloss, pointers, pCount);
        IndexSynset(ret);
        return ret;
    }

    public static IEnumerable<string> SplitWords(string text)
    {
        return text.Split([' ', '\t', '\n', '\r', '-', '_', '<', '>', '?', '.', ',',
            '/', '\\', ':', ';', '"', '{', '}', '[', ']', '+', '!', '@',
            '#', '$', '%', '^', '&', '*', '(', ')', '='], StringSplitOptions.RemoveEmptyEntries);
    }

    public IEnumerable<WnSynset> Lookup(string lemma)
    {
        if (_index.TryGetValue(lemma, out var refs))
        {
            foreach (var r in refs)
            {
                if (_synsets.TryGetValue(r.Offset, out var syn))
                {
                    yield return syn;
                }
            }
        }
    }

    public string WordFromIndex(long index)
    {
        return _synsets.Values.ElementAt((int)index).Words.FirstOrDefault();
    }

    public IEnumerable<WnSynset> LookupAllForms(string lemma, WnPos pos)
    {
        var seen = new HashSet<long>();

        foreach (var form in WordNetMorphology.Lemmatize(lemma, pos))
        {
            if (_index.TryGetValue(form, out var refs))
            {
                foreach (var r in refs)
                {
                    if (r.Pos == pos && seen.Add(r.Offset))
                    {
                        if (_synsets.TryGetValue(r.Offset, out var target))
                        {
                            yield return target;
                        }
                    }
                }
            }
        }
    }

    private void LoadFrequency(string file)
    {
        foreach (var line in File.ReadLines(file))
        {
            if (string.IsNullOrWhiteSpace(line) || line[0] == '#')
                continue;

            var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 3) continue;

            if (parts[1].ToInt32().IsNull() || parts[2].ToInt64().IsNull())
                continue;

            int count = int.Parse(parts[1]);
            long offset = long.Parse(parts[2]);

            _freq[offset] = count;
        }
    }

    public IEnumerable<WnSynset> LookupAll(string lemma)
    {
        foreach (var pos in Enum.GetValues<WnPos>())
        {
            foreach (var syn in LookupAllForms(lemma, pos))
            {
                yield return syn;
            }
        }
    }

    public IEnumerable<WnSynset> Related(WnSynset syn, WnPtr ptr)
    {
        foreach (var p in syn.Pointers.Where(x=> x.Symbol == ptr.ToSymbol()))
        {
            if (_synsets.TryGetValue(p.TargetOffset, out var target))
            {
                yield return target;
            }
        }
    }

    public IEnumerable<WnSynset> Traverse(WnSynset start, WnPtr ptr, int depth)
    {
        var visited = new HashSet<long>();
        var queue = new Queue<(WnSynset syn, int d)>();

        queue.Enqueue((start, 0));
        visited.Add(start.Offset);

        while (queue.Count > 0)
        {
            var (syn, d) = queue.Dequeue();
            yield return syn;

            if (d >= depth) continue;

            foreach (var next in Related(syn, ptr))
            {
                if (visited.Add(next.Offset))
                {
                    queue.Enqueue((next, d + 1));
                }
            }
        }
    }


}
