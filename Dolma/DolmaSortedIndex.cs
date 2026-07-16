using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Linq;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using System.Threading.Tasks;

namespace WordNetMcp.Dolma;

public sealed class DolmaSortedIndex : IDisposable
{
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;

    public string TxtPath { get; }
    public string IndexPath { get; }
    public string VectorPath { get; }
    public int Dim { get; private set; }

    private readonly List<string> _tokens = new();
    private readonly List<int> _vectorIndex = new();
    private readonly Dictionary<string, int> _cache = new(StringComparer.Ordinal);

    public DolmaSortedIndex(string txtPath,
                            string indexPath = "dolma_sorted_index.bin",
                            string vectorPath = "dolma_vectors.bin")
    {
        TxtPath = txtPath;
        IndexPath = indexPath;
        VectorPath = vectorPath;

        if (File.Exists(IndexPath) && File.Exists(VectorPath))
        {
            TryLoadIndex();
        }
        else
        {
            BuildIndexAndVectors();
        }

        _mmf = MemoryMappedFile.CreateFromFile(VectorPath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _accessor = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
    }

    public void Dispose()
    {
        _accessor?.Dispose();
        _mmf?.Dispose();
    }

    // ------------------------------------------------------------
    // Build index + binary slab (parallel, pointer-based, AVX2 newline)
    // ------------------------------------------------------------
    private unsafe void BuildIndexAndVectors()
    {
        using var fsTxt = new FileStream(TxtPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var mmfTxt = MemoryMappedFile.CreateFromFile(fsTxt, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, false);
        using var viewTxt = mmfTxt.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);

        long filesize = fsTxt.Length;

        byte* inBase = null;
        try
        {
            viewTxt.SafeMemoryMappedViewHandle.AcquirePointer(ref inBase);
            if (inBase == null)
                throw new InvalidOperationException("Failed to acquire pointer to input MMF.");

            // First line → Dim
            long firstNLRel = Avx2FindNewline(inBase, filesize);
            if (firstNLRel < 0) throw new InvalidDataException("No newline in first line.");
            string firstLine = Encoding.UTF8.GetString(inBase, (int)firstNLRel);
            Dim = firstLine.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length - 1;

            // Build line offsets with SIMD newline scan
            var lineOffsets = BuildLineOffsetsSimd(inBase, filesize);
            int lineCount = lineOffsets.Count - 1;

            // Extract tokens + line indices
            var entries = new List<(string token, int lineIndex)>(lineCount);
            for (int i = 0; i < lineCount; i++)
            {
                long start = lineOffsets[i];
                long end = lineOffsets[i + 1] - 1;
                int len = (int)(end - start);
                string line = Encoding.UTF8.GetString(inBase + start, len);
                int sp = line.IndexOf(' ');
                if (sp > 0)
                {
                    string token = line[..sp];
                    entries.Add((token, i));
                }
            }

            // Sort by token
            entries.Sort((a, b) => string.CompareOrdinal(a.token, b.token));

            // Preallocate binary slab
            long vectorBytes = (long)Dim * sizeof(double);
            long totalBytes = vectorBytes * lineCount;

            using var fsBin = new FileStream(VectorPath, FileMode.Create, FileAccess.ReadWrite, FileShare.None);
            fsBin.SetLength(totalBytes);

            using var mmfOut = MemoryMappedFile.CreateFromFile(fsBin, null, totalBytes, MemoryMappedFileAccess.ReadWrite, HandleInheritability.None, false);
            using var outView = mmfOut.CreateViewAccessor(0, totalBytes, MemoryMappedFileAccess.Write);

            byte* outBase = null;
            try
            {
                outView.SafeMemoryMappedViewHandle.AcquirePointer(ref outBase);
                if (outBase == null)
                    throw new InvalidOperationException("Failed to acquire pointer to output MMF.");

                Parallel.For(0, lineCount, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, i =>
                {
                    long start = lineOffsets[i];
                    long end = lineOffsets[i + 1] - 1;

                    byte* lineStart = inBase + start;
                    byte* lineEnd = inBase + end;

                    double* dest = (double*)(outBase + (i * vectorBytes));

                    ParseVectorUtf8ToDoubles(lineStart, lineEnd, dest, Dim);
                });
            }
            finally
            {
                if (outBase != null)
                    outView.SafeMemoryMappedViewHandle.ReleasePointer();
            }

            _tokens.Clear();
            _vectorIndex.Clear();

            for (int i = 0; i < entries.Count; i++)
            {
                _tokens.Add(entries[i].token);
                _vectorIndex.Add(entries[i].lineIndex);
            }

            SaveIndex();
        }
        finally
        {
            if (inBase != null)
                viewTxt.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    private void SaveIndex()
    {
        using var fs = new FileStream(IndexPath, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        var srcInfo = new FileInfo(TxtPath);
        bw.Write(srcInfo.Length);
        bw.Write(srcInfo.LastWriteTimeUtc.Ticks);

        bw.Write(Dim);
        bw.Write(_tokens.Count);
        for (int i = 0; i < _tokens.Count; i++)
        {
            var bytes = Encoding.UTF8.GetBytes(_tokens[i]);
            bw.Write((ushort)bytes.Length);
            bw.Write(bytes);
            bw.Write(_vectorIndex[i]);
        }
    }

    private bool TryLoadIndex()
    {
        try
        {
            using var fs = new FileStream(IndexPath, FileMode.Open, FileAccess.Read);
            using var br = new BinaryReader(fs, Encoding.UTF8);

            long savedLength = br.ReadInt64();
            long savedTicks = br.ReadInt64();

            var srcInfo = new FileInfo(TxtPath);
            if (srcInfo.Length != savedLength || srcInfo.LastWriteTimeUtc.Ticks != savedTicks)
                return false; // source corpus changed since this cache was built

            Dim = br.ReadInt32();
            int count = br.ReadInt32();

            _tokens.Clear();
            _vectorIndex.Clear();
            for (int i = 0; i < count; i++)
            {
                ushort len = br.ReadUInt16();
                string token = Encoding.UTF8.GetString(br.ReadBytes(len));
                int idx = br.ReadInt32();
                _tokens.Add(token);
                _vectorIndex.Add(idx);
            }
            return true;
        }
        catch
        {
            return false; // truncated/corrupt/old-format cache → rebuild
        }
    }

    // ------------------------------------------------------------
    // Runtime vector reader (binary slab → aligned LatentVector)
    // ------------------------------------------------------------
    public unsafe LatentVector ReadVector(int index)
    {
        long offset = (long)index * Dim * sizeof(double);

        var buffer = new double[Dim];

        _accessor.ReadArray(offset, buffer, 0, Dim);

        return new LatentVector(buffer);
    }

    // ------------------------------------------------------------
    // Public embedding API
    // ------------------------------------------------------------
    public LatentVector EmbedToken(string token)
    {
        string key = token.Trim().ToLowerInvariant();

        if (!_cache.TryGetValue(key, out int idx))
        {
            int pos = _tokens.BinarySearch(key);
            if (pos < 0)
                return new LatentVector(); // zero vector

            idx = _vectorIndex[pos];
            _cache[key] = idx;
        }
        
        return ReadVector(idx);
    }

    public LatentVector EmbedTokens(IEnumerable<string> tokens)
    {
        using var acc = new LatentVector();
        int count = 0;

        foreach (var t in tokens)
        {
            acc.AddInPlace(EmbedToken(t));
            count++;
        }

        if (count == 0)
            return acc;

        var scaled = LatentVector.Scale(acc, 1.0 / count);
        
        scaled.NormalizeInPlace();
        return scaled;
    }

    public LatentVector EmbedSentence(string text)
    {
        return EmbedTokens(WordNet.SplitWords(text));
    }

    // ------------------------------------------------------------
    // SIMD helpers
    // ------------------------------------------------------------
    private static unsafe List<long> BuildLineOffsetsSimd(byte* basePtr, long filesize)
    {
        var offsets = new List<long>(capacity: 2_000_000) { 0 };

        long pos = 0;
        const int Block = 1 << 16; // 64 KB blocks

        while (pos < filesize)
        {
            long remaining = filesize - pos;
            long blockSize = remaining < Block ? remaining : Block;

            long rel = 0;
            while (rel < blockSize)
            {
                long local = Avx2FindNewline(basePtr + pos + rel, blockSize - rel);
                if (local < 0)
                    break;

                long nlPos = pos + rel + local;
                offsets.Add(nlPos + 1);
                rel += local + 1;
            }

            pos += blockSize;
        }

        if (offsets[^1] > filesize)
            offsets[^1] = filesize;

        return offsets;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe long Avx2FindNewline(byte* ptr, long length)
    {
        if (!Avx2.IsSupported)
        {
            for (long i = 0; i < length; i++)
                if (ptr[i] == (byte)'\n')
                    return i;
            return -1;
        }

        const byte NL = (byte)'\n';
        Vector256<byte> nlVec = Vector256.Create(NL);

        long iPos = 0;
        long simdLen = length & ~31L; // multiple of 32

        while (iPos < simdLen)
        {
            Vector256<byte> chunk = Avx.LoadVector256(ptr + iPos);
            Vector256<byte> cmp = Avx2.CompareEqual(chunk, nlVec);
            uint mask = (uint)Avx2.MoveMask(cmp);

            if (mask != 0)
            {
                int offset = BitOperations.TrailingZeroCount(mask);
                return iPos + offset;
            }

            iPos += 32;
        }

        for (; iPos < length; iPos++)
            if (ptr[iPos] == NL)
                return iPos;

        return -1;
    }

    private static unsafe void ParseVectorUtf8ToDoubles(byte* lineStart, byte* lineEnd, double* dest, int dim)
    {
        int idx = 0;
        byte* p = lineStart;

        while (p < lineEnd && *p != (byte)' ') p++;
        if (p < lineEnd) p++;

        while (p < lineEnd && idx < dim)
        {
            byte* numStart = p;
            while (p < lineEnd && *p != (byte)' ') p++;

            int len = (int)(p - numStart);
            dest[idx++] = ParseDouble(numStart, len);

            if (p < lineEnd) p++;
        }

        for (; idx < dim; idx++)
            dest[idx] = 0.0;
    }

    private static unsafe double ParseDouble(byte* ptr, int len)
    {
        Span<byte> tmp = stackalloc byte[len];
        for (int i = 0; i < len; i++)
            tmp[i] = ptr[i];

        return double.Parse(Encoding.UTF8.GetString(tmp), System.Globalization.CultureInfo.InvariantCulture);
    }
}
