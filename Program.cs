using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using System;
using System.Configuration;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Xml.Linq;
using WordNetMcp;
using WordNetMcp.Dolma;
using WordNetMcp.Mcp;

namespace DolmaMcp;

public static class Program
{
    public static async Task Main(string[] args)
    {
        var dir = System.Configuration.ConfigurationManager.AppSettings["StartupPath"];
        Directory.SetCurrentDirectory(dir);

        string dictPath = args.FirstOrDefault(x => x.EndsWithEx("dict"))
                          ?? Path.Combine(dir, "dict");

        string txtPath = args.FirstOrDefault(x => x.EndsWithEx(".txt"))
                         ?? Path.Combine(dir, "dolma_300_2024_1.2M.100_combined.txt");

        string indexPath = args.FirstOrDefault(x => x.EndsWithEx(".bin"))
                           ?? Path.Combine(dir, "dolma_sorted_index.bin");

        var dolma = new DolmaSortedIndex(txtPath, indexPath);

        var embedLock = new object();
        LatentManifoldOperators.EmbedTextProvider = text =>
        {
            unsafe
            {
                lock (embedLock)
                {
                    var v = dolma.EmbedSentence(text);
                    double* ptr = (double*)NativeMemory.AlignedAlloc(LatentDim.Dolma * sizeof(double), 64);
                    Buffer.MemoryCopy(v.Ptr, ptr, LatentDim.Dolma * sizeof(double), LatentDim.Dolma * sizeof(double));
                    return new VectorBufferPointer(ptr);
                }
            }
        };

        var engine = new SemanticEngine(new WordNet(dictPath), dolma, new EmbeddingIndex());

        // Sorted catalog backing completion
        string[] lemmaCatalog = engine.WordNet.GetAllLemmas()
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(x => x, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        // Background indexing with diagnostics and readiness flag
        _ = Task.Run(() =>
        {
            try
            {
                Console.Error.WriteLine("[dolma-mcp] indexing WordNet lemmas in background...");
                int n = 0;

                foreach (var lemma in engine.WordNet.GetAllLemmas())
                {
                    lock (EngineGate.Lock)
                    {
                        var vec = engine.EmbedText(lemma);
                        engine.Index.Add(
                            lemma,
                            vec,
                            new() { ["vec"] = vec.ToManagedArray() }
                        );
                    }

                    n++;
                }

                IndexState.Ready = true;
                Console.Error.WriteLine($"[dolma-mcp] indexed {n} lemmas — embedding index ready");
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"[dolma-mcp] index build FAILED: {ex}");
            }
        });

        var builder = Host.CreateApplicationBuilder(args);

        // Logging to stderr only; stdout must remain protocol-clean
        builder.Logging.ClearProviders();
        builder.Logging.AddConsole(o =>
        {
            o.LogToStandardErrorThreshold = LogLevel.Trace;
        });

        builder.Services.AddSingleton(engine);

        builder.Services
            .AddMcpServer(o =>
            {
                o.ServerInfo = new()
                {
                    Name = "dolma-semantic",
                    Version = "1.1.0"
                };
            })
            .WithStdioServerTransport()
            .WithTools<DolmaTools>()
            .WithResources<DolmaResources>()
            .WithPrompts<DolmaPrompts>()
            .WithCompleteHandler((ctx, ct) =>
                ValueTask.FromResult(McpCompletion.Complete(ctx.Params, lemmaCatalog)));

        await builder.Build().RunAsync();
    }
}
