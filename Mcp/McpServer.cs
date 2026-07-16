
using System;
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using WordNetMcp.Dolma;
namespace WordNetMcp.Mcp;


public sealed class McpServer
{
    private readonly McpToolRegistry _registry;
    private readonly SemanticEngine _engine;

    public McpServer(McpToolRegistry registry, SemanticEngine engine)
    {
        _registry = registry;
        _engine = engine;
        McpTools.RegisterAll(registry, engine);

    }

    /*
lookup
{"jsonrpc":"2.0","id":"1","method":"tools/call","params":{"name":"lookup","arguments":{"lemma":"dog","pos":"Noun"}}}

find
{"jsonrpc":"2.0","id":"2","method":"tools/call","params":{"name":"find","arguments":{"lemma":"dog","pos":"Noun","pointer":"Hypernym"}}}

grep
{"jsonrpc":"2.0","id":"4","method":"tools/call","params":{"name":"grep","arguments":{"pattern":"cat"}}}

embed_text
{"jsonrpc":"2.0","id":"5","method":"tools/call","params":{"name":"embed_text","arguments":{"text":"the quick brown fox"}}}

semantic_search
{"jsonrpc":"2.0","id":"6","method":"tools/call","params":{"name":"semantic_search","arguments":{"query":"fast animal","top_k":5}}}

semantic_wordnet_search
{"jsonrpc":"2.0","id":"7","method":"tools/call","params":{"name":"semantic_wordnet_search","arguments":{"query":"vehicle","top_k":10}}}

embed_synset
{"jsonrpc":"2.0","id":"8","method":"tools/call","params":{"name":"embed_synset","arguments":{"lemma":"car","pos":"Noun"}}}

semantic_expand
{"jsonrpc":"2.0","id":"9","method":"tools/call","params":{"name":"semantic_expand","arguments":{"lemma":"car","pos":"Noun","pointer":"Hypernym","top_k":5}}}

semantic_analogy
{"jsonrpc":"2.0","id":"10","method":"tools/call","params":{"name":"semantic_analogy","arguments":{"a":"king","b":"queen","c":"man","top_k":5}}}

⭐ Advanced Tools (One‑Line)
semantic_parallel_transport
{"jsonrpc":"2.0","id":"11","method":"tools/call","params":{"name":"semantic_parallel_transport","arguments":{"text":"doctor","direction":"male"}}}

semantic_phase_shift
{"jsonrpc":"2.0","id":"12","method":"tools/call","params":{"name":"semantic_phase_shift","arguments":{"text":"happy","angle":1.57079632679}}}

semantic_bind
{"jsonrpc":"2.0","id":"13","method":"tools/call","params":{"name":"semantic_bind","arguments":{"a":"dog","b":"fast"}}}

semantic_unbind
{"jsonrpc":"2.0","id":"14","method":"tools/call","params":{"name":"semantic_unbind","arguments":{"real":[0.12,0.44,-0.33],"imaginary":[0.01,-0.02,0.00],"b":"fast"}}}

semantic_projection
{"jsonrpc":"2.0","id":"15","method":"tools/call","params":{"name":"semantic_projection","arguments":{"text":"apple","basis":["fruit","company"]}}}

semantic_residual
{"jsonrpc":"2.0","id":"16","method":"tools/call","params":{"name":"semantic_residual","arguments":{"text":"apple","basis":["fruit","company"]}}}

semantic_curvature
{"jsonrpc":"2.0","id":"17","method":"tools/call","params":{"name":"semantic_curvature","arguments":{"text":"bank","neighbors":12}}}

semantic_geodesic
{"jsonrpc":"2.0","id":"18","method":"tools/call","params":{"name":"semantic_geodesic","arguments":{"a":"cat","b":"tiger","steps":6}}}
    
     
     */
    public async Task RunAsync()
    {
        //if (method == "initialize")
        {
            await Respond("", new
            {
                serverInfo = new { name = "WordNetDolmaMcp", version = "1.0" },
                capabilities = new
                {
                    tools = _registry.AllTools().Select(t => new
                    {
                        name = t.name,
                        description = $"{t.name} tool",
                        inputSchema = t.schema
                    })
                }
            });

            // continue;
        }

        bool ok = false;
        ok = await ProcessRequest("{\"jsonrpc\":\"2.0\",\"id\":\"1\",\"method\":\"tools/call\",\"params\":{\"name\":\"lookup\",\"arguments\":{\"lemma\":\"dog\",\"pos\":\"Noun\"}}}");
        if (!ok)
        {
            Console.WriteLine("Error calling method: lookup");
            return;
        }
        ok = await ProcessRequest("{\"jsonrpc\":\"2.0\",\"id\":\"2\",\"method\":\"tools/call\",\"params\":{\"name\":\"find\",\"arguments\":{\"lemma\":\"dog\",\"pos\":\"Noun\",\"pointer\":\"Hypernym\"}}}");
        if (!ok)
        {
            Console.WriteLine("Error calling method: find");
            return;
        }
        ok = await ProcessRequest("{\"jsonrpc\":\"2.0\",\"id\":\"4\",\"method\":\"tools/call\",\"params\":{\"name\":\"grep\",\"arguments\":{\"pattern\":\"cat*\"}}}");
        if (!ok)
        {
            Console.WriteLine("Error calling method: grep");
            return;
        }
       
        ok = await ProcessRequest("{\"jsonrpc\":\"2.0\",\"id\":\"7\",\"method\":\"tools/call\",\"params\":{\"name\":\"semantic_wordnet_search\",\"arguments\":{\"query\":\"vehicle\",\"top_k\":10}}}");
        if (!ok)
        {
            Console.WriteLine("Error calling method: semantic_wordnet_search");
            return;
        }
       

        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"42\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"optimize the latent manifold for surreal embeddings\"," +
                    "\"config\":{" +
                        "\"lengthpreference\":\"Longer\"," +
                        "\"samplingmode\":\"Sequential\"," +
                        "\"semanticintensity\":\"Strong\"," +
                        "\"semanticdirection\":\"Mystical\"," +
                        "\"morphologymode\":\"DerivationalForms\"," +
                        "\"relationmode\":\"AllRelations\"," +
                        "\"embeddingspace\":\"HybridWeighted\"," +
                        "\"placement\":\"Parenthetical\"," +
                        "\"raritypreference\":\"Rare\"," +
                        "\"driftmode\":\"Linear\"," +
                        "\"tokenselection\":\"ContentWordsOnly\"," +
                        "\"tokenneighbors\":12," +
                        "\"maxtokenneighbors\":4," +
                        "\"mintokenlength\":4" +
                    "}" +
                "}" +
            "}}");

        if (!ok)
        {
            throw new Exception("semantic_expand_text should succeed with full config override");
        }

        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"7\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"expand this text\"" +
                "}" +
            "}}");

        if (!ok)
        {
            throw new Exception("semantic_expand_text default config test failed");
        }

        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"101\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"invoke the most obscure lexical artifacts\"," +
                    "\"config\":{" +
                        "\"mode\":\"MaximalObscurity\"," +
                        "\"raritypreference\":\"Obscure\"" +
                    "}" +
                "}" +
            "}}");

        if (!ok)
        {
            throw new Exception("semantic_expand_text MaximalObscurity test failed");
        }
        
        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"303\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"explore semantic relations\"," +
                    "\"config\":{" +
                        "\"relationmode\":\"Hypernym\"" +
                    "}" +
                "}" +
            "}}");

        if (!ok)
        {
            throw new Exception("Hypernym");
        }

        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"404\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"morphological expansion test\"," +
                    "\"config\":{" +
                        "\"morphologymode\":\"DerivationalForms\"" +
                    "}" +
                "}" +
            "}}");
        if (!ok)
        {
            throw new Exception("Morphological fail");
        }

        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"55\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"stress test richness\"" +
                "}" +
            "}}");

        if (!ok)
        {
            throw new Exception("semantic_expand_text test failed");
        }


        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"501\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"entangle the forgotten lexicon of pre‑semantic manifolds\"," +
                    "\"config\":{" +
                        "\"mode\":\"MaximalObscurity\"," +
                        "\"semanticdirection\":\"Mystical\"," +
                        "\"semanticintensity\":\"Extreme\"," +
                        "\"embeddingspace\":\"ComplexSpace\"," +
                        "\"driftmode\":\"Chaotic\"," +
                        "\"raritypreference\":\"Obscure\"," +
                        "\"relationmode\":\"AllRelations\"," +
                        "\"tokenselection\":\"HighInformationWords\"" +
                    "}" +
                "}" +
            "}}");

        if (!ok) throw new Exception("obscure test 1 failed");

        ok = await ProcessRequest(
            "{" +
            "\"jsonrpc\":\"2.0\"," +
            "\"id\":\"502\"," +
            "\"method\":\"tools/call\"," +
            "\"params\":{" +
                "\"name\":\"semantic_expand_text\"," +
                "\"arguments\":{" +
                    "\"text\":\"reconstruct the proto‑semantic scaffolding of archaic cognition\"," +
                    "\"config\":{" +
                        "\"mode\":\"Hypernym\"," +
                        "\"morphologymode\":\"DerivationalForms\"," +
                        "\"embeddingspace\":\"Diffused\"," +
                        "\"tokenneighbors\":20," +
                        "\"maxtokenneighbors\":5" +
                    "}" +
                "}" +
            "}}");

        if (!ok) throw new Exception("obscure test 2 failed");

      




        while (true)
        {
            var line = await Console.In.ReadLineAsync();
            if (line == null)
                break;
            ok = await ProcessRequest(line);
            if (!ok)
                break;
        }
    }

    async Task<bool> ProcessRequest(string line)
    {
        string id = null;
        try
        {
            JsonNode req;
            req = JsonNode.Parse(line);

            id = req?["id"]?.ToString();
            var method = req?["method"]?.ToString();

            if (method == "tools/call")
            {
                var name = req?["params"]?["name"]?.ToString();

                var argsNode = req["params"]["arguments"];

                if (_registry.TryInvoke(name, argsNode, out var result))
                {
                    await Respond(id, result);
                }
                else
                {
                    await Respond(id, new { error = $"Unknown tool '{name}'" });
                }
                return true;
            }
        }
        catch (Exception ex)
        {
            await RespondError(id, -32501, ex.Message);
        }
        return false;
    }
    private async Task Respond(string id, object result)
    {
        var json = JsonSerializer.Serialize(new
        {
            jsonrpc = "2.0",
            id,
            result
        });
        await Console.Out.WriteLineAsync(json);
    }
    private async Task RespondError(string id, int code, string message)
    {
        var json = JsonSerializer.Serialize(new
        {
            jsonrpc = "2.0",
            id,
            error = new { code, message }
        });
        await Console.Out.WriteLineAsync(json);
    }

}