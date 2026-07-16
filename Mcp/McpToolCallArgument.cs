using System;
using System.Collections.Generic;
using System.Text;
using WordNetMcp.Dolma;

namespace WordNetMcp.Mcp;


public sealed class LookupArgs
{
    public string lemma { get; init; }
    public WnPos? pos { get; init; }
}

public sealed class FindArgs
{
    public string lemma { get; init; }
    public WnPos? pos { get; init; }
    public WnPtr? pointer { get; init; }
    public int? sense { get; init; }
}


public sealed class GrepArgs
{
    public string pattern { get; init; }
}

public sealed class EmbedTextArgs
{
    public string text { get; init; }
}

public sealed class SemanticSearchArgs
{
    public string query { get; init; }
    public int? top_k { get; init; }
}

public sealed class SemanticWordNetSearchArgs
{
    public string query { get; init; }
    public int? top_k { get; init; }
}

public sealed class EmbedSynsetArgs
{
    public string lemma { get; init; }
    public WnPos? pos { get; init; }
}


public sealed class SemanticAnalogyArgs
{
    public string a { get; init; }   // A
    public string b { get; init; }   // B
    public string c { get; init; }   // C
    public int? top_k { get; init; }
}


public sealed class SemanticExpandTextArgs
{
    public string text { get; init; }
    public ExpansionConfig config { get; init; }
}
