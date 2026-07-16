namespace WordNetMcp;

public static class WnPosExtensions
{
    public static string ToSymbol(this WnPos pos) => pos switch
    {
        WnPos.Noun => "n",
        WnPos.Verb => "v",
        WnPos.Adjective => "a",
        WnPos.Adverb => "r",
        _ => throw new ArgumentOutOfRangeException(nameof(pos), pos, null)
    };
    public static WnPos WnPosFromSymbol(this string symbol) => symbol switch
    {
        "n" => WnPos.Noun,
        "v" => WnPos.Verb,
        "a" => WnPos.Adjective,
        "r" => WnPos.Adverb,
        _ => throw new ArgumentOutOfRangeException(nameof(symbol), symbol, null)
    };
}