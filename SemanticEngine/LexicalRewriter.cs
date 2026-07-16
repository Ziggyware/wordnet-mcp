using System.Text;

namespace WordNetMcp;

public static class LexicalRewriter
{
    public static string Rewrite(string text, List<string> vocab)
    {
        var sb = new StringBuilder(text);

        foreach (var word in vocab)
        {
            sb.Append(" ").Append(word);
        }

        return sb.ToString();
    }
}
