using System.Diagnostics.CodeAnalysis;

namespace WordNetMcp;

public record LemmaPosPair(string Lemma, WnPos Pos)
{
    public class Comparer : IEqualityComparer<LemmaPosPair>
    {
        StringComparison _comparison;
        public Comparer(StringComparison comparison)
        {
            _comparison = comparison;
        }
        public Comparer() : this(StringComparison.OrdinalIgnoreCase) { }

        public bool Equals(LemmaPosPair x, LemmaPosPair y)
        {
            return x.Lemma.Equals(y.Lemma, _comparison);
        }

        public int GetHashCode([DisallowNull] LemmaPosPair obj)
        {
            return HashCode.Combine(obj.Lemma.GetHashCode(), obj.Pos.GetHashCode());
        }
    }
}
