using StarPattern;
using System.Collections;
using System.Runtime.CompilerServices;
using System.Text;

public static class SplitStarPatternExtensions
{
    extension(string str)
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public IEnumerable<string> SplitStarPattern()
        {
            if (str.IsEmpty())
            {
                yield return "*";
            }
            else
            {
                while (str.Contains("**"))
                {
                    str = str.Replace("**", "*");
                }

                var sb = new StringBuilder();

                for (int x = 0; x < str.Length; x++)
                {
                    var c = str[x];
                    if (c == '*')
                    {
                        if (sb.Length > 0)
                        {
                            yield return sb.ToString();
                            sb = sb.Clear();
                        }
                        yield return "*";
                    }
                    else
                    {
                        sb = sb.Append(c);

                        if (x == (str.Length - 1))
                        {
                            yield return sb.ToString();
                            sb = sb.Clear();
                        }
                    }
                }
            }
            yield break;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool EqualsEx(string val, bool ignoreCase = true)
        {
            var ret = str == val;
            if (str != null && val != null && !ret)
            {
                ret = str.Equals(val, ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
            }
            return ret;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool EndsWithEx(string val, bool ignoreCase = true)
        {
            var ret = false;
            if (str != null)
            {
                ret = str.EndsWith(val, ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
            }
            return ret;
        }



        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int IndexOfEx(string find, int startIndex = 0, bool ignoreCase = true)
        {
            var ret = -1;
            if (str != null && find != null && startIndex < str.Length && str.Length > 0 && find.Length > 0 && startIndex >= 0 && str.Length >= find.Length)
            {
                ret = str.IndexOf(find, startIndex, ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
            }
            return ret;
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool StartsWithEx(string val, bool ignoreCase = true)
        {
            var ret = false;
            if (str != null && val != null)
            {
                ret = str.StartsWith(val, ignoreCase ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);
            }
            return ret;
        }


        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public bool ContainsExStar(string pattern, bool ignoreCase = true)
        {
            var ret = true;

            if (!pattern.IsEmpty())
            {
                ret = true;

                int idx = 0;
                foreach (var pat in pattern.Split(';', StringSplitOptions.RemoveEmptyEntries))
                {
                    var patterns = SplitStarPattern(pat);

                    foreach (var item in patterns)
                    {
                        if (item != "*")
                        {
                            if (patterns.Count() == 1)
                            {
                                ret = str.EqualsEx(item, ignoreCase);
                            }
                            else if (item == patterns.Last())
                            {
                                if (!str.EndsWithEx(item, ignoreCase))
                                {
                                    ret = false;
                                    break;
                                }
                                else
                                {
                                    idx += item.Length;
                                }
                            }
                            else if (item == patterns.First())
                            {
                                if (!str.StartsWithEx(item, ignoreCase))
                                {
                                    ret = false;
                                    break;
                                }
                                else
                                {
                                    idx += item.Length;
                                }
                            }
                            else
                            {
                                idx = str.IndexOfEx(item, idx, ignoreCase);
                                if (idx == -1)
                                {
                                    ret = false;
                                    break;
                                }
                                else
                                {
                                    idx += item.Length;
                                }
                            }
                        }
                    }
                }
            }

            return ret;
        }

    }
}