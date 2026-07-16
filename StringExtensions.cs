using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text;

namespace StarPattern;

public static class StringExtensions
{
    extension(string val)
    {
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public bool IsEmpty()
        {
            return string.IsNullOrEmpty(val);
        }
    }
}