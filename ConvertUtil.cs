using System;
using System.Collections.Generic;
using System.Text;

namespace WordNetMcp;

public static class ConvertUtil
{
    const int NullInt32 = int.MinValue;
    const Int64 NullInt64 = long.MinValue;

    extension(string str)
    {
        public int ToInt32(int nullValue = NullInt32)
        {
            if (!int.TryParse(str, out var ret))
            {
                ret = nullValue;
            }
            return ret;
        }
        public long ToInt64(long nullValue = NullInt64)
        {
            if (!long.TryParse(str, out var ret))
            {
                ret = nullValue;
            }
            return ret;
        }
    }

    extension(long val)
    {
        public bool IsNull()
        {
            return val == NullInt64;
        }
    }

    extension(int val)
    {
        public bool IsNull()
        {
            return val == NullInt32;
        }
    }
}