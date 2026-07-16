using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text;


namespace WordNetMcp;


public static class DebugUtil
{
    public static void Break() { System.Diagnostics.Debugger.Break(); }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string GetSourceFilePath([CallerFilePath] string file = null)
    {
        return file;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string GetSourceFileDirectory([CallerFilePath] string file = "")
    {
        return Path.GetDirectoryName(file);
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int GetLineNumber([CallerLineNumber] int line = 0)
    {
        return line;
    }
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string GetMemberName([CallerMemberName] string memberName = "")
    {
        return memberName;
    }

    public static void OutputDebug(this string message)
    {
        System.Diagnostics.Debug.WriteLine(message);
    }
}