namespace WordNetMcp;

public unsafe static class LatentManifoldOperators
{
    // Replace the raw delegate* with a standard thread-safe managed property
    public static Func<string, VectorBufferPointer> EmbedTextProvider { get; set; }
    public static Func<VectorBufferPointer, int, List<VectorBufferPointer>> NeighborSearchProvider { get; set; }

}
