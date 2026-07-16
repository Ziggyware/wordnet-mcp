namespace WordNetMcp;

public enum EmbeddingSpaceMode
{
    DolmaOnly,
    WordNetGloss,
    HybridAverage,
    HybridWeighted,
    ComplexSpace,       // use LatentVectorComplex
    PhaseShifted,       // apply complex rotation
    Diffused            // apply Laplacian diffusion
}
