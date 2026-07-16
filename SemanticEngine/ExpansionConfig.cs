using System.Text.Json.Serialization;

namespace WordNetMcp;

public sealed class ExpansionConfig
{
    [JsonConstructor]
    public ExpansionConfig(SemanticIntensity semanticIntensity, SemanticDirection semanticDirection, MorphologyMode morphologyMode, SemanticRelationMode relationMode, EmbeddingSpaceMode embeddingSpace, ExpansionPlacement placement, RarityPreference rarityPreference, ConceptualDriftMode driftMode, TokenSelectionMode tokenSelection, int tokenNeighbors, int maxTokenNeighbors, int minTokenLength)
    {
        SemanticIntensity = semanticIntensity;
        SemanticDirection = semanticDirection;
        MorphologyMode = morphologyMode;
        RelationMode = relationMode;
        EmbeddingSpace = embeddingSpace;
        Placement = placement;
        RarityPreference = rarityPreference;
        DriftMode = driftMode;
        TokenSelection = tokenSelection;
        TokenNeighbors = Math.Clamp(tokenNeighbors,4, 16);
        MaxTokenNeighbors = Math.Clamp(maxTokenNeighbors, 4, 16);
        MinTokenLength = Math.Clamp(minTokenLength, 2, 10);
    }
    public ExpansionConfig()
    {
        SemanticIntensity = SemanticIntensity.Moderate;
        SemanticDirection = SemanticDirection.None;

        MorphologyMode = MorphologyMode.None;
        RelationMode = SemanticRelationMode.AllRelations;

        EmbeddingSpace = EmbeddingSpaceMode.DolmaOnly;

        Placement = ExpansionPlacement.Inline;
        RarityPreference = RarityPreference.None;
        DriftMode = ConceptualDriftMode.None;
        
        TokenSelection = TokenSelectionMode.ContentWordsOnly;

        TokenNeighbors = 16;
        MaxTokenNeighbors = 3;
        
        MinTokenLength = 3;
    }

    public SemanticIntensity SemanticIntensity { get; init; }
    public SemanticDirection SemanticDirection { get; init; }
    public MorphologyMode MorphologyMode { get; init; }
    public SemanticRelationMode RelationMode { get; init; }
    public EmbeddingSpaceMode EmbeddingSpace { get; init; }
    public ExpansionPlacement Placement { get; init; }
    public RarityPreference RarityPreference { get; init; }
    public ConceptualDriftMode DriftMode { get; init; }
    public TokenSelectionMode TokenSelection { get; init; }
    public int TokenNeighbors { get; init; }
    public int MaxTokenNeighbors { get; init; }
    public int MinTokenLength { get; init; }
}
