namespace WordNetMcp;

public enum SemanticRelationMode
{
    None,
    Synonym,
    Antonym,
    Hypernym,
    Hyponym,
    Meronym,        // part-of
    Holonym,        // whole-of
    Coordinate,     // siblings in taxonomy
    Derivational,   // morphological relatives
    AllRelations
}
