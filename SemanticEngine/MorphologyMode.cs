namespace WordNetMcp;

public enum MorphologyMode
{
    None,
    LemmaOnly,
    InflectedForms,
    DerivationalForms,
    Nominalization,     // verb → noun
    Verbalization,      // noun → verb
    Adjectivalization,  // noun → adjective
    Adverbialization    // adjective → adverb
}
