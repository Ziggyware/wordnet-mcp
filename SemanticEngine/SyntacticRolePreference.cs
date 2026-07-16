namespace WordNetMcp;

public enum SyntacticRolePreference
{
    None,
    NounLike,
    VerbLike,
    AdjectiveLike,
    AdverbLike,
    ModifierHeavy,      // adjectives + adverbs
    PredicateHeavy      // verbs + verb phrases
}
