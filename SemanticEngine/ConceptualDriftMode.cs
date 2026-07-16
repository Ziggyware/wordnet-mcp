namespace WordNetMcp;

public enum ConceptualDriftMode
{
    None,
    Linear,         // steady drift
    Exponential,    // drift accelerates
    Oscillating,    // drift back and forth
    Chaotic,        // unpredictable drift
    Anchored        // drift but return to base vector
}
