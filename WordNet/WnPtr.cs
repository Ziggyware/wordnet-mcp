using System;
using System.Collections.Generic;
using System.Text;

using System.Text.Json.Serialization;

namespace WordNetMcp;


[JsonConverter(typeof(JsonStringEnumConverter))]
public enum WnPtr
{
    NotSet,

    Antonym,
    Hypernym,
    InstanceHypernym,
    Hyponym,
    InstanceHyponym,

    MemberHolonym,
    SubstanceHolonym,
    PartHolonym,

    MemberMeronym,
    SubstanceMeronym,
    PartMeronym,

    Attribute,
    Derivational,
    Pertainym,

    DomainTopic,
    DomainRegion,
    DomainUsage,

    DomainTopicTerm,
    DomainRegionTerm,
    DomainUsageTerm,

    Entailment,
    Cause,
    VerbGroup,

    SimilarTo,
    Participle,
    SeeAlso
}
