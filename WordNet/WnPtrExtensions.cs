using System;
using System.Collections.Generic;
using System.Text;

namespace WordNetMcp;


public static class WnPtrExtensions
{
    public static string ToSymbol(this WnPtr wnPtr)
    {
        switch (wnPtr)
        {
            case WnPtr.NotSet:
                return null;
            case WnPtr.Antonym:
                return "!";
            case WnPtr.Hypernym:
                return "@";
            case WnPtr.InstanceHypernym:
                return "@i";
            case WnPtr.Hyponym:
                return "~";
            case WnPtr.InstanceHyponym:
                return "~i";

            case WnPtr.MemberHolonym:
                return "#m";
            case WnPtr.SubstanceHolonym:
                return "#s";
            case WnPtr.PartHolonym:
                return "#p";

            case WnPtr.MemberMeronym:
                return "%m";
            case WnPtr.SubstanceMeronym:
                return "%s";
            case WnPtr.PartMeronym:
                return "%p";

            case WnPtr.Attribute:
                return "=";
            case WnPtr.Derivational:
                return "+";
            case WnPtr.Pertainym:
                return "\\";

            case WnPtr.DomainTopic:
                return ";c";
            case WnPtr.DomainRegion:
                return ";r";
            case WnPtr.DomainUsage:
                return ";u";

            case WnPtr.DomainTopicTerm:
                return "-c";
            case WnPtr.DomainRegionTerm:
                return "-r";
            case WnPtr.DomainUsageTerm:
                return "-u";

            case WnPtr.Entailment:
                return "*";
            case WnPtr.Cause:
                return ">";
            case WnPtr.VerbGroup:
                return "$";

            case WnPtr.SimilarTo:
                return "&";
            case WnPtr.Participle:
                return "<";
            case WnPtr.SeeAlso:
                return "^";

            default:
                throw new ArgumentOutOfRangeException(nameof(wnPtr), wnPtr, "Unknown WordNet pointer");
        }
    }

    public static WnPtr WnPtrFromSymbol(this string symbol)
    {
        if (symbol == null)
            return WnPtr.NotSet;

        return symbol switch
        {
            "!" => WnPtr.Antonym,
            "@" => WnPtr.Hypernym,
            "@i" => WnPtr.InstanceHypernym,
            "~" => WnPtr.Hyponym,
            "~i" => WnPtr.InstanceHyponym,

            "#m" => WnPtr.MemberHolonym,
            "#s" => WnPtr.SubstanceHolonym,
            "#p" => WnPtr.PartHolonym,

            "%m" => WnPtr.MemberMeronym,
            "%s" => WnPtr.SubstanceMeronym,
            "%p" => WnPtr.PartMeronym,

            "=" => WnPtr.Attribute,
            "+" => WnPtr.Derivational,
            "\\" => WnPtr.Pertainym,

            ";c" => WnPtr.DomainTopic,
            ";r" => WnPtr.DomainRegion,
            ";u" => WnPtr.DomainUsage,

            "-c" => WnPtr.DomainTopicTerm,
            "-r" => WnPtr.DomainRegionTerm,
            "-u" => WnPtr.DomainUsageTerm,

            "*" => WnPtr.Entailment,
            ">" => WnPtr.Cause,
            "$" => WnPtr.VerbGroup,

            "&" => WnPtr.SimilarTo,
            "<" => WnPtr.Participle,
            "^" => WnPtr.SeeAlso,

            _ => throw new ArgumentException($"Unknown WordNet pointer symbol '{symbol}'")
        };
    }

}