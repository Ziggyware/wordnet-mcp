using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Serialization;

namespace WordNetMcp;


[JsonConverter(typeof(JsonStringEnumConverter))]
public enum WnPos
{
    NotSet = 0,
    Noun,
    Verb,
    Adjective,
    Adverb
}
