using System;
using System.Collections.Generic;
using System.Text;

namespace WordNetMcp.Mcp;



[AttributeUsage(AttributeTargets.Property)]
public sealed class McpArgAttribute : Attribute
{
    public string Description { get; }
    public bool Required { get; }

    public McpArgAttribute(string description, bool required = false)
    {
        Description = description;
        Required = required;
    }
}

