
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;

namespace WordNetMcp.Mcp;

public static class McpSchemaGenerator
{
    public static object GenerateInputSchema<TArg>(params string[] include)
    {
        var type = typeof(TArg);
        var props = type.GetProperties(BindingFlags.Public | BindingFlags.Instance);

        var includeSet = include?.Length > 0
            ? new HashSet<string>(include)
            : null;

        var schemaProps = new Dictionary<string, object>();
        var required = new List<string>();

        foreach (var p in props)
        {
            if (includeSet != null && !includeSet.Contains(p.Name))
                continue;

            var arg = p.GetCustomAttribute<McpArgAttribute>();
            var desc = arg?.Description;

            var isRequired = arg?.Required ?? false;
            if (isRequired)
                required.Add(p.Name);

            var propSchema = new Dictionary<string, object>
            {
                ["type"] = MapType(p.PropertyType)
            };

            if (desc != null)
                propSchema["description"] = desc;

            if (p.PropertyType.IsEnum)
                propSchema["enum"] = Enum.GetNames(p.PropertyType).ToList();

            schemaProps[p.Name] = propSchema;
        }

        return new
        {
            type = "object",
            properties = schemaProps,
            required = required
        };
    }

    private static string MapType(Type t)
    {
        if (t == typeof(string)) return "string";
        if (t == typeof(int) || t == typeof(int?)) return "number";
        if (t.IsEnum || Nullable.GetUnderlyingType(t)?.IsEnum == true) return "string";
        return "string";
    }
}
