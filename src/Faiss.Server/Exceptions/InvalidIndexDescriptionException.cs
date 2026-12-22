using System.Text.RegularExpressions;
using Faiss.Exceptions;

namespace Faiss.Server.Exceptions;

public sealed partial class InvalidIndexDescriptionException(string description, int dimension, FaissNativeException inner)
    : Exception($"Cannot create index '{description}' with dimension {dimension}: {ExtractReason(inner.Message)}", inner)
{
    public string Description { get; } = description;
    public int Dimension { get; } = dimension;

    // Native messages read "Error in <function> at <file>:<line>: <reason>"; only the reason is useful to clients.
    static string ExtractReason(string message)
        => NativeReason().Match(message) is { Success: true } match ? match.Groups["reason"].Value : message;

    [GeneratedRegex(@":\d+: (?<reason>.*)$", RegexOptions.Singleline)]
    private static partial Regex NativeReason();
}
