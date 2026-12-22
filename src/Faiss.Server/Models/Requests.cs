using System.ComponentModel.DataAnnotations;
using Microsoft.Extensions.Validation;

namespace Faiss.Server.Models;

public sealed record CreateIndexRequest
{
    [Required, StringLength(256)]
    public string Description { get; init; } = "";

    [Required, Range(1, int.MaxValue)]
    public int Dimension { get; init; } = 0;

    [EnumDataType(typeof(IndexKind))]
    public IndexKind Kind { get; init; } = IndexKind.Float;
}

public abstract record AddVectorsRequest
{
    public long[]? Ids { get; init; }
}

#pragma warning disable ASP0029
[ValidatableType]
public sealed record AddFloatVectorsRequest : AddVectorsRequest
{
    [Required]
    public float[] Vectors { get; init; } = null!;
}

[ValidatableType]
public sealed record AddBinaryVectorsRequest : AddVectorsRequest
{
    [Required]
    public byte[] Vectors { get; init; } = null!;
}
#pragma warning restore ASP0029
