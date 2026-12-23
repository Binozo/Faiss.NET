using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Microsoft.Extensions.VectorData.ProviderServices;

namespace Faiss.VectorData;

internal sealed class FaissModelBuilder() : CollectionModelBuilder(new CollectionModelBuildingOptions
{
    SupportsMultipleVectors = false,
    RequiresAtLeastOneVector = true,
})
{
    public const string SupportedVectorTypes = "ReadOnlyMemory<float>, Embedding<float>, float[], and for Hamming distance ReadOnlyMemory<byte>, Embedding<byte>, byte[]";

    protected override IReadOnlyList<EmbeddingGenerationDispatcher> EmbeddingGenerationDispatchers { get; } =
    [
        EmbeddingGenerationDispatcher.Create<Embedding<float>>(),
        EmbeddingGenerationDispatcher.Create<Embedding<byte>>(),
    ];

    protected override void ValidateKeyProperty(KeyPropertyModel keyProperty)
    {
        base.ValidateKeyProperty(keyProperty); 

        Type type = keyProperty.Type;
        if (type != typeof(string) && type != typeof(Guid) && type != typeof(int) && type != typeof(long) && type != typeof(ulong))
            throw new NotSupportedException($"Key type '{type.Name}' is not supported. Supported key types: string, Guid, int, long, ulong.");
    }

    protected override void ValidateProperty(PropertyModel propertyModel, VectorStoreCollectionDefinition? definition)
    {
        base.ValidateProperty(propertyModel, definition);

        if (propertyModel is not VectorPropertyModel vector)
            return;

        if (FaissMapping.IsBinary(vector.EmbeddingType) != (FaissMapping.GetDistanceFunction(vector) == DistanceFunction.HammingDistance))
            throw new NotSupportedException($"Vector property '{vector.ModelName}' of type '{vector.EmbeddingType.Name}' cannot use distance function '{vector.DistanceFunction}'. {DistanceFunction.HammingDistance} requires byte vectors, every other distance function requires float vectors.");

        string distanceFunction = FaissMapping.GetDistanceFunction(vector);
        if (vector.IndexKind is not null && distanceFunction != DistanceFunction.HammingDistance && FaissMapping.IsCustomIndex(distanceFunction, vector.IndexKind))
            throw new NotSupportedException($"Vector property '{vector.ModelName}' cannot use index kind '{vector.IndexKind}' with distance function '{distanceFunction}'. This is not a known distance function, so it is used as a faiss factory string, which already defines the whole index. Remove the index kind or choose a value of {nameof(DistanceFunction)}.");
    }

    protected override bool IsVectorPropertyTypeValid(Type type, [NotNullWhen(false)] out string? supportedTypes)
    {
        supportedTypes = SupportedVectorTypes;
        type = Nullable.GetUnderlyingType(type) ?? type;

        return type == typeof(ReadOnlyMemory<float>)
               || type == typeof(Embedding<float>)
               || type == typeof(float[])
               || FaissMapping.IsBinary(type);
    }

    protected override bool IsDataPropertyTypeValid(Type type, [NotNullWhen(false)] out string? supportedTypes)
    {
        supportedTypes = "string, byte, short, int, long, float, double, decimal, bool, Guid, DateTime, DateTimeOffset, DateOnly, TimeOnly, string[], List<string>";
        type = Nullable.GetUnderlyingType(type) ?? type;

        return type == typeof(string) || type == typeof(byte) || type == typeof(short) || type == typeof(int) || type == typeof(long)
               || type == typeof(float) || type == typeof(double) || type == typeof(decimal) || type == typeof(bool) || type == typeof(Guid)
               || type == typeof(DateTime) || type == typeof(DateTimeOffset) || type == typeof(DateOnly) || type == typeof(TimeOnly)
               || type == typeof(string[]) || type == typeof(List<string>);
    }
}
