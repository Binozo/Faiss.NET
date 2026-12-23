using System;
using Microsoft.Extensions.VectorData;

namespace Faiss.VectorData;

public sealed class FaissCollectionOptions : VectorStoreCollectionOptions
{
    public int BatchSize
    {
        get;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            field = value;
        }
    } = 1024 * 10;

    /// <summary>
    /// Only for <see cref="IndexKind.Hnsw"/>: how many candidates a search keeps track of, also known as <c>efSearch</c>.
    /// Higher values find more of the true nearest neighbors but are slower. The number of requested results is always the minimum.
    /// </summary>
    public int HnswEfSearch
    {
        get;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            field = value;
        }
    } = 64;

    /// <summary>
    /// Only for <see cref="IndexKind.IvfFlat"/>: the share of vector groups a search looks at, greater than 0 and up to 1.
    /// Higher values find more of the true nearest neighbors but are slower, 1 is exact. At least 8 groups are always searched.
    /// </summary>
    public double IvfSearchRatio
    {
        get;
        set
        {
            if (value is not (> 0 and <= 1))
                throw new ArgumentOutOfRangeException(nameof(value), value, "The ratio must be greater than 0 and at most 1.");

            field = value;
        }
    } = 0.05;

    /// <summary>Number of records from which on an IVF index is worth it. Below, comparing all vectors is just as fast and exact.</summary>
    internal int IvfTrainingThreshold { get; set; } = 10_000;

    /// <summary>Lets tests act right before IVF training reads vectors for sampling.</summary>
    internal Action? OnBeforeTraining { get; set; }

    /// <summary>Lets tests act right before a newly trained index replaces the previous one.</summary>
    internal Action? OnIndexTrained { get; set; }

    internal FaissCollectionOptions Clone() => new()
    {
        Definition = Definition,
        EmbeddingGenerator = EmbeddingGenerator,
        BatchSize = BatchSize,
        HnswEfSearch = HnswEfSearch,
        IvfSearchRatio = IvfSearchRatio,
        IvfTrainingThreshold = IvfTrainingThreshold,
        OnBeforeTraining = OnBeforeTraining,
        OnIndexTrained = OnIndexTrained,
    };
}