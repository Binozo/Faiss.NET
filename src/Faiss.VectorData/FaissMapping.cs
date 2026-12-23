using System;
using System.Collections.Generic;
using System.Linq;
using System.Linq.Expressions;
using Faiss.Cpu.Factory;
using Faiss.Cpu.Indexes.Approximate;
using Faiss.Cpu.Indexes.Binary;
using Faiss.Cpu.Indexes.Factory;
using Faiss.Cpu.Indexes.Flat;
using Faiss.Cpu.Indexes.IVF;
using Faiss.Cpu.Indexes.Mapped;
using Faiss.Cpu.Indexes.Transform;
using Faiss.Cpu.Transforms;
using Faiss.Interfaces;
using Faiss.Models;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.VectorData;
using Microsoft.Extensions.VectorData.ProviderServices;

namespace Faiss.VectorData;

internal sealed class ListEqualityVisitor : ExpressionVisitor
{
    protected override Expression VisitBinary(BinaryExpression node)
    {
        if (node.NodeType is not (ExpressionType.Equal or ExpressionType.NotEqual)
            || node.Left.Type != node.Right.Type
            || (node.Left.Type != typeof(string[]) && node.Left.Type != typeof(List<string>)))
            return base.VisitBinary(node);

        Expression equal = Expression.Call(((Func<IEnumerable<string>?, IEnumerable<string>?, bool>)AreEqual).Method, Visit(node.Left), Visit(node.Right));
        return node.NodeType == ExpressionType.Equal ? equal : Expression.Not(equal);
    }

    private static bool AreEqual(IEnumerable<string>? left, IEnumerable<string>? right)
        => left is null || right is null ? left is null && right is null : left.SequenceEqual(right);
}

internal static class FaissMapping
{
    public const string DefaultIndexKind = IndexKind.Flat;

    public static string GetDistanceFunction(VectorPropertyModel vector)
        => vector.DistanceFunction ?? (IsBinary(vector.EmbeddingType) ? DistanceFunction.HammingDistance : DistanceFunction.CosineSimilarity);

    public static bool IsBinary(Type type)
    {
        type = Nullable.GetUnderlyingType(type) ?? type;
        return type == typeof(ReadOnlyMemory<byte>) || type == typeof(byte[]) || type == typeof(Embedding<byte>);
    }

    public static bool IsCustomIndex(string distanceFunction, string indexKind) => distanceFunction switch
    {
        DistanceFunction.HammingDistance => indexKind is not (IndexKind.Flat or IndexKind.Hnsw or IndexKind.IvfFlat),
        DistanceFunction.DotProductSimilarity or DistanceFunction.NegativeDotProductSimilarity or DistanceFunction.EuclideanSquaredDistance or DistanceFunction.EuclideanDistance
            or DistanceFunction.CosineSimilarity or DistanceFunction.CosineDistance or DistanceFunction.ManhattanDistance => false,
        _ => true,
    };

    public static IIndex MapIndex(string distanceFunction, string indexKind, int dimensions, int nlist = 1) => distanceFunction switch
    {
        DistanceFunction.DotProductSimilarity or DistanceFunction.NegativeDotProductSimilarity => indexKind switch
        {
            IndexKind.Flat => new IndexIDMap2<IndexFlatIP>(new IndexFlatIP(dimensions), takeOwnership: true),
            IndexKind.Hnsw => new IndexIDMap2<IndexHNSW>(new IndexHNSW(dimensions, metricType: MetricType.InnerProduct), takeOwnership: true),
            IndexKind.IvfFlat => new IndexIDMap2<IndexIVFFlat<IndexFlatIP>>(new IndexIVFFlat<IndexFlatIP>(new IndexFlatIP(dimensions), nlist: nlist, ownQuantizer: true) { DirectMap = true }, takeOwnership: true),
            IndexKind.QuantizedFlat => new IndexIDMap2<IndexScalarQuantizer>(new IndexScalarQuantizer(dimensions, qt: QuantizerType.QT_fp16, metric: MetricType.InnerProduct), takeOwnership: true),
            _ => throw UnsupportedIndexKind(indexKind),
        },
        DistanceFunction.EuclideanSquaredDistance or DistanceFunction.EuclideanDistance => indexKind switch
        {
            IndexKind.Flat => new IndexIDMap2<IndexFlatL2>(new IndexFlatL2(dimensions), takeOwnership: true),
            IndexKind.Hnsw => new IndexIDMap2<IndexHNSW>(new IndexHNSW(dimensions, metricType: MetricType.L2), takeOwnership: true),
            IndexKind.IvfFlat => new IndexIDMap2<IndexIVFFlat<IndexFlatL2>>(new IndexIVFFlat<IndexFlatL2>(new IndexFlatL2(dimensions), nlist: nlist, ownQuantizer: true) { DirectMap = true }, takeOwnership: true),
            IndexKind.QuantizedFlat => new IndexIDMap2<IndexScalarQuantizer>(new IndexScalarQuantizer(dimensions, qt: QuantizerType.QT_fp16, metric: MetricType.L2), takeOwnership: true),
            _ => throw UnsupportedIndexKind(indexKind),
        },
        DistanceFunction.CosineSimilarity or DistanceFunction.CosineDistance => indexKind switch
        {
            IndexKind.Flat => new IndexIDMap2<IndexPreTransform<IndexFlatIP>>(new IndexPreTransform<IndexFlatIP>(new IndexFlatIP(dimensions), new NormalizationTransform(dimensions), ownSubIndex: true), takeOwnership: true),
            IndexKind.Hnsw => new IndexIDMap2<IndexPreTransform<IndexHNSW>>(new IndexPreTransform<IndexHNSW>(new IndexHNSW(dimensions, metricType: MetricType.InnerProduct), new NormalizationTransform(dimensions), ownSubIndex: true), takeOwnership: true),
            IndexKind.IvfFlat => new IndexPreTransform<IndexIVFFlat<IndexFlatIP>>(new IndexIVFFlat<IndexFlatIP>(new IndexFlatIP(dimensions), nlist: nlist, ownQuantizer: true), new NormalizationTransform(dimensions), ownSubIndex: true),
            IndexKind.QuantizedFlat => new IndexIDMap2<IndexPreTransform<IndexScalarQuantizer>>(new IndexPreTransform<IndexScalarQuantizer>(new IndexScalarQuantizer(dimensions, qt: QuantizerType.QT_fp16, metric: MetricType.InnerProduct), new NormalizationTransform(dimensions), ownSubIndex: true), takeOwnership: true),
            _ => throw UnsupportedIndexKind(indexKind),
        },
        DistanceFunction.ManhattanDistance => indexKind switch
        {
            IndexKind.Flat => new IndexIDMap2<IndexFlat>(new IndexFlat(dimensions, MetricType.L1), takeOwnership: true),
            IndexKind.Hnsw => new IndexIDMap2<IndexHNSWFlat>(new IndexHNSWFlat(dimensions, metricType: MetricType.L1), takeOwnership: true),
            _ => throw UnsupportedIndexKind(indexKind),
        },
        DistanceFunction.HammingDistance => indexKind switch
        {
            IndexKind.Flat => new IndexBinaryIDMap2<IndexBinaryFlat>("BFlat", checked(dimensions * 8)),
            IndexKind.Hnsw => new IndexBinaryIDMap2<IndexBinaryHNSW>("BHNSW32", checked(dimensions * 8)),
            IndexKind.IvfFlat => new IndexBinaryIVF(checked(dimensions * 8), nlist),
            IndexKind.QuantizedFlat or IndexKind.DiskAnn or IndexKind.Dynamic => throw UnsupportedIndexKind(indexKind),
            _ => new IndexBinaryIDMap2<GenericBinaryIndex>(indexKind, checked(dimensions * 8)), // TODO: Note down the requirements like reconstruct?
        },
        _ => new IndexIDMap2<GenericFloatIndex>(IndexFactory.Create<GenericFloatIndex>(distanceFunction, dimensions), takeOwnership: true), // TODO: Note down the requirements like reconstruct?
    };

    private static NotSupportedException UnsupportedIndexKind(string indexKind) => new($"Index kind '{indexKind}' is not supported.");

    public static float PreProcessIndexSearchResult(string distanceFunction, float distance) => distanceFunction switch
    {
        DistanceFunction.EuclideanDistance => MathF.Sqrt(MathF.Max(distance, 0f)),
        DistanceFunction.CosineDistance => 1f - distance,
        DistanceFunction.NegativeDotProductSimilarity => -distance,
        _ => distance,
    };
}
