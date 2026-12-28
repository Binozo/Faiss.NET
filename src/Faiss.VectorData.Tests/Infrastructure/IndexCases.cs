namespace Faiss.VectorData.Tests.Infrastructure;

public static class IndexCases
{
    public const int IvfTrainingThreshold = 936;

    public static readonly string[] Kinds = [IndexKind.Flat, IndexKind.QuantizedFlat, IndexKind.Hnsw, IndexKind.IvfFlat];

    public static readonly string[] FloatDistances =
    [
        DistanceFunction.CosineSimilarity,
        DistanceFunction.CosineDistance,
        DistanceFunction.DotProductSimilarity,
        DistanceFunction.NegativeDotProductSimilarity,
        DistanceFunction.EuclideanDistance,
        DistanceFunction.EuclideanSquaredDistance,
        DistanceFunction.ManhattanDistance,
    ];

    public static TheoryData<string, string> All { get; } = Create(_ => true);

    public static TheoryData<string, string> Exact { get; } = Create(IsExact);

    public static TheoryData<string, string> Approximate { get; } = Create(kind => !IsExact(kind));

    public static TheoryData<string, string> Ivf { get; } = Create(kind => kind == IndexKind.IvfFlat);

    public static TheoryData<string, string> Hnsw { get; } = Create(kind => kind == IndexKind.Hnsw);

    public static bool IsExact(string kind) => kind is IndexKind.Flat or IndexKind.QuantizedFlat;

    public static bool IsSupported(string kind, string distance) => distance switch
    {
        DistanceFunction.ManhattanDistance => kind is IndexKind.Flat or IndexKind.Hnsw,
        DistanceFunction.HammingDistance => kind is not IndexKind.QuantizedFlat,
        _ => true,
    };

    private static TheoryData<string, string> Create(Func<string, bool> includesKind)
    {
        var data = new TheoryData<string, string>();
        foreach (string kind in Kinds.Where(includesKind))
            foreach (string distance in FloatDistances.Append(DistanceFunction.HammingDistance))
                if (IsSupported(kind, distance))
                    data.Add(kind, distance);

        return data;
    }
}
