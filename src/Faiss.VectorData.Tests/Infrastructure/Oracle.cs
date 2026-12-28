using System.Numerics;

namespace Faiss.VectorData.Tests.Infrastructure;

public static class Oracle
{
    public static bool HigherIsBetter(string distance) => distance is DistanceFunction.CosineSimilarity or DistanceFunction.DotProductSimilarity;

    public static double Score(string distance, Array left, Array right)
    {
        if (distance == DistanceFunction.HammingDistance)
            return ((byte[])left).Zip((byte[])right, (l, r) => BitOperations.PopCount((uint)(l ^ r))).Sum();

        var pairs = ((float[])left).Zip((float[])right, (l, r) => (Left: (double)l, Right: (double)r)).ToArray();

        return distance switch
        {
            DistanceFunction.DotProductSimilarity => Dot(),
            DistanceFunction.NegativeDotProductSimilarity => -Dot(),
            DistanceFunction.CosineSimilarity => Cosine(),
            DistanceFunction.CosineDistance => 1 - Cosine(),
            DistanceFunction.EuclideanSquaredDistance => SquaredDistance(),
            DistanceFunction.EuclideanDistance => Math.Sqrt(SquaredDistance()),
            DistanceFunction.ManhattanDistance => pairs.Sum(p => Math.Abs(p.Left - p.Right)),
            _ => throw new ArgumentOutOfRangeException(nameof(distance), distance, null),
        };

        double Dot() => pairs.Sum(p => p.Left * p.Right);

        double SquaredDistance() => pairs.Sum(p => (p.Left - p.Right) * (p.Left - p.Right));

        double Cosine()
        {
            double norms = Math.Sqrt(pairs.Sum(p => p.Left * p.Left)) * Math.Sqrt(pairs.Sum(p => p.Right * p.Right));
            return norms == 0 ? 0 : Dot() / norms;
        }
    }

    /// <summary>Scores of all entries, best first.</summary>
    public static double[] RankedScores(string distance, Array query, IEnumerable<Entry> entries)
    {
        var scores = entries.Select(entry => Score(distance, query, entry.Vector));
        return (HigherIsBetter(distance) ? scores.OrderDescending() : scores.Order()).ToArray();
    }

    /// <summary>Whether a score is at least as good as another one, giving up to <paramref name="tolerance"/> for free. Negative values demand it to be better.</summary>
    public static bool IsAtLeast(string distance, double score, double threshold, double tolerance = 0)
        => HigherIsBetter(distance) ? score >= threshold - tolerance : score <= threshold + tolerance;
}
