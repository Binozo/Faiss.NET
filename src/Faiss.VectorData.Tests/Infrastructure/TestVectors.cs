namespace Faiss.VectorData.Tests.Infrastructure;

public static class TestVectors
{
    /// <summary>
    /// Components are multiples of 1/8. All distances but cosine are therefore exact in single and even in half precision,
    /// so results can be compared strictly. Equal scores are frequent, which is intended.
    /// </summary>
    public static Array Grid(Random random, string distance, int dimensions) => distance == DistanceFunction.HammingDistance
        ? Bytes(random, dimensions)
        : Fill(dimensions, () => random.Next(-16, 17) / 8f);

    /// <summary>Vectors scattered around a few centers, which is what embeddings look like and what approximate indexes are made for.</summary>
    public static Array[] Clustered(int seed, string distance, int count, int dimensions, int clusters = 20)
    {
        var random = new Random(seed);

        if (distance == DistanceFunction.HammingDistance)
        {
            byte[][] centers = Enumerable.Range(0, clusters).Select(_ => Bytes(random, dimensions)).ToArray();
            return Enumerable.Range(0, count).Select(Array (_) =>
            {
                byte[] vector = (byte[])centers[random.Next(clusters)].Clone();
                for (int flip = 0; flip < dimensions; flip++)
                    vector[random.Next(dimensions)] ^= (byte)(1 << random.Next(8));
                return vector;
            }).ToArray();
        }
        else
        {
            float[][] centers = Enumerable.Range(0, clusters).Select(_ => Fill(dimensions, () => random.NextSingle() * 2 - 1)).ToArray();
            return Enumerable.Range(0, count).Select(Array (_) =>
            {
                float[] center = centers[random.Next(clusters)];
                return Array.ConvertAll(center, component => component + (random.NextSingle() - 0.5f) * 0.6f);
            }).ToArray();
        }
    }

    private static byte[] Bytes(Random random, int dimensions)
    {
        byte[] vector = new byte[dimensions];
        random.NextBytes(vector);
        return vector;
    }

    private static float[] Fill(int dimensions, Func<float> next)
    {
        float[] vector = new float[dimensions];
        for (int i = 0; i < vector.Length; i++)
            vector[i] = next();
        return vector;
    }
}
