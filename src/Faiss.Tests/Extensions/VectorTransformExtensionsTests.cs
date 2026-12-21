using Faiss.Cpu.Extensions;
using Faiss.Cpu.Transforms;
using Faiss.Tests.Infrastructure;
using Xunit;

namespace Faiss.Tests.Extensions;

public class VectorTransformExtensionsTests
{
    private const int Dimensions = 8;
    private const int Count = 64;

    [Fact]
    public void Train_MemoryList_FlattensChunksInOrder()
    {
        var train = Vectors.Random(seed: 232, count: Count, dimensions: Dimensions);

        using var chunked = new CenteringTransform(Dimensions);
        chunked.Train(Chunk(train));

        using var flat = new CenteringTransform(Dimensions);
        flat.Train(Count, train);

        var sample = train.AsSpan(0, Dimensions).ToArray();
        FloatAssert.Equal(flat.Apply(1, sample), chunked.Apply(1, sample));
    }

    [Fact]
    public void Train_MemoryList_WrongChunkLength_Throws()
    {
        using var transform = new CenteringTransform(Dimensions);

        var chunks = new List<ReadOnlyMemory<float>>
        {
            new float[Dimensions],
            new float[Dimensions - 1],
        };

        Assert.Throws<ArgumentException>(() => transform.Train(chunks));
        Assert.False(transform.IsTrained);
    }

    [Fact]
    public void Train_MemoryList_Empty_IsNoOp()
    {
        using var transform = new CenteringTransform(Dimensions);

        transform.Train(new List<ReadOnlyMemory<float>>());

        Assert.False(transform.IsTrained);
    }

    [Fact]
    public void Train_MemoryList_PooledBufferIsNotObservedAfterReturn()
    {
        var first = Vectors.Random(seed: 233, count: Count, dimensions: Dimensions);
        var second = Vectors.Random(seed: 234, count: Count, dimensions: Dimensions);

        using var a = new CenteringTransform(Dimensions);
        a.Train(Chunk(first));

        using var b = new CenteringTransform(Dimensions);
        b.Train(Chunk(second));

        using var expected = new CenteringTransform(Dimensions);
        expected.Train(Count, second);

        var sample = second.AsSpan(0, Dimensions).ToArray();
        FloatAssert.Equal(expected.Apply(1, sample), b.Apply(1, sample));
    }

    private static List<ReadOnlyMemory<float>> Chunk(float[] vectors)
    {
        var chunks = new List<ReadOnlyMemory<float>>();
        for (var i = 0; i < Count; i++)
        {
            chunks.Add(new ReadOnlyMemory<float>(vectors, i * Dimensions, Dimensions));
        }

        return chunks;
    }
}
