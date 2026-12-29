using Faiss.VectorData.Tests.Conformance.Support;
using Microsoft.Extensions.AI;
using VectorData.ConformanceTests.Support;
using VectorData.ConformanceTests.TypeTests;

namespace Faiss.VectorData.Tests.Conformance.TypeTests;

public class FaissEmbeddingTypeTests(FaissEmbeddingTypeTests.Fixture fixture) : EmbeddingTypeTests<Guid>(fixture), IClassFixture<FaissEmbeddingTypeTests.Fixture>
{
    [Fact]
    public virtual Task ReadOnlyMemory_of_byte()
        => Test(
            new ReadOnlyMemory<byte>([1, 2, 3]),
            new ReadOnlyMemoryEmbeddingGenerator<byte>([1, 2, 3]),
            vectorEqualityAsserter: (e, a) => Assert.Equal(e.ToArray(), a.ToArray()),
            distanceFunction: DistanceFunction.HammingDistance);

    [Fact]
    public virtual Task Embedding_of_byte()
        => Test(
            new Embedding<byte>(new ReadOnlyMemory<byte>([1, 2, 3])),
            new ReadOnlyMemoryEmbeddingGenerator<byte>([1, 2, 3]),
            vectorEqualityAsserter: (e, a) => Assert.Equal(e.Vector.ToArray(), a.Vector.ToArray()),
            distanceFunction: DistanceFunction.HammingDistance);

    [Fact]
    public virtual Task Array_of_byte()
        => Test<byte[]>(
            [1, 2, 3],
            new ReadOnlyMemoryEmbeddingGenerator<byte>([1, 2, 3]),
            distanceFunction: DistanceFunction.HammingDistance);

    public new class Fixture : EmbeddingTypeTests<Guid>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
