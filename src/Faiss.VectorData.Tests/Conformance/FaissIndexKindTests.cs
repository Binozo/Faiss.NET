using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissIndexKindTests(FaissIndexKindTests.Fixture fixture) : IndexKindTests<int>(fixture), IClassFixture<FaissIndexKindTests.Fixture>
{
    [Fact]
    public virtual Task Hnsw() => Test(IndexKind.Hnsw);

    [Fact]
    public virtual Task IvfFlat() => Test(IndexKind.IvfFlat);

    [Fact]
    public virtual Task QuantizedFlat() => Test(IndexKind.QuantizedFlat);

    public new class Fixture : IndexKindTests<int>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
