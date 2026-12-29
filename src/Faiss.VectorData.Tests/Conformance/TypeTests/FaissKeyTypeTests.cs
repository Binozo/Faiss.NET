using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests.Support;
using VectorData.ConformanceTests.TypeTests;

namespace Faiss.VectorData.Tests.Conformance.TypeTests;

public class FaissKeyTypeTests(FaissKeyTypeTests.Fixture fixture) : KeyTypeTests(fixture), IClassFixture<FaissKeyTypeTests.Fixture>
{
    [Fact]
    public virtual Task Int() => Test(8);

    [Fact]
    public virtual Task Long() => Test(8L);

    [Fact]
    public virtual Task ULong() => Test(ulong.MaxValue);

    [Fact]
    public virtual Task String() => Test<string>("foo", "bar");

    public new class Fixture : KeyTypeTests.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
