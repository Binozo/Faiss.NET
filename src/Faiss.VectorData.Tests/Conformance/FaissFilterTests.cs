using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance;

public class FaissFilterTests(FaissFilterTests.Fixture fixture) : FilterTests<int>(fixture), IClassFixture<FaissFilterTests.Fixture>
{
    public new class Fixture : FilterTests<int>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
