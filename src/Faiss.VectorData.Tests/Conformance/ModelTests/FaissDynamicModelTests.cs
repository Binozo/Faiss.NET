using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests.ModelTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance.ModelTests;

public class FaissDynamicModelTests(FaissDynamicModelTests.Fixture fixture) : DynamicModelTests<int>(fixture), IClassFixture<FaissDynamicModelTests.Fixture>
{
    public new class Fixture : DynamicModelTests<int>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
