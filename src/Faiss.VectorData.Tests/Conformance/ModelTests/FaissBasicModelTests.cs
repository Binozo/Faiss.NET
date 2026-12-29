using Faiss.VectorData.Tests.Conformance.Support;
using VectorData.ConformanceTests.ModelTests;
using VectorData.ConformanceTests.Support;

namespace Faiss.VectorData.Tests.Conformance.ModelTests;

public class FaissBasicModelTests(FaissBasicModelTests.Fixture fixture) : BasicModelTests<int>(fixture), IClassFixture<FaissBasicModelTests.Fixture>
{
    public new class Fixture : BasicModelTests<int>.Fixture
    {
        public override TestStore TestStore => FaissTestStore.Instance;
    }
}
